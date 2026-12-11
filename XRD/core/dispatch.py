# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""Library-agnostic work distribution for parallel processing.

Handles frame and histogram distribution across workers, peak-split
distribution for excess workers, and result reassembly. Does NOT
import GSAS-II or any diffraction-library-specific code.

Author(s): William Gonzalez
"""

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from XRD.core.data_structures import GSASParams
from XRD.core.image_loader import ImageFrameInfo
from XRD.core.logging_config import get_logger

# Module logger
logger = get_logger(__name__)


def _resolve_dispatch_mode(mode: str, n_workers: int, n_frames: int) -> str:
    """Resolve 'auto' dispatch mode to concrete mode.

    Args:
        mode: "auto", "frame", or "azimuthal"
        n_workers: Number of available workers
        n_frames: Number of frames to process

    Returns:
        "frame" or "azimuthal"
    """
    mode = mode.lower().strip()
    if mode == "frame":
        return "frame"
    elif mode == "azimuthal":
        return "azimuthal"
    else:
        # Auto: prefer frame mode unless workers vastly exceed frames.
        return "frame" if n_workers <= n_frames * 2 else "azimuthal"


def _distribute_histograms_for_bootstrap(
    all_histograms: list[dict], n_workers: int
) -> list[list[dict]]:
    """Distribute histograms across workers for maximum bootstrap benefit.

    Groups by azimuth index so each worker processes the same azimuth across
    different frames. Same-azimuth/different-frame peaks are nearly identical,
    so after the first cold-start fit, subsequent fits warm-start efficiently.

    Used for reference processing (cold start — no reference_peaks available).

    Args:
        all_histograms: Flat list of histogram data dicts
        n_workers: Number of available workers

    Returns:
        List of batches (one per worker)
    """
    # Sort by (az_index, frame_index) — same azimuth grouped, frames ordered
    sorted_hists = sorted(all_histograms, key=lambda h: (h["az_index"], h["frame_index"]))

    # Round-robin across workers
    n_chunks = min(n_workers, len(sorted_hists))
    if n_chunks == 0:
        return []
    chunks = [sorted_hists[i::n_chunks] for i in range(n_chunks)]
    return [c for c in chunks if c]


def _distribute_histograms(all_histograms: list[dict], n_workers: int) -> list[list[dict]]:
    """Distribute histograms evenly across workers (simple round-robin).

    No azimuth grouping — reference_peaks provides warm-start values for
    all histograms, making bootstrap chaining unnecessary.

    Used for sample processing (warm start — reference_peaks available).

    Args:
        all_histograms: Flat list of histogram data dicts
        n_workers: Number of available workers

    Returns:
        List of batches (one per worker)
    """
    n_chunks = min(n_workers, len(all_histograms))
    if n_chunks == 0:
        return []
    chunks = [all_histograms[i::n_chunks] for i in range(n_chunks)]
    return [c for c in chunks if c]


def _distribute_frames(frames: list[ImageFrameInfo], n_workers: int) -> list[list[ImageFrameInfo]]:
    """Round-robin distribution of frames across workers.

    Args:
        frames: List of ImageFrameInfo to distribute
        n_workers: Number of available workers

    Returns:
        List of batches (one per worker)
    """
    n_chunks = min(n_workers, len(frames))
    if n_chunks == 0:
        return []
    chunks = [frames[i::n_chunks] for i in range(n_chunks)]
    return [c for c in chunks if c]


# ---------------------------------------------------------------------------
# Memory-aware batching (OOM fix for shared-memory / local execution).
#
# The legacy splitters above make exactly ``min(n_workers, n_frames)`` chunks,
# so per-worker frame count — and therefore peak RAM — grows with the dataset.
# On a single machine that overcommits memory (e.g. 16 workers x ~422 frames x
# one float64 detector image ~= 130 GB). The helpers below instead size batches
# from *actually-available* RAM and produce many small contiguous chunks; a
# ProcessPool that runs at most ``effective_workers`` at a time then keeps peak
# resident frames ~= effective_workers x batch_size, independent of total frames.
# ---------------------------------------------------------------------------

RETENTION_MULT_DEFAULT = 1.5  # per-frame resident ~= image (f64) + accumulated histo + transients
SAFETY_FRACTION_DEFAULT = 0.7  # fraction of available RAM to target
BASE_RESERVE_BYTES = 2 * 1024**3  # interpreter + GSAS-II + OS slack
DTYPE_BYTES_WORST = 8  # GSAS may upcast the detector image to float64


def estimate_bytes_per_frame(
    detector_size: tuple[int, int],
    *,
    dtype_bytes: int = DTYPE_BYTES_WORST,
    retention_mult: float = RETENTION_MULT_DEFAULT,
) -> int:
    """Worst-case resident bytes for one integrated frame on a worker.

    Sized for the pre-companion-fix case where GSAS-II retains each added image
    and the worker accumulates full histogram dicts, so per-frame cost ~= one
    detector image (worst-case float64) times a small retention multiplier.

    Args:
        detector_size: (width, height) in pixels.
        dtype_bytes: Bytes per pixel (8 = worst-case float64).
        retention_mult: Multiplier for retained/derived copies + transients.
    """
    w, h = detector_size
    return int(w * h * dtype_bytes * retention_mult)


def compute_memory_budget(
    available_bytes: int,
    *,
    n_frames: int,
    n_azimuths: int,
    out_channels: int = 2500,
    safety_fraction: float = SAFETY_FRACTION_DEFAULT,
    base_reserve: int = BASE_RESERVE_BYTES,
) -> int:
    """RAM budget (bytes) available for concurrent worker frame retention.

    Subtracts the parent-side float32 output array
    (``n_frames x n_azimuths x out_channels x 4``) and a fixed reserve from a
    safety fraction of *available* RAM. Clamped to >= 0.
    """
    parent_output = int(n_frames) * int(n_azimuths) * int(out_channels) * 4
    budget = int(available_bytes * safety_fraction) - parent_output - int(base_reserve)
    return max(0, budget)


def _distribute_frames_by_memory(
    frames: list[ImageFrameInfo],
    n_workers: int,
    *,
    budget_bytes: int,
    bytes_per_frame: int,
    force_batch_size: int | None = None,
) -> tuple[list[list[ImageFrameInfo]], int, int]:
    """Contiguous, memory-bounded frame chunks.

    Returns ``(chunks, effective_workers, batch_size)``. When the executor caps
    concurrency to ``effective_workers``, peak resident frames across the pool is
    ~= ``effective_workers x batch_size``. Contiguous slicing preserves each
    ``ImageFrameInfo.frame_index``; downstream reassembly is frame_index-keyed,
    so chunk order is irrelevant. Always covers every frame exactly once and
    never returns an empty chunk list for a non-empty input.

    Args:
        frames: Frames to distribute.
        n_workers: Upper bound on concurrent workers.
        budget_bytes: RAM budget from ``compute_memory_budget``.
        bytes_per_frame: Per-frame estimate from ``estimate_bytes_per_frame``.
        force_batch_size: Explicit override (skips the memory calculation).
    """
    n_frames = len(frames)
    if n_frames == 0:
        return [], 0, 0

    if force_batch_size:
        batch_size = max(1, int(force_batch_size))
        effective_workers = min(n_workers, -(-n_frames // batch_size))  # ceil
    else:
        max_resident = max(1, int(budget_bytes) // max(1, int(bytes_per_frame)))
        effective_workers = min(n_workers, n_frames, max(1, max_resident))
        batch_size = max(1, max_resident // effective_workers)

    chunks = [frames[i : i + batch_size] for i in range(0, n_frames, batch_size)]
    chunks = [c for c in chunks if c]
    return chunks, effective_workers, batch_size


def _distribute_frames_with_peak_split(
    frames: list[ImageFrameInfo],
    n_workers: int,
    n_peaks: int,
) -> tuple:
    """Distribute frames across workers, splitting peaks when workers > frames.

    When there are more workers than frames and multiple peaks, duplicates frame
    assignments across workers but gives each worker a different peak subset to fit.
    Each worker independently reads/integrates its frames (no inter-worker I/O)
    but only refines its assigned peaks.

    Args:
        frames: List of ImageFrameInfo to distribute
        n_workers: Number of available workers
        n_peaks: Number of active peaks in the recipe

    Returns:
        Tuple of (work_units, peak_split_active) where:
        - work_units: List of (frame_chunk, peak_indices_or_None) tuples
        - peak_split_active: True if peak splitting was applied
    """
    n_frames = len(frames)
    if n_frames == 0:
        return [], False
    if n_workers <= n_frames or n_peaks <= 1:
        # Normal distribution — no peak splitting needed
        chunks = _distribute_frames(frames, n_workers)
        return [(chunk, None) for chunk in chunks], False

    # Peak-split: compute how many peak groups to create
    split_factor = min(n_peaks, -(-n_workers // n_frames))  # ceil(workers/frames)
    peaks_per_group = -(-n_peaks // split_factor)  # ceil(n_peaks / split_factor)

    peak_groups = []
    for i in range(0, n_peaks, peaks_per_group):
        peak_groups.append(list(range(i, min(i + peaks_per_group, n_peaks))))

    # Distribute frames evenly across workers available per peak group
    workers_per_group = max(1, n_workers // len(peak_groups))

    work_units = []
    for pg in peak_groups:
        frame_chunks = _distribute_frames(frames, workers_per_group)
        for chunk in frame_chunks:
            work_units.append((chunk, pg))

    logger.info(
        f"  Peak-split distribution: {len(peak_groups)} peak groups, "
        f"{workers_per_group} workers/group, {len(work_units)} total work units"
    )
    for i, pg in enumerate(peak_groups):
        logger.info(f"    Group {i}: peaks {pg}")

    return work_units, True


def _merge_peak_split_results(all_results: list[dict], n_peaks: int) -> list[dict]:
    """Merge partial peak-split results into complete per-frame results.

    When peak-split distribution is active, each frame may be processed by
    multiple workers (each handling different peaks). This function groups
    results by frame_index and combines peak DataFrames from different workers
    into a single complete per-frame result.

    Args:
        all_results: Flat list of per-frame result dicts, each with
            'peaks', 'powder', 'frame_index', and 'peak_indices' fields
        n_peaks: Total number of peaks in the recipe

    Returns:
        List of merged per-frame result dicts in frame order.
    """
    # Group results by frame_index
    frame_map: dict[int, dict[str, Any]] = defaultdict(
        lambda: {
            "peaks": [pd.DataFrame()] * n_peaks,
            "powder": {},
        }
    )

    # Log what's actually in the results for debugging
    errors = [r for r in all_results if isinstance(r, dict) and "error" in r]
    if errors:
        logger.error(f"  Peak-split merge: {len(errors)}/{len(all_results)} results are errors:")
        for e in errors[:5]:  # Show first 5
            logger.error(f"    {e.get('error', 'unknown')}")
    no_peaks = [
        r for r in all_results if isinstance(r, dict) and "error" not in r and "peaks" not in r
    ]
    if no_peaks:
        logger.error(
            f"  Peak-split merge: {len(no_peaks)} results have no 'peaks' key. Keys: {list(no_peaks[0].keys()) if no_peaks else 'N/A'}"
        )

    for result in all_results:
        if not isinstance(result, dict) or "peaks" not in result:
            continue
        fidx = result.get("frame_index")
        if fidx is None:
            continue
        pidx = result.get("peak_indices")

        # Merge peak data
        if pidx is not None:
            for gi in pidx:
                if gi < len(result["peaks"]) and not result["peaks"][gi].empty:
                    frame_map[fidx]["peaks"][gi] = result["peaks"][gi]
        else:
            # Full result (no peak splitting) — take all peaks
            frame_map[fidx]["peaks"] = result["peaks"]

        # Take powder data from first contributor (integration is peak-independent)
        if not frame_map[fidx]["powder"] and result.get("powder"):
            frame_map[fidx]["powder"] = result["powder"]

    # Return sorted by frame_index
    sorted_frames = sorted(frame_map.keys())
    logger.info(
        f"  Peak-split merge: {len(sorted_frames)} frames assembled from {len(all_results)} partial results"
    )
    return [frame_map[fidx] for fidx in sorted_frames]


def _reassemble_frame_results(
    fit_results: list[list[dict]], params: GSASParams, references_d: np.ndarray | None = None
) -> list[dict]:
    """Reassemble per-histogram fit results into per-frame structure.

    Converts flat per-histogram results back to the per-frame format
    expected by downstream code (reference averaging, zarr writing).

    Output format matches the per-frame fit result:
        [{'peaks': [DataFrame_per_peak], 'powder': {...}}, ...]

    Args:
        fit_results: List of batches, each batch is list of per-histogram result dicts
        params: GSASParams
        references_d: Reference d-spacing array (for extract_peak_results compatibility)
    """
    # Flatten all results
    all_results: list[Any] = []
    for batch in fit_results:
        if isinstance(batch, list):
            for r in batch:
                if r is not None:
                    all_results.append(r)

    if not all_results:
        return []

    # Index by (frame_index, az_index) for ordered reassembly
    result_map: dict[tuple[int, int], dict[str, Any]] = {}
    for r in all_results:
        key = (r["frame_index"], r["az_index"])
        result_map[key] = r

    # Get unique frame indices (sorted)
    frame_indices = sorted({r["frame_index"] for r in all_results})
    n_azimuths = int(params.total_angle() / params.spacing)
    n_peaks = len(params.get_active_peak_positions())

    # Rebuild per-frame structure
    frame_results = []
    for frame_idx in frame_indices:
        peak_results: list[list[Any]] = [[] for _ in range(n_peaks)]
        all_yobs: list[Any] = []
        last_two_theta = None

        for az_idx in range(n_azimuths):
            r_opt: dict[str, Any] | None = result_map.get((frame_idx, az_idx))
            if r_opt is None:
                continue
            r = r_opt

            for i, peak_res in enumerate(r["peak_results"]):
                if i < n_peaks:
                    peak_results[i].append(peak_res)

            all_yobs.append(r["yobs"])
            last_two_theta = r["two_theta"]

        # Concatenate per-peak DataFrames
        working_histos = [
            pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            for frames in peak_results
        ]

        # Build powder data
        powder_data = {}
        if all_yobs and last_two_theta is not None:
            powder_data["two_theta"] = last_two_theta
            # Guard against ragged yobs (e.g. a partial/failed integration, or a frame on
            # a different IOtth grid): under numpy 2.x, np.mean(..., axis=0) / np.stack on
            # unequal-length arrays RAISE (not warn), which here — outside any try/except,
            # on rank 0 — would abort the whole run after all fitting is done. When every
            # length matches (the normal case: all histograms share outChannels) this is
            # byte-identical to the previous np.mean / np.stack behavior.
            if len({len(y) for y in all_yobs}) == 1:
                powder_data["avg_yobs"] = np.mean(all_yobs, axis=0)
                if getattr(params, "save_full_powder", False):
                    powder_data["all_yobs"] = np.stack(all_yobs)
            else:
                logger.warning(
                    "Azimuthal powder patterns have unequal lengths %s; skipping the "
                    "averaged powder for this frame to avoid aborting the run.",
                    sorted({len(y) for y in all_yobs}),
                )

        frame_results.append({"peaks": working_histos, "powder": powder_data})

    return frame_results
