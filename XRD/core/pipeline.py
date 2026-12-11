# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""Library-agnostic pipeline orchestration.

Top-level processing pipelines (fit_images, integrate_images,
load_or_process_data) and legacy wrappers. Calls into gsas/ submodules
for GSAS-II-specific operations and dispatch.py for work distribution.

Author(s): William Gonzalez
"""

import json
import os
import time
from collections import defaultdict
from datetime import datetime
from functools import partial
from typing import Any

import dask.array as da
import numpy as np
import pandas as pd

from XRD.core.data_structures import (
    GSASParams,
    PeakParams,
    Stages,
    XRDDataset,
)
from XRD.core.dispatch import (
    _distribute_frames_by_memory,
    _distribute_frames_with_peak_split,
    _distribute_histograms,
    _distribute_histograms_for_bootstrap,
    _merge_peak_split_results,
    _reassemble_frame_results,
    _resolve_dispatch_mode,
    compute_memory_budget,
    estimate_bytes_per_frame,
)
from XRD.core.gsas.fitting import (
    fit_histogram_batch,
    process_frame_batch,
)
from XRD.core.gsas.integration import integrate_batch
from XRD.core.gsas.project import (
    G2script,
    worker_gpx_path,
)
from XRD.core.image_loader import ImageLoader, validate_frame_ordering
from XRD.core.logging_config import get_logger
from XRD.core.processing_utils import null_rejected_rows

# Module logger
logger = get_logger(__name__)


# ================== DATA EXTRACTION ==================


def _extract_powder_data(histograms: list[dict], params: GSASParams) -> list[list[dict]]:
    """Extract powder pattern data from integrated histograms.

    Groups histograms by frame, extracts two_theta/intensity from each.
    Runs on rank 0 after Phase 1 integration.

    Args:
        histograms: Flat list of histogram dicts from integrate_batch
        params: GSASParams for azimuth calculation

    Returns:
        List[List[Dict]]: frames x azimuths, each dict has
            {frame, azimuth, two_theta, intensity}
    """
    frame_groups = defaultdict(list)
    for h in histograms:
        frame_groups[h["frame_index"]].append(h)

    spacing = params.spacing
    az0 = params.azimuths[0]

    results = []
    for frame_index in sorted(frame_groups.keys()):
        frame_histos = sorted(frame_groups[frame_index], key=lambda h: h["az_index"])
        powder_data = []
        for hist_item in frame_histos:
            if "two_theta" in hist_item:
                # Slim path: data already extracted on worker
                powder_data.append(
                    {
                        "frame": frame_index,
                        "azimuth": az0 + hist_item["az_index"] * spacing,
                        "two_theta": hist_item["two_theta"],
                        "intensity": hist_item["intensity"],
                    }
                )
            else:
                # Full path: extract from histo.data via G2Project
                project = G2script.G2Project(
                    newgpx=worker_gpx_path(f"intensity_extract_{os.getpid()}.gpx")
                )
                project.data[hist_item["hist_name"]] = hist_item["hist_data"]
                histo = project.histogram(hist_item["hist_name"])
                powder_data.append(
                    {
                        "frame": frame_index,
                        "azimuth": az0 + hist_item["az_index"] * spacing,
                        "two_theta": np.array(histo.getdata("X")),
                        "intensity": np.array(histo.getdata("Yobs")),
                    }
                )
                del project.data[hist_item["hist_name"]]
        results.append(powder_data)

    return results


# ================== PEAK-SPLIT DISPATCH ==================


def _process_peak_split_work_unit(
    work_unit: tuple,
    *,
    params: GSASParams,
    reference_peaks: dict | None = None,
    references_d: np.ndarray | None = None,
) -> list[dict]:
    """Unpack (frames, peak_indices) work unit and call process_frame_batch.

    Used as the map function when peak-split distribution is active.
    """
    frames, peak_indices = work_unit
    return process_frame_batch(
        frames,
        params=params,
        reference_peaks=reference_peaks,
        references_d=references_d,
        peak_indices=peak_indices,
    )


def _chunk_frames_for_integration(frames, executor, params, n_workers, n_frames, label):
    """Split frames into integration work-item chunks.

    On shared-memory executors (Local/Serial) the batch size is derived from
    *actually-available* RAM (``dispatch.compute_memory_budget``) so peak memory
    stays bounded regardless of dataset size — producing many small contiguous
    chunks that a concurrency-capped pool drains without overcommitting. On
    distributed (MPI) executors the legacy one-chunk-per-worker split is kept
    (per-rank RAM is managed by the scheduler).

    Returns ``(chunks, effective_workers)``; pass ``effective_workers`` to
    ``executor.map(..., max_in_flight=effective_workers)``.
    """
    is_shared = getattr(executor, "is_shared_memory", lambda: False)()
    if not is_shared:
        chunks = [frames[i :: min(n_workers, n_frames)] for i in range(min(n_workers, n_frames))]
        chunks = [c for c in chunks if c]
        logger.info(
            "integrate (%s): %d frames, %d workers (distributed)", label, n_frames, n_workers
        )
        return chunks, min(n_workers, n_frames)

    import psutil

    available = psutil.virtual_memory().available
    bytes_per_frame = estimate_bytes_per_frame(params.detector_size)
    n_az = max(1, int(params.total_angle() / params.spacing))
    mem_fraction = getattr(executor, "memory_fraction", None)
    budget = compute_memory_budget(
        available,
        n_frames=n_frames,
        n_azimuths=n_az,
        **({"safety_fraction": mem_fraction} if mem_fraction else {}),
    )
    chunks, eff, batch_size = _distribute_frames_by_memory(
        frames,
        n_workers,
        budget_bytes=budget,
        bytes_per_frame=bytes_per_frame,
        force_batch_size=getattr(executor, "force_batch_size", None),
    )
    logger.info(
        "integrate (%s): %d frames, %d workers -> memory-aware %d chunks x ~%d frames, "
        "%d concurrent (avail=%.1f GB, budget=%.1f GB, %.1f MB/frame)",
        label,
        n_frames,
        n_workers,
        len(chunks),
        batch_size,
        eff,
        available / 1e9,
        budget / 1e9,
        bytes_per_frame / 1e6,
    )
    if budget == 0:
        logger.warning(
            "Available RAM is below the parent output array + reserve for %d frames; "
            "using minimal %d-frame batches (slow). Consider fewer frames per run or "
            "more memory.",
            n_frames,
            batch_size,
        )
    return chunks, eff


def _integrate_frame_list(
    frames: list,
    params: GSASParams,
    executor: Any,
    *,
    dispatch_mode: str = "auto",
    label: str = "sample",
) -> list[list[dict]]:
    """Distribute a pre-discovered frame list through 2D→1D integration.

    Shared engine for integrate_images() (sample frames) and
    integrate_reference_images() (reference frames). Because both paths use the
    same integrate_batch machinery and the same params, the resulting 2θ grid
    and azimuth bins are identical — a prerequisite for a valid reference
    pattern.

    Args:
        frames: Pre-discovered frame list (ImageFrameInfo objects).
        params: Processing parameters.
        executor: Parallel executor (MPI or Dask).
        dispatch_mode: Accepted for signature parity; integration is always
                       per-frame regardless of mode.
        label: "sample" or "reference" — used only in log messages.

    Returns:
        List[List[Dict]]: frames × azimuths, each dict has
            {frame, azimuth, two_theta, intensity}. Empty list if all fail.
    """
    int_start = time.time()

    n_workers = executor.get_worker_count()
    n_frames = len(frames)

    # Distribute frames to workers (integration is embarrassingly parallel).
    # Memory-aware on shared-memory executors so peak RAM stays bounded.
    int_chunks, eff_workers = _chunk_frames_for_integration(
        frames, executor, params, n_workers, n_frames, label
    )

    # slim=True: integration-only path returns just two_theta/intensity per
    # azimuth (lighter to accumulate & ship; consumed by _extract_powder_data).
    integrate_processor = partial(integrate_batch, params=params, slim=True)
    int_results = executor.map(
        integrate_processor, int_chunks, total_frames=n_frames, max_in_flight=eff_workers
    )

    # Collect results with error handling
    all_histograms = []
    all_errors = []
    for batch in int_results:
        if isinstance(batch, dict):
            all_histograms.extend(batch.get("histograms", []))
            all_errors.extend(batch.get("errors", []))
        elif isinstance(batch, list):  # backward compat
            all_histograms.extend(batch)
        elif batch is None:
            all_errors.append("Batch returned None (worker crashed or setup failure)")

    if all_errors:
        logger.error(
            f"Integration errors ({label}): {len(all_errors)} failures out of {n_frames} frames"
        )
        for err in all_errors[:5]:
            logger.error(f"  {err}")
        if len(all_errors) > 5:
            logger.error(f"  ... and {len(all_errors) - 5} more errors")

    if not all_histograms:
        logger.warning(f"integrate ({label}): No histograms produced — all frames failed")
        return []

    # Extract powder data → List[List[Dict]] (frames × azimuths)
    results = _extract_powder_data(all_histograms, params)

    elapsed = time.time() - int_start
    fps = n_frames / elapsed if elapsed > 0 else 0
    logger.info(
        f"[BENCHMARK] integrate ({label}): {len(results)} frames in {elapsed:.1f}s ({fps:.1f} fps)"
    )

    return results


def integrate_images(
    params: GSASParams, executor: Any, dispatch_mode: str = "auto"
) -> list[list[dict]]:
    """Pure 2D→1D integration. No peaks, no references, no fitting.

    Discovers sample frames, distributes integration across workers via
    integrate_batch(), and returns raw powder data grouped by frame.

    Args:
        params: Processing parameters (needs image_file, frames, step,
                control_file, mask_file, azimuths, spacing)
        executor: Parallel executor (MPI or Dask)
        dispatch_mode: "auto", "frame", or "azimuthal" (integration is
                       always per-frame regardless of mode)

    Returns:
        List[List[Dict]]: frames × azimuths, each dict has
            {frame, azimuth, two_theta, intensity}
        Empty list if all frames fail integration.
    """
    # Discover sample frames
    sample_frames = ImageLoader.discover_frames(
        directory=params.image_file(),
        start_frame=params.frames[0],
        end_frame=params.frames[1],
        step=params.step,
    )

    if not sample_frames:
        logger.error("integrate_images: No sample images found")
        return []

    if not validate_frame_ordering(sample_frames):
        logger.warning("Sample frame ordering may be incorrect")

    return _integrate_frame_list(
        sample_frames, params, executor, dispatch_mode=dispatch_mode, label="sample"
    )


def integrate_reference_images(
    params: GSASParams, executor: Any, dispatch_mode: str = "auto"
) -> list[list[dict]] | None:
    """Integrate reference images (recipe ``refs_path``) with the SAME binning
    as the sample patterns produced by ``integrate_images()``.

    Uses the identical ``integrate_batch`` machinery and the same ``params``,
    so the 2θ grid and azimuth bins match the sample exactly — required for a
    valid reference/background pattern.

    Unlike the fitting pipeline (``fit_images``), this does NOT bootstrap a
    reference from the first sample frames when ``refs_path`` is unset: a raw
    intensity "reference" silently taken from sample frames would be misleading
    for background subtraction. When no reference is defined or found, returns
    ``None`` and the caller stores no reference.

    Args:
        params: Processing parameters (reference dir via ``ref_file()``).
        executor: Parallel executor (MPI or Dask).
        dispatch_mode: Accepted for parity; integration is always per-frame.

    Returns:
        List[List[Dict]] (frames × azimuths) of reference powder data, or
        ``None`` when no reference is defined / discoverable.
    """
    refs_path = params.ref_file()
    if not refs_path:
        logger.info("integrate_reference_images: no refs_path — no reference intensity stored")
        return None

    try:
        ref_frames = ImageLoader.discover_frames(
            directory=refs_path, start_frame=0, end_frame=-1, step=1
        )
    except (FileNotFoundError, ValueError, OSError) as e:
        logger.warning(f"integrate_reference_images: refs_path invalid ({e}) — skipping reference")
        return None

    if not ref_frames:
        logger.info("integrate_reference_images: no reference frames found — skipping reference")
        return None

    if not validate_frame_ordering(ref_frames):
        logger.warning("Reference frame ordering may be incorrect")

    logger.info(f"integrate_reference_images: {len(ref_frames)} reference frames")
    return _integrate_frame_list(
        ref_frames, params, executor, dispatch_mode=dispatch_mode, label="reference"
    )


def fit_images(params: GSASParams, executor: Any, dispatch_mode: str = "auto") -> XRDDataset:
    """
    Fit peaks on all images and return unified XRD dataset.

    This is the peak-fitting pipeline: reference processing → sample
    processing → XRDDataset. For pure integration without fitting,
    use integrate_images() instead.

    Args:
        params: Processing parameters
        executor: Parallel executor (MPI or Dask)
        dispatch_mode: "auto", "frame", or "azimuthal" (CLI override)

    Returns:
        XRDDataset with fitted peak data
    """
    run_start = time.time()

    # Layer 2 (in-run) auto peak detection: if the recipe enabled auto_peaks but left
    # active_peaks empty (e.g. no pattern was available at recipe-load), integrate the
    # images once (no fitting) and detect peaks from the measured pattern BEFORE any
    # fitting path consumes params.get_active_peak_positions(). No-op when peaks already
    # exist or auto_peaks is off, so existing recipes are completely unaffected.
    if getattr(params, "auto_peaks", False) and not params.active_peaks:
        from XRD.core.auto_peaks_integration import (
            detect_active_peaks,
            pattern_from_integration,
        )

        logger.info("auto_peaks: integrating images to detect peaks (no fitting yet)...")
        try:
            integ = integrate_images(params, executor, dispatch_mode=dispatch_mode)
            tt, inten = pattern_from_integration(integ)
            if tt is not None and inten is not None:
                detect_kwargs = dict(getattr(params, "auto_peaks_options", None) or {})
                detected = detect_active_peaks(tt, inten, **detect_kwargs)
                if detected:
                    params.active_peaks = detected
                    logger.info("auto_peaks: detected %d peak(s) in-run.", len(detected))
                else:
                    logger.warning("auto_peaks: no peaks detected in the integrated pattern.")
            else:
                logger.warning("auto_peaks: integration produced no usable 1D pattern.")
        except Exception as exc:
            logger.error("auto_peaks in-run detection failed: %s", exc)

    # Process reference images using ImageLoader
    # If no dedicated reference path, bootstrap from first 10 sample frames
    refs_path = params.ref_file()
    ref_frames = []

    if refs_path:
        logger.info("Discovering reference image frames...")
        ref_frames = ImageLoader.discover_frames(
            directory=refs_path, start_frame=0, end_frame=-1, step=1
        )

    if not ref_frames:
        # No dedicated references — use first 10 sample frames as stand-in
        logger.info("No reference images found — bootstrapping from first sample frames...")
        sample_frames_for_refs = ImageLoader.discover_frames(
            directory=params.image_file(),
            start_frame=params.frames[0],
            end_frame=params.frames[1],
            step=params.step,
        )
        if not sample_frames_for_refs:
            raise FileNotFoundError("No reference or sample images found")
        ref_frames = sample_frames_for_refs[: min(10, len(sample_frames_for_refs))]
        logger.info(f"Using first {len(ref_frames)} sample frames as reference bootstrap")

    # Validate frame ordering
    if not validate_frame_ordering(ref_frames):
        logger.warning("Reference frame ordering may be incorrect")

    logger.info(f"Found {len(ref_frames)} reference frames")

    reference_values = None
    reference_d_array = None
    reference_raw = None
    measurement_cols = [
        "pos",
        "area",
        "sigma",
        "gamma",
        "d",
        "intensity",
        "fwhm",
        "wR",
        "chi2",
        "fit_ok",
        "pos_esd",
        "area_esd",
        "sigma_esd",
        "gamma_esd",
        "raw_snr",
        "local_rwp",
    ]
    intplot_mode = params.get_intplot_mode()
    if intplot_mode != "disabled":
        logger.warning("=" * 80)
        logger.warning(f"INTENSITY PLOT MODE ('{intplot_mode}'): Peak refinement will NOT run")
        logger.warning("Set intplot_export=false in recipe for full peak fitting")
        logger.warning("=" * 80)
    if intplot_mode == "disabled":
        n_workers = executor.get_worker_count()
        n_frames = len(ref_frames)
        n_azimuths_expected = int(params.total_angle() / params.spacing)
        resolved_mode = _resolve_dispatch_mode(dispatch_mode, n_workers, n_frames)

        logger.info(f"=== REFERENCE PROCESSING: {n_frames} frames, {n_workers} workers ===")
        logger.info(f"  Dispatch mode: {resolved_mode} (configured: {dispatch_mode})")
        logger.info(f"  Isolate peaks: {getattr(params, 'isolate_peaks', False)}")
        logger.info(
            f"  Expected histograms: {n_frames * n_azimuths_expected} ({n_frames} frames × {n_azimuths_expected} azimuths)"
        )
        logger.info(f"  Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")

        try:
            ref_start = time.time()

            if resolved_mode == "frame":
                # === FRAME MODE: Each worker integrates + fits entire frames ===
                n_peaks_count = len(params.get_active_peak_positions())

                if getattr(params, "isolate_peaks", False) and n_peaks_count > 1:
                    # Peak-split distribution: split peaks across excess workers
                    work_units, peak_split = _distribute_frames_with_peak_split(
                        ref_frames, n_workers, n_peaks_count
                    )
                else:
                    work_units, peak_split = None, False

                if peak_split:
                    logger.info(f"  Frame mode (peak-split): {len(work_units)} work units")
                    processor = partial(
                        _process_peak_split_work_unit, params=params, reference_peaks=None
                    )
                    total_pings = sum(len(wu[0]) for wu in work_units)
                    batch_results = executor.map(processor, work_units, total_frames=total_pings)

                    flat = [
                        r
                        for batch in batch_results
                        if isinstance(batch, list)
                        for r in batch
                        if r is not None
                    ]
                    ref_results = _merge_peak_split_results(flat, n_peaks_count)
                else:
                    chunks, eff_workers = _chunk_frames_for_integration(
                        ref_frames, executor, params, n_workers, n_frames, "reference (frame mode)"
                    )
                    processor = partial(process_frame_batch, params=params, reference_peaks=None)
                    logger.info(
                        f"  Frame mode: {len(chunks)} work units, ~{n_frames // max(1, len(chunks))} frames/worker"
                    )

                    batch_results = executor.map(
                        processor, chunks, total_frames=n_frames, max_in_flight=eff_workers
                    )

                    ref_results = [
                        r
                        for batch in batch_results
                        if isinstance(batch, list)
                        for r in batch
                        if r is not None
                    ]

            else:
                # === AZIMUTHAL MODE: Phase 1 integrate all, Phase 2 fit all histograms ===
                # Phase 1: Integration (memory-aware on shared-memory executors)
                int_chunks, eff_workers = _chunk_frames_for_integration(
                    ref_frames, executor, params, n_workers, n_frames, "reference"
                )
                integrate_processor = partial(integrate_batch, params=params)

                phase1_start = time.time()
                int_results = executor.map(
                    integrate_processor,
                    int_chunks,
                    total_frames=n_frames,
                    max_in_flight=eff_workers,
                )

                all_ref_histograms = []
                ref_errors = []
                for batch in int_results:
                    if isinstance(batch, dict):
                        all_ref_histograms.extend(batch.get("histograms", []))
                        ref_errors.extend(batch.get("errors", []))
                    elif isinstance(batch, list):
                        all_ref_histograms.extend(batch)
                    elif batch is None:
                        ref_errors.append("Batch returned None (worker crashed)")

                if ref_errors:
                    logger.error(f"Reference integration errors: {len(ref_errors)} failures")
                    for err in ref_errors[:5]:
                        logger.error(f"  {err}")

                phase1_elapsed = time.time() - phase1_start
                logger.info(
                    f"[BENCHMARK] Ref Phase 1 complete: {len(all_ref_histograms)} histograms in {phase1_elapsed:.1f}s"
                )

                if not all_ref_histograms:
                    raise RuntimeError(
                        "Phase 1 produced no histograms — all reference frames failed integration"
                    )

                # Phase 2: Fitting (scatter_map for efficient distribution)
                logger.info(
                    f"=== PHASE 2: Fitting {len(all_ref_histograms)} reference histograms ==="
                )
                logger.info(
                    f"  Histograms per worker: ~{len(all_ref_histograms) // max(1, min(n_workers, len(all_ref_histograms)))}"
                )
                logger.info("  Bootstrap: same-azimuth grouping (cold start → warm start)")

                fit_chunks = _distribute_histograms_for_bootstrap(all_ref_histograms, n_workers)
                shared_fit_data: dict[str, Any] = {"params": params, "reference_peaks": None}

                phase2_start = time.time()
                fit_results = executor.scatter_map(
                    fit_histogram_batch, fit_chunks, shared_data=shared_fit_data
                )
                phase2_elapsed = time.time() - phase2_start

                ref_results = _reassemble_frame_results(fit_results, params)

                logger.info(f"[BENCHMARK] Ref Phase 2 complete: fitted in {phase2_elapsed:.1f}s")

            ref_elapsed = time.time() - ref_start
            logger.info(
                f"[BENCHMARK] Reference total: {ref_elapsed:.1f}s ({ref_elapsed / 60:.1f} min) [{resolved_mode} mode]"
            )

            # Check for excessive failures
            failed_count = sum(1 for r in ref_results if not (isinstance(r, dict) and "peaks" in r))
            if failed_count > 0:
                failure_rate = failed_count / len(ref_results) if ref_results else 1.0
                logger.warning(
                    f"{failed_count}/{len(ref_results)} reference frames had failures ({failure_rate * 100:.1f}%)"
                )
                if failure_rate > 0.1:
                    error_msg = f"Too many reference frames failed ({failed_count}/{len(ref_results)}). Aborting recipe."
                    logger.error(error_msg)
                    raise RuntimeError(error_msg)

        except TimeoutError as e:
            logger.error(f"TIMEOUT during reference processing: {e}")
            raise
        except Exception as e:
            logger.error(f"ERROR during reference processing: {e}")
            raise

        logger.info("=" * 80)
        logger.info("REFERENCE PROCESSING COMPLETE - Beginning reference data averaging")
        logger.info(f"Current time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("=" * 80)

        # Reference results are dicts with 'peaks' (list of DataFrames) and 'powder' data
        # Filter out failed results (None or error strings) and extract peak results
        ref_peak_results = [r["peaks"] for r in ref_results if isinstance(r, dict) and "peaks" in r]

        # Calculate average reference values for ALL measurements
        refs_per_peaks = [list(x) for x in zip(*ref_peak_results, strict=False)]
        n_peaks = len(refs_per_peaks)
        n_azimuths = int(params.total_angle() / params.spacing)

        # Create numpy arrays for all reference measurements (peaks x azimuths).
        # NaN default (matches sample dataset convention) — the warm-start path in
        # fitting.py:88-114 already filters non-finite refs via np.isfinite,
        # which now distinguishes "no reference for this az" from "reference
        # was a real zero". Useful for Phase B Q3 (reference quality audit).
        reference_values = {}
        for measurement in measurement_cols:
            reference_values[measurement] = np.full((n_peaks, n_azimuths), np.nan, dtype="float32")

        # Per-frame raw reference values: (peaks, ref_frames, azimuths, measurements)
        n_ref_frames = len(refs_per_peaks[0]) if refs_per_peaks else 0
        reference_raw = np.full(
            (n_peaks, n_ref_frames, n_azimuths, len(measurement_cols)), np.nan, dtype="float32"
        )

        # C3: aggregate only frames whose fit_ok==1 for this (peak, az). Frames
        # where the fit collapsed (pinned position / runaway FWHM / clamped
        # area) are excluded from the median, so the reference is built from
        # trustworthy fits only. If no frames pass for a (peak, az), the
        # corresponding reference_values stay NaN (default), and the warm-start
        # path at fitting.py:108-113 falls through to cold-start (which is now
        # C1's data-derived initial area). Old data without a 'fit_ok' column
        # is treated as all-OK for back-compat.
        n_excluded = 0
        n_used = 0
        for peak_idx, ref_peak in enumerate(refs_per_peaks):
            for az_idx in range(n_azimuths):
                expected_az = params.azimuths[0] + az_idx * params.spacing
                # Pre-pass: which frames have an OK fit for this (peak, az)?
                good_frames = set()
                for frame_idx, df in enumerate(ref_peak):
                    if "azimuth" not in df.columns:
                        continue
                    az_match = df[np.isclose(df["azimuth"], expected_az, atol=params.spacing * 0.1)]
                    if az_match.empty:
                        continue
                    if "fit_ok" in df.columns:
                        ok_val = az_match.iloc[0]["fit_ok"]
                        # NaN fit_ok = couldn't decide → include (don't penalize old data path);
                        # 1.0 = good; 0.0 = exclude.
                        if not np.isnan(ok_val) and ok_val < 0.5:
                            n_excluded += 1
                            continue
                    good_frames.add(frame_idx)
                    n_used += 1
                # Aggregation pass: median only over good frames; raw stores all values.
                for m_idx, measurement in enumerate(measurement_cols):
                    values = []
                    for frame_idx, df in enumerate(ref_peak):
                        if measurement not in df.columns or "azimuth" not in df.columns:
                            continue
                        az_match = df[
                            np.isclose(df["azimuth"], expected_az, atol=params.spacing * 0.1)
                        ]
                        if az_match.empty:
                            continue
                        val = az_match.iloc[0][measurement]
                        if np.isnan(val):
                            continue
                        # raw zarr always sees the value (diagnostic record)
                        reference_raw[peak_idx, frame_idx, az_idx, m_idx] = val
                        # aggregated reference only includes fit_ok=1 frames
                        if frame_idx in good_frames:
                            values.append(val)
                    if values:
                        reference_values[measurement][peak_idx, az_idx] = np.median(values)
                    # else: stays NaN (default) → warm-start falls through to cold-start

        logger.info(
            f"Built reference_raw: shape={reference_raw.shape} "
            f"({n_ref_frames} reference frames). "
            f"Frame×az slots used={n_used}, excluded for fit_ok=0={n_excluded}."
        )

        reference_d_array = reference_values["d"]

        # Defensive negative-clamp on sigma/gamma — should not trigger after C2's
        # fit_ok filter (compute_fit_ok rejects negative widths). The previous
        # area<0.1→0.1 clamp has been removed: with C3, area is either a real
        # value from fit_ok=1 frames or NaN, and the warm-start path at
        # fitting.py:108-113 handles NaN correctly (falls through to cold-start).
        clamped = 0
        for peak_idx in range(n_peaks):
            for az_idx in range(n_azimuths):
                if reference_values["sigma"][peak_idx, az_idx] < 0:
                    reference_values["sigma"][peak_idx, az_idx] = 0.0
                    clamped += 1
                if reference_values["gamma"][peak_idx, az_idx] < 0:
                    reference_values["gamma"][peak_idx, az_idx] = 0.0
                    clamped += 1
        if clamped > 0:
            logger.warning(
                f"Clamped {clamped} negative sigma/gamma reference values to 0.0 "
                f"(should not happen with C2 fit_ok filter — investigate)"
            )

        active_peaks = params.get_active_peak_positions()
        logger.info(f"Calculated reference values ({n_peaks} peaks × {n_azimuths} azimuths):")
        for peak_idx in range(n_peaks):
            nominal = active_peaks[peak_idx] if peak_idx < len(active_peaks) else 0
            logger.info(f"  Peak {peak_idx} (nominal {nominal:.2f}°):")
            for measurement, array in reference_values.items():
                row = array[peak_idx]
                nonzero = row[row != 0]
                if len(nonzero) > 0:
                    med = np.median(nonzero)
                    # Flag values deviating >10× from median as outliers
                    outliers = int(np.sum(np.abs(nonzero - med) > 10 * max(np.abs(med), 1e-6)))
                    logger.info(
                        f"    {measurement}: {len(nonzero)}/{n_azimuths} bins "
                        f"(median={med:.4f}, outliers={outliers})"
                    )
                else:
                    logger.warning(f"    {measurement}: 0/{n_azimuths} bins — all zero!")

    # Process sample images using ImageLoader
    logger.info("=" * 80)
    logger.info("STARTING SAMPLE IMAGE PROCESSING")
    logger.info(f"Current time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 80)
    logger.info("Discovering sample image frames...")
    sample_frames = ImageLoader.discover_frames(
        directory=params.image_file(),
        start_frame=params.frames[0],
        end_frame=params.frames[1],
        step=params.step,
    )

    if not sample_frames:
        raise FileNotFoundError("No sample images found")

    # Validate frame ordering
    if not validate_frame_ordering(sample_frames):
        logger.warning("Sample frame ordering may be incorrect")

    logger.info(f"Found {len(sample_frames)} sample frames")

    n_workers = executor.get_worker_count()
    n_frames = len(sample_frames)
    n_azimuths_expected = int(params.total_angle() / params.spacing)
    resolved_mode = _resolve_dispatch_mode(dispatch_mode, n_workers, n_frames)

    # Rolling-window pre-fit smoothing requires Phase 1/Phase 2 split (all frames
    # resident before any are fit). Frame mode integrates+fits per worker with no
    # cross-frame visibility, so fail fast rather than silently skipping.
    if getattr(params, "rolling_window", 0) > 0 and resolved_mode != "azimuthal":
        raise ValueError(
            f"rolling_window={params.rolling_window} requires azimuthal dispatch mode "
            f"(resolved: {resolved_mode}). Pass dispatch_mode='azimuthal' or leave as "
            "'auto' with enough frames to trigger azimuthal mode."
        )

    # === FULL OUTPUT MODE: save intensity data via integrate_images() before fitting ===
    save_full = getattr(params, "save_full_powder", False)
    if save_full:
        logger.info("=== FULL OUTPUT MODE: extracting intensity data before fitting ===")
        intensity_results = integrate_images(params, executor, dispatch_mode=dispatch_mode)
        if intensity_results:
            from XRD.visualization.plotting import plot_intensity_patterns

            # Integrate reference images (refs_path) with matching binning, if defined,
            # so the intensity_data.zarr side-product carries a reference pattern too.
            ref_intensity = integrate_reference_images(
                params, executor, dispatch_mode=dispatch_mode
            )
            logger.info("Saving intensity data (zarr only, no plots)...")
            plot_intensity_patterns(
                intensity_results,
                params,
                sample_frames,
                generate_plots=False,
                reference_powder_data_list=ref_intensity,
            )
            logger.info("Intensity data saved. Continuing with peak fitting...")
        else:
            logger.warning(
                "Full mode: intensity integration produced no data, continuing with fitting..."
            )

    logger.info(f"=== SAMPLE PROCESSING: {n_frames} frames, {n_workers} workers ===")
    logger.info(f"  Dispatch mode: {resolved_mode} (configured: {dispatch_mode})")
    logger.info(f"  Isolate peaks: {getattr(params, 'isolate_peaks', False)}")
    logger.info(
        f"  Expected histograms: {n_frames * n_azimuths_expected} ({n_frames} frames × {n_azimuths_expected} azimuths)"
    )
    logger.info(f"  Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    try:
        sample_start = time.time()

        if resolved_mode == "frame":
            # === FRAME MODE: Each worker integrates + fits entire frames ===
            n_peaks_count = len(params.get_active_peak_positions())

            if getattr(params, "isolate_peaks", False) and n_peaks_count > 1:
                # Peak-split distribution: split peaks across excess workers
                work_units, peak_split = _distribute_frames_with_peak_split(
                    sample_frames, n_workers, n_peaks_count
                )
            else:
                work_units, peak_split = None, False

            if peak_split:
                logger.info(f"  Frame mode (peak-split): {len(work_units)} work units")
                processor = partial(
                    _process_peak_split_work_unit,
                    params=params,
                    reference_peaks=reference_values,
                    references_d=reference_d_array,
                )
                total_pings = sum(len(wu[0]) for wu in work_units)
                batch_results = executor.map(processor, work_units, total_frames=total_pings)

                flat = [
                    r
                    for batch in batch_results
                    if isinstance(batch, list)
                    for r in batch
                    if r is not None and not (isinstance(r, dict) and "error" in r)
                ]
                sample_results = _merge_peak_split_results(flat, n_peaks_count)
            else:
                chunks, eff_workers = _chunk_frames_for_integration(
                    sample_frames, executor, params, n_workers, n_frames, "sample (frame mode)"
                )
                processor = partial(
                    process_frame_batch,
                    params=params,
                    reference_peaks=reference_values,
                    references_d=reference_d_array,
                )
                logger.info(
                    f"  Frame mode: {len(chunks)} work units, ~{n_frames // max(1, len(chunks))} frames/worker"
                )

                batch_results = executor.map(
                    processor, chunks, total_frames=n_frames, max_in_flight=eff_workers
                )

                sample_results = [
                    r
                    for batch in batch_results
                    if isinstance(batch, list)
                    for r in batch
                    if r is not None and not (isinstance(r, dict) and "error" in r)
                ]

                # Sort by actual frame number (round-robin distribution interleaves chunks)
                sample_results.sort(
                    key=lambda r: (
                        r.get("frame_index", float("inf")) if isinstance(r, dict) else float("inf")
                    )
                )

        else:
            # === AZIMUTHAL MODE: Phase 1 integrate all, Phase 2 fit all histograms ===
            # Phase 1: Integration (memory-aware on shared-memory executors)
            phase1_start = time.time()
            int_chunks, eff_workers = _chunk_frames_for_integration(
                sample_frames, executor, params, n_workers, n_frames, "sample"
            )
            integrate_processor = partial(integrate_batch, params=params)
            int_results = executor.map(
                integrate_processor, int_chunks, total_frames=n_frames, max_in_flight=eff_workers
            )

            all_sample_histograms = []
            sample_errors = []
            for batch in int_results:
                if isinstance(batch, dict):
                    all_sample_histograms.extend(batch.get("histograms", []))
                    sample_errors.extend(batch.get("errors", []))
                elif isinstance(batch, list):
                    all_sample_histograms.extend(batch)
                elif batch is None:
                    sample_errors.append("Batch returned None (worker crashed)")

            if sample_errors:
                logger.error(f"Sample integration errors: {len(sample_errors)} failures")
                for err in sample_errors[:5]:
                    logger.error(f"  {err}")

            phase1_elapsed = time.time() - phase1_start
            logger.info(
                f"[BENCHMARK] Sample Phase 1 complete: {len(all_sample_histograms)} histograms in {phase1_elapsed:.1f}s"
            )

            # Rolling-window pre-fit smoothing (between Phase 1 and Phase 2).
            # Replaces each frame's Yobs with a window mean/sum across neighbor
            # frames per-azimuth. See XRD/processing/rolling.py.
            if getattr(params, "rolling_window", 0) > 0:
                from XRD.processing.rolling import apply_rolling_window

                roll_start = time.time()
                apply_rolling_window(
                    all_sample_histograms,
                    window=params.rolling_window,
                    mode=params.rolling_mode,
                )
                logger.info(
                    f"[BENCHMARK] Rolling window (±{params.rolling_window}, "
                    f"{params.rolling_mode}) applied in {time.time() - roll_start:.1f}s"
                )

            # Phase 2: Fitting (scatter_map for efficient distribution)
            logger.info(f"=== PHASE 2: Fitting {len(all_sample_histograms)} sample histograms ===")
            logger.info(
                f"  Histograms per worker: ~{len(all_sample_histograms) // max(1, min(n_workers, len(all_sample_histograms)))}"
            )

            phase2_start = time.time()
            fit_chunks = _distribute_histograms(all_sample_histograms, n_workers)
            shared_fit_data = {
                "params": params,
                "reference_peaks": reference_values,
                "references_d": reference_d_array,
            }
            fit_results = executor.scatter_map(
                fit_histogram_batch, fit_chunks, shared_data=shared_fit_data
            )

            sample_results = _reassemble_frame_results(
                fit_results, params, references_d=reference_d_array
            )
            phase2_elapsed = time.time() - phase2_start
            logger.info(f"[BENCHMARK] Sample Phase 2 complete: fitted in {phase2_elapsed:.1f}s")

        elapsed = time.time() - sample_start
        fps = n_frames / elapsed if elapsed > 0 else 0

        # Count failed frames
        failed_count = sum(1 for r in sample_results if not (isinstance(r, dict) and "peaks" in r))
        success_count = len(sample_results) - failed_count

        logger.info(
            f"[BENCHMARK] Sample total: {elapsed:.1f}s ({elapsed / 60:.1f} min) [{resolved_mode} mode]"
        )
        logger.info(
            f"[BENCHMARK] Performance: {fps:.1f} frames/sec, {elapsed / n_frames:.3f} sec/frame throughput"
        )
        logger.info(
            f"[BENCHMARK]   Estimated actual per-frame: ~{elapsed / n_frames * n_workers:.1f}s ({n_workers} workers)"
        )
        logger.info(
            f"Results: {success_count}/{len(sample_results)} frames succeeded, "
            f"{failed_count} failed ({100 * failed_count / max(1, len(sample_results)):.1f}% failure rate)"
        )

        # Greppable benchmark line for cross-run comparison
        nodes = int(os.environ.get("NUM_NODES", 1))
        wpn = int(os.environ.get("WORKERS_PER_NODE", n_workers))
        node_ram_gb = int(os.environ.get("NODE_RAM_GB", 256))
        ram_per_worker = node_ram_gb / wpn if wpn > 0 else 0
        logger.info(
            f"[BENCHMARK] SUMMARY: {n_frames} frames, {elapsed:.1f}s, {fps:.1f} fps, "
            f"{n_workers} workers, {nodes} nodes, {wpn} wpn, "
            f"{ram_per_worker:.1f}GB/worker, "
            f"{elapsed / n_frames:.3f} s/frame throughput, "
            f"{elapsed / n_frames * n_workers:.1f} s/frame actual, "
            f"{success_count}/{n_frames} succeeded, "
            f"mode={resolved_mode}"
        )

        # Count frames where every azimuth threw an exception (all-NaN measurements)
        nan_frame_count = 0
        for r in sample_results:
            if isinstance(r, dict) and "peaks" in r and len(r["peaks"]) > 0:
                first_peak_df = r["peaks"][0]
                if (
                    isinstance(first_peak_df, pd.DataFrame)
                    and not first_peak_df.empty
                    and first_peak_df[["pos", "area", "sigma", "gamma"]].isna().all().all()
                ):
                    nan_frame_count += 1
        if nan_frame_count > 0:
            logger.error(
                f"CRITICAL: {nan_frame_count}/{len(sample_results)} frames have ALL-NaN measurements!"
            )
            logger.error(
                "Check worker logs for details: prisma_worker_*.log in "
                "$PRISMA_LOG_DIR or the system temp dir"
            )

        # Fail-fast if too many failures
        if failed_count > 0:
            failure_rate = failed_count / len(sample_results) if sample_results else 1.0
            if failure_rate > 0.1:
                error_msg = f"Too many sample frames failed ({failed_count}/{len(sample_results)}). Aborting recipe."
                logger.error(error_msg)
                raise RuntimeError(error_msg)

    except TimeoutError as e:
        logger.error(f"TIMEOUT during sample processing: {e}")
        raise
    except Exception as e:
        logger.error(f"ERROR during sample processing: {e}")
        import traceback

        traceback.print_exc()
        raise

    # Determine actual dimensions (skip failed results: None or error strings)
    valid_results = [r for r in sample_results if isinstance(r, dict) and "peaks" in r]

    # Track which frames failed for metadata
    failed_frames = [
        idx for idx, r in enumerate(sample_results) if not (isinstance(r, dict) and "peaks" in r)
    ]
    if failed_frames:
        logger.warning(
            f"Failed frames ({len(failed_frames)}): {failed_frames[:20]}{'...' if len(failed_frames) > 20 else ''}"
        )

    logger.info("PROPERLY PROCESSED DATASET: Creating unified XRDDataset...")
    n_peaks = len(valid_results[0]["peaks"]) if valid_results else 0
    n_frames = len(sample_results)  # Keep original count for dataset dimensions
    n_azimuths = int(params.total_angle() / params.spacing)

    # Define ALL measurement columns upfront (pre-allocated, no concatenation needed)
    measurement_cols = [
        "pos",
        "area",
        "sigma",
        "gamma",
        "d",
        "intensity",
        "fwhm",
        "wR",
        "chi2",
        "fit_ok",
        "pos_esd",
        "area_esd",
        "sigma_esd",
        "gamma_esd",
        "raw_snr",
        "local_rwp",
        "strain",
        "abs strain",
        "delta d",
        "delta strain",
        "delta area",
        "delta sigma",
        "delta gamma",
        "delta fwhm",
        "delta pos",
        "delta intensity",
    ]

    # Create XRD dataset
    logger.info("Creating unified dataset...")
    xrd_dataset = XRDDataset(
        n_peaks,
        n_frames,
        n_azimuths,
        measurement_cols,
        params,
        created_timestamp=datetime.now().isoformat(),
    )

    # Fill dataset with processed data and collect powder patterns
    powder_avg_frames = []
    powder_full_frames = []
    two_theta = None

    for frame_idx, result in enumerate(sample_results):
        if not (isinstance(result, dict) and "peaks" in result):
            continue  # Skip failed frames

        # Extract peak data
        frame_peaks = result["peaks"]
        # Suppress junk from peaks that failed presence validation (fit_ok != 1)
        # so their measurement columns store the NaN missing-sentinel instead of
        # garbage. Sample-only: reference_raw deliberately keeps all values as a
        # diagnostic. Gated by params.suppress_rejected_peaks (default True).
        suppress = getattr(params, "suppress_rejected_peaks", True)
        for peak_idx, peak_df in enumerate(frame_peaks):
            if not peak_df.empty:
                if suppress:
                    peak_df = null_rejected_rows(peak_df)
                xrd_dataset.set_frame_data(peak_idx, frame_idx, peak_df)

        # Collect powder pattern data
        powder = result.get("powder", {})
        if "avg_yobs" in powder:
            powder_avg_frames.append(powder["avg_yobs"])
            if two_theta is None and "two_theta" in powder:
                two_theta = powder["two_theta"]
        if "all_yobs" in powder and powder["all_yobs"] is not None:
            powder_full_frames.append(powder["all_yobs"])

    # Attach powder pattern data to dataset
    if powder_avg_frames:
        xrd_dataset.two_theta = two_theta
        xrd_dataset.intensity_avg = np.stack(powder_avg_frames)  # (n_frames, n_bins)
        logger.info(f"Collected averaged powder patterns: shape={xrd_dataset.intensity_avg.shape}")
    else:
        xrd_dataset.two_theta = None
        xrd_dataset.intensity_avg = None

    if powder_full_frames:
        xrd_dataset.intensity_full = np.stack(powder_full_frames)  # (n_frames, n_azimuths, n_bins)
        logger.info(f"Collected full powder patterns: shape={xrd_dataset.intensity_full.shape}")
    else:
        xrd_dataset.intensity_full = None

    # Store ALL reference values in dataset for comprehensive PCT calculations
    xrd_dataset.reference_values = reference_values
    xrd_dataset.reference_d = reference_d_array  # Maintain backward compatibility
    xrd_dataset.reference_raw = reference_raw if reference_values is not None else None
    xrd_dataset.reference_raw_cols = measurement_cols if reference_values is not None else []
    xrd_dataset.failed_frames = failed_frames  # Track failed frames for metadata

    # Diagnostic: verify data was written by set_frame_data.
    # NaN is the missing-data sentinel; count finite values (real fit outputs).
    finite_after_fill = int(np.sum(np.isfinite(xrd_dataset._numpy_data)))
    total_cells = xrd_dataset._numpy_data.size
    logger.info(
        f"POST-FILL CHECK: {finite_after_fill}/{total_cells} finite values "
        f"({100 * finite_after_fill / total_cells:.2f}%)"
    )
    if finite_after_fill == 0:
        logger.error(
            "CRITICAL: No finite values written by set_frame_data! "
            "All frames failed or no fits ran."
        )

    # Calculate strain using the reference d-spacings array (before finalization)
    logger.info("Calculating strain...")
    if (
        "d" in xrd_dataset.col_idx
        and reference_d_array is not None
        and np.any(reference_d_array != 0)
    ):
        xrd_dataset.calculate_strain(reference_d_array)

    # Calculate deltas BEFORE finalization (numpy path — no dask lazy chain)
    logger.info("Calculating derived measurements...")
    for measurement in ["d", "strain", "area", "sigma", "gamma", "fwhm", "pos", "intensity"]:
        if measurement in xrd_dataset.col_idx:
            xrd_dataset.calculate_delta(measurement)

    # Diagnostic: verify data integrity before finalization
    finite_pre_final = int(np.sum(np.isfinite(xrd_dataset._numpy_data)))
    total_pre_final = xrd_dataset._numpy_data.size
    logger.info(
        f"PRE-FINALIZE CHECK: {finite_pre_final}/{total_pre_final} finite values "
        f"({100 * finite_pre_final / total_pre_final:.2f}%), "
        f"shape={xrd_dataset._numpy_data.shape}"
    )
    if finite_pre_final == 0:
        logger.error("CRITICAL: Dataset has NO finite values before finalization!")

    # Finalize: simple numpy→dask wrap (no lazy chain, all data already computed)
    xrd_dataset.finalize()

    # Update Miller indices
    miller_indices = params.get_miller_indices()
    xrd_dataset.peak_miller_indices[: len(miller_indices)] = miller_indices

    total_run_time = time.time() - run_start
    logger.info("Dataset creation complete!")
    logger.info(
        f"[BENCHMARK] Total run time: {total_run_time:.1f}s ({total_run_time / 60:.1f} min)"
    )
    return xrd_dataset


# Backward-compatible alias
process_images = fit_images


def load_or_process_data(
    params: GSASParams,
    recipe_name: str | None = None,
    available_peaks_meta: list | None = None,
    active_peaks_meta: list | None = None,
    executor: Any = None,
    force_reprocess: bool | None = None,
    dispatch_mode: str = "auto",
) -> XRDDataset:
    """
    Load existing data or process new data if not found or if force reprocessing.

    Args:
        params: Processing parameters
        recipe_name: Recipe name (used for consistent save path, stripped of .json)
        available_peaks_meta: List of dicts with available peak metadata (deprecated, use params.available_peaks)
        active_peaks_meta: List of dicts with active peak metadata (deprecated, use params.active_peaks)
        executor: Parallel executor (MPI or Dask)
        force_reprocess: If True, skip loading and reprocess. If None, check submitted_values.json.
        dispatch_mode: "auto", "frame", or "azimuthal" (CLI override)

    Returns:
        XRDDataset object (with processing_timestamp attribute set)
    """
    # Generate a single timestamp for this processing run
    from XRD.utils.path_manager import get_timestamp

    processing_timestamp = get_timestamp()

    # Use timestamp for consistent path generation
    save_path = params.save_path(processing_timestamp)

    # Determine force_reprocess: explicit parameter takes priority, fallback to JSON file
    if force_reprocess is None:
        try:
            with open("submitted_values.json") as f:
                values = json.load(f)
            force_reprocess = values.get("force_reprocess", False)
        except FileNotFoundError:
            logger.info("No submitted_values.json found, assuming no force reprocess.")
            force_reprocess = False

    if not force_reprocess:
        try:
            # Try to load existing data
            logger.info(f"Attempting to load data from {save_path}...")
            dataset = XRDDataset.load(save_path, params)
            logger.info("Successfully loaded existing dataset!")
            return dataset
        except (FileNotFoundError, OSError):
            logger.info("No existing data found. Processing images...")
    else:
        logger.info("Force reprocessing enabled. Processing images...")

    # Process new data
    dataset = fit_images(params, executor, dispatch_mode=dispatch_mode)

    if dataset is None:
        logger.warning("fit_images() returned None — no XRDDataset produced.")
        return None

    # Store processing timestamp in dataset for verification
    dataset.processing_timestamp = processing_timestamp

    # Save processed data
    logger.info(f"Saving processed data to {save_path}...")
    dataset.save(save_path)
    logger.info("Data saved successfully!")

    return dataset


def subtract_datasets(
    before: XRDDataset, after: XRDDataset, measurements: list[str], shift_val: int = 0
) -> XRDDataset:
    """
    Calculate differences between before and after datasets.

    Args:
        before: Data from before treatment
        after: Data from after treatment
        measurements: List of measurements to calculate differences for
        shift_val: Shift to apply for alignment

    Returns:
        XRDDataset containing difference data
    """
    # Ensure both datasets are finalized
    if before.data is None:
        before.finalize()
    if after.data is None:
        after.finalize()

    # Create new dataset for differences (stage inherits from `after`).
    diff_params = after.params

    # Create difference dataset with same columns as after (diff columns added later)
    diff_dataset = XRDDataset(
        after.n_peaks, after.n_frames, after.n_azimuths, after.measurement_cols.copy(), diff_params
    )

    # Copy after data into numpy array before finalize
    assert after.data is not None
    after_np = after.data.compute()
    diff_dataset._numpy_data[:] = after_np
    diff_dataset.finalize()

    # Calculate differences
    for measurement in measurements:
        if measurement in before.col_idx and measurement in after.col_idx:
            before_data = before.get_measurement(measurement)
            after_data = after.get_measurement(measurement)

            # Apply shift if specified
            if shift_val != 0:
                if shift_val > 0:
                    # Shift after data down
                    after_data = da.roll(after_data, shift_val, axis=1)
                    after_data[:, :shift_val] = da.nan
                else:
                    # Shift before data down
                    before_data = da.roll(before_data, -shift_val, axis=1)
                    before_data[:, :(-shift_val)] = da.nan

            # Calculate difference
            diff_data = after_data - before_data
            diff_dataset.add_measurement(f"diff {measurement}", diff_data)

    return diff_dataset


# ================== MAIN EXECUTION ==================


def main() -> None:
    """Example usage of the unified processing module."""
    from XRD.hpc.cluster import get_executor

    executor = get_executor()

    # Define peak configuration
    example_peak = PeakParams(
        name="Martensite 211", miller_index="211", position=8.46, limits=(7.2, 9.0)
    )

    # Define processing parameters (replace the placeholder paths with real ones)
    parameters = GSASParams(
        images_path="path/to/images",
        refs_path="path/to/refs",
        home_dir="path/to/workspace",
        control_file="path/to/calibration.imctrl",
        mask_file="path/to/mask.immask",
        intplot_export=False,
        sample="Sample1",
        setting="Setting1",
        stage=Stages.EX,
        notes="",
        exposure=1.0,
        active_peaks=[example_peak],
        azimuths=(0, 360),
        frames=(0, -1),
        spacing=5,
        step=1,
        # Detector & beam parameters (Pilatus 300K-W, typical synchrotron)
        pixel_size=(172.0, 172.0),  # microns
        wavelength=0.240,  # Angstroms
        detector_size=(1475, 1679),  # pixels
    )

    # Load or process data
    dataset = load_or_process_data(parameters, executor=executor)

    logger.info("Processing complete!")
    assert dataset.data is not None
    logger.info(f"Dataset shape: {dataset.data.shape}")
    logger.info(f"Available measurements: {dataset.measurement_cols}")

    executor.close()


if __name__ == "__main__":
    main()
