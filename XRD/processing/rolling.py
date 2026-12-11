# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Rolling-window pre-fit smoothing along the frame axis.

For each frame i, replaces Yobs with the mean (or sum) over
Yobs[i-window : i+window+1]. Applied between Phase 1 integration
and Phase 2 fitting in azimuthal dispatch mode. Boosts SNR for
weak peaks at the cost of temporal resolution and some peak
broadening when peaks drift across the window.

Yweight is left untouched: rolling introduces correlation between
adjacent frames' residuals, so GSAS-II's reported fit uncertainties
become slightly optimistic. The fit parameter values themselves are
unaffected.

See XRD/core/data_structures.py::GSASParams.rolling_window for config
and XRD/core/pipeline.py for the call site.
"""


import numpy as np

from XRD.core.logging_config import get_logger

logger = get_logger(__name__)


def _yobs_container(hist_data: dict) -> list:
    """Return the GSAS-II PWDR powder list that holds Yobs at index 1.

    GSAS-II scriptable PWDR layout:
        hist_data['data'] == [controls_dict, [X, Yobs, Yweight, Ycalc, Ybkg, Ydiff]]
    Returning the inner list lets callers both read (powder[1]) and
    replace (powder[1] = new_array) Yobs without guessing dtype.
    """
    powder = hist_data["data"][1]
    if not isinstance(powder, list) or len(powder) < 2:
        raise TypeError(
            "rolling: expected hist_data['data'][1] to be a list [X, Yobs, ...]; "
            f"got {type(powder).__name__} of length {len(powder) if hasattr(powder, '__len__') else '?'}. "
            "GSAS-II PWDR layout may have changed."
        )
    if not isinstance(powder[1], np.ndarray):
        raise TypeError(
            "rolling: expected hist_data['data'][1][1] to be a numpy Yobs array; "
            f"got {type(powder[1]).__name__}."
        )
    return powder


def apply_rolling_window(histograms: list[dict], window: int, mode: str) -> list[dict]:
    """Replace Yobs on each histogram with a rolling window across frames.

    Groups the flat histogram list by az_index, sorts each group by
    frame_index, rolls Yobs across frames with shrink-at-edges, and
    writes the rolled values back into each entry's hist_data. The
    input list is mutated in place and returned for convenience.

    Args:
        histograms: Flat list of {frame_index, az_index, hist_name, hist_data}
            as produced by integrate_batch / _do_integration in azimuthal mode.
        window: Neighbor frames per side (>= 1). Frame i aggregates
            [max(0, i-window) : min(n, i+window+1)] — 2*window+1 frames
            in the middle, fewer at the edges.
        mode: 'mean' divides by the count of non-NaN contributions in the
            window; 'sum' accumulates without dividing.

    Returns:
        The input list with Yobs arrays replaced in place.
    """
    if window <= 0:
        return histograms
    if mode not in ("mean", "sum"):
        raise ValueError(f"mode must be 'mean' or 'sum', got {mode!r}")

    by_az: dict[int, list] = {}
    for entry in histograms:
        by_az.setdefault(entry["az_index"], []).append(entry)
    for az_entries in by_az.values():
        az_entries.sort(key=lambda e: e["frame_index"])

    frames_per_az = next((len(v) for v in by_az.values()), 0)
    logger.info(
        f"rolling: window=±{window} mode={mode} "
        f"azimuths={len(by_az)} frames_per_az={frames_per_az}"
    )
    if frames_per_az > 0 and window >= frames_per_az:
        logger.warning(
            f"rolling: window ({window}) >= frames_per_az ({frames_per_az}); "
            "every output frame collapses to the full-series mean/sum."
        )

    for az_entries in by_az.values():
        n_frames = len(az_entries)
        if n_frames == 0:
            continue

        containers = [_yobs_container(e["hist_data"]) for e in az_entries]
        # np.stack returns a fresh array (never aliasing the source yobs), and
        # yobs_stack is only read downstream, so copy=False keeps the deliberate
        # float64 upcast while skipping a redundant full-stack copy when the
        # stack is already float64 (the common GSAS case). Bit-identical.
        yobs_stack = np.stack([p[1] for p in containers], axis=0).astype(np.float64, copy=False)

        valid = np.isfinite(yobs_stack)
        data_zeroed = np.where(valid, yobs_stack, 0.0)

        # Prepend a zero row so a window [lo, hi) becomes cum[hi] - cum[lo].
        zero_row = np.zeros((1, yobs_stack.shape[1]))
        cum_sum = np.concatenate([zero_row, np.cumsum(data_zeroed, axis=0)], axis=0)
        cum_cnt = np.concatenate([zero_row, np.cumsum(valid.astype(np.float64), axis=0)], axis=0)

        rolled = np.empty_like(yobs_stack)
        for i in range(n_frames):
            lo = max(0, i - window)
            hi = min(n_frames, i + window + 1)
            win_sum = cum_sum[hi] - cum_sum[lo]
            if mode == "sum":
                rolled[i] = win_sum
            else:
                win_cnt = cum_cnt[hi] - cum_cnt[lo]
                with np.errstate(invalid="ignore", divide="ignore"):
                    rolled[i] = np.where(win_cnt > 0, win_sum / win_cnt, np.nan)

        # Replace rather than in-place write so source dtype (e.g. int) can't truncate.
        for i, powder in enumerate(containers):
            powder[1] = rolled[i]

    return histograms
