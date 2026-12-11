# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""Automatic peak detection wired into the processing pipeline.

PRISMA recipes normally require the user to pre-pick ``active_peaks``. This module
lets the software fill them itself, from the measured 1D pattern, in two places:

1. **Recipe load** (``XRD.processing.recipes``): when a recipe sets
   ``"auto_peaks": true`` and provides a 1D pattern file via
   ``"auto_peaks_pattern"``, peaks are detected and used as ``active_peaks``.
2. **In-run** (``XRD.core.pipeline.load_or_process_data``): when ``active_peaks`` is
   still empty at run time and ``params.auto_peaks`` is set, peaks are detected on the
   freshly integrated pattern BEFORE fitting.

Both paths funnel through :func:`detect_active_peaks`, so the detection behaviour and
the "only act when peaks are missing / auto is on" guard live in one tested place.
The underlying detector is :mod:`XRD.core.peak_detection` (classical, numpy+scipy,
no GSAS-II / torch needed), so this module is importable and testable without a
GSAS-II installation.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from XRD.core.logging_config import get_logger

if TYPE_CHECKING:
    from XRD.core.data_structures import GSASParams, PeakParams, XRDDataset

logger = get_logger(__name__)


def read_xy(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read a two-column (2-theta, intensity) pattern file; comma or whitespace sep.

    Mirrors the loader used by ``XRD.tools.auto_peaks`` so the recipe path and the
    CLI accept identical files.
    """
    for delim in (",", None):
        try:
            arr = np.loadtxt(path, delimiter=delim, comments="#")
        except Exception:
            continue
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return arr[:, 0].astype(float), arr[:, 1].astype(float)
    raise ValueError(
        f"{path}: could not read two numeric columns (2-theta, intensity)."
    )


def detect_active_peaks(
    two_theta: np.ndarray,
    intensity: np.ndarray,
    **detect_kwargs: Any,
) -> list[PeakParams]:
    """Detect peaks on a 1D pattern and return them as ``PeakParams``.

    Thin wrapper over :func:`XRD.core.peak_detection.detect_peak_params` kept here so
    both integration layers import one symbol. ``detect_kwargs`` are forwarded to the
    detector (e.g. ``snr``, ``shoulders``).
    """
    # Lazy import: keeps this module importable even if the detector's optional deps
    # are unavailable, and avoids import cycles through the core package.
    from XRD.core.peak_detection import detect_peak_params

    peaks = detect_peak_params(
        np.asarray(two_theta, dtype=float),
        np.asarray(intensity, dtype=float),
        name_prefix="auto",
        **detect_kwargs,
    )
    return peaks


def auto_peaks_enabled(recipe: dict) -> bool:
    """Whether a recipe opts in to automatic peak detection."""
    return bool(recipe.get("auto_peaks", False))


def fill_active_peaks_from_recipe(recipe: dict) -> list[PeakParams] | None:
    """Recipe-load hook (Layer 1).

    If ``recipe["auto_peaks"]`` is set AND a pattern file is given via
    ``recipe["auto_peaks_pattern"]``, detect peaks and return them as a list of
    ``PeakParams``. Returns ``None`` when auto-detection does not apply here (not
    enabled, or no pattern file — in which case the in-run layer will handle it).

    Never raises for a missing/opt-out recipe; a genuinely unreadable pattern file
    DOES raise, so a misconfigured recipe fails loudly rather than silently fitting
    nothing.
    """
    if not auto_peaks_enabled(recipe):
        return None
    pattern_file = recipe.get("auto_peaks_pattern")
    if not pattern_file:
        # Enabled, but no pattern at load time -> defer to the in-run layer.
        logger.info(
            "auto_peaks enabled but no 'auto_peaks_pattern' given; peaks will be "
            "detected in-run from the integrated pattern."
        )
        return None

    two_theta, intensity = read_xy(pattern_file)
    detect_kwargs = dict(recipe.get("auto_peaks_options", {}))
    peaks = detect_active_peaks(two_theta, intensity, **detect_kwargs)
    logger.info(
        "auto_peaks: detected %d peak(s) from %s", len(peaks), pattern_file
    )
    return peaks


def ensure_active_peaks(
    params: GSASParams,
    dataset: XRDDataset | None = None,
    two_theta: np.ndarray | None = None,
    intensity: np.ndarray | None = None,
) -> bool:
    """In-run hook (Layer 2).

    If ``params.active_peaks`` is empty and ``params.auto_peaks`` is set, detect peaks
    on the available 1D pattern and populate ``params.active_peaks`` in place. Returns
    True if peaks were added, False otherwise (already had peaks, auto off, or no
    pattern available).

    The pattern is taken from, in order: explicit ``two_theta``/``intensity`` args,
    then ``dataset.two_theta`` / a frame-reduced ``dataset.intensity_avg``. This runs
    before fitting, so the detected peaks drive the refinement.
    """
    if getattr(params, "active_peaks", None):
        return False  # user (or Layer 1) already provided peaks — never override
    if not getattr(params, "auto_peaks", False):
        return False  # opt-in only; unchanged behaviour for existing recipes

    tt, inten = _pattern_from_sources(dataset, two_theta, intensity)
    if tt is None or inten is None:
        logger.warning(
            "auto_peaks enabled but no 1D pattern was available for in-run "
            "detection; active_peaks remains empty."
        )
        return False

    detect_kwargs = dict(getattr(params, "auto_peaks_options", None) or {})
    peaks = detect_active_peaks(tt, inten, **detect_kwargs)
    if not peaks:
        logger.warning("auto_peaks: no peaks detected in the integrated pattern.")
        return False

    params.active_peaks = peaks
    logger.info("auto_peaks: detected %d peak(s) in-run from the integrated pattern.", len(peaks))
    return True


def pattern_from_integration(frames_azimuths: list) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Collapse ``integrate_images()`` output into a single 1D (two_theta, intensity).

    ``frames_azimuths`` is a list (frames) of lists (azimuths) of dicts, each with
    ``two_theta`` and ``intensity`` (the shape returned by
    :func:`XRD.core.pipeline.integrate_images`). We average all azimuthal slices that
    share the reference 2-theta grid, giving a clean powder pattern for detection.
    Returns (None, None) if nothing usable is present.
    """
    two_theta = None
    stack = []
    for frame in frames_azimuths or []:
        for item in frame or []:
            tt = item.get("two_theta") if isinstance(item, dict) else None
            inten = item.get("intensity") if isinstance(item, dict) else None
            if tt is None or inten is None:
                continue
            tt = np.asarray(tt, dtype=float)
            inten = np.asarray(inten, dtype=float)
            if two_theta is None:
                two_theta = tt
            if tt.shape == two_theta.shape and inten.shape == two_theta.shape:
                stack.append(inten)
    if two_theta is None or not stack:
        return None, None
    return two_theta, np.mean(np.vstack(stack), axis=0)


def _pattern_from_sources(
    dataset: XRDDataset | None,
    two_theta: np.ndarray | None,
    intensity: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Resolve a 1D (two_theta, intensity) pair from explicit args or a dataset."""
    if two_theta is not None and intensity is not None:
        return np.asarray(two_theta, float), np.asarray(intensity, float)
    if dataset is None:
        return None, None
    tt = getattr(dataset, "two_theta", None)
    avg = getattr(dataset, "intensity_avg", None)
    if tt is None or avg is None:
        return None, None
    avg = np.asarray(avg, dtype=float)
    # intensity_avg is (n_frames, n_bins); reduce to a single representative pattern.
    # max-over-frames keeps peaks that appear in any frame (operando phase changes).
    inten = avg.max(axis=0) if avg.ndim == 2 else avg
    return np.asarray(tt, float), inten
