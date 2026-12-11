# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Processing Utilities
====================
Pure functions for data extraction and calculation during processing.
"""

import logging
import os
import tempfile
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from XRD.core.image_loader import ImageFrameInfo

logger = logging.getLogger(__name__)


def prepare_frame_file(
    frame_info: "ImageFrameInfo | None",
    frame_index: int,
    original_file: str,
) -> tuple[str, str | None]:
    """
    Prepare standard file path for GSAS processing, handling multi-frame extraction if needed.

    Returns:
        tuple: (actual_file_path, temp_file_path_or_None)
    """
    if frame_info and frame_info.is_multiframe:
        from XRD.core.image_loader import ImageLoader

        temp_dir = tempfile.gettempdir()
        temp_file = os.path.join(temp_dir, f"xrd_temp_frame_{frame_index}_{os.getpid()}.tif")

        success = ImageLoader.extract_frame_to_tif(frame_info, temp_file)
        if success:
            if frame_info.metadata:
                logger.debug(
                    f"Frame {frame_index} (file frame {frame_info.file_frame_index}): {frame_info.metadata.get('DATE', 'no timestamp')}"
                )
            return temp_file, temp_file
        else:
            logger.warning(f"Failed to extract frame {frame_index}, using original file")
            return original_file, None

    return original_file, None


def estimate_initial_area(
    two_theta: np.ndarray,
    yobs: np.ndarray,
    peak_position: float,
    peak_limits: tuple[float, float],
    fwhm_init: float = 0.1,
) -> float:
    """Data-derived initial peak area for GSAS-II's add_peak.

    GSAS-II's add_peak takes area in centideg-normalized units — the peak
    shape (getFCJVoigt3) integrates to 1.0 over centidegrees, so the area
    parameter is the count of intensity·centideg under the peak. The
    default of 1 is hundreds-to-thousands too small for any real peak,
    which makes Stage 1 of the staged refinement need many more iterations
    (and risks landing in the wrong basin).

    Estimate from the integrated yobs in the peak's limits window:
        baseline = median of edge regions (outer ~10% on each side)
        peak_amp = max(yobs in inner half of window) - baseline
        area    ≈ peak_amp * fwhm_init * 100   (centideg conversion)

    Falls back to 1.0 (the GSAS-II default) when the window is empty or
    yields a non-positive amplitude — preserves prior behavior in pathological
    inputs without raising.

    Args:
        two_theta: 1D array of 2θ bin centers in degrees (from histo.getdata('X')).
        yobs: 1D array of observed intensities (from histo.getdata('Yobs')).
        peak_position: nominal 2θ of the peak (PeakParams.position).
        peak_limits: (lo, hi) in degrees from PeakParams.limits.
        fwhm_init: initial FWHM guess in degrees, default 0.1° (covers most lab/synchrotron peaks).

    Returns:
        Initial area in GSAS-II's centideg-normalized units (always ≥ 1.0).
    """
    lo, hi = peak_limits
    mask = (two_theta >= lo) & (two_theta <= hi)
    if not mask.any():
        return 1.0
    yobs_in = np.asarray(yobs)[mask]
    n = len(yobs_in)
    if n < 3:
        return 1.0
    n_edge = max(3, n // 10)
    baseline = float(np.median(np.concatenate([yobs_in[:n_edge], yobs_in[-n_edge:]])))
    inner = yobs_in[n_edge:-n_edge] if n > 2 * n_edge else yobs_in
    if len(inner) == 0:
        return 1.0
    peak_amp = float(np.max(inner)) - baseline
    if not np.isfinite(peak_amp) or peak_amp <= 0:
        return 1.0
    return max(peak_amp * fwhm_init * 100.0, 1.0)


def estimate_baseline_noise(y_window: np.ndarray, edge_frac: float = 0.1) -> tuple[float, float]:
    """Robust baseline and noise estimate from the edges of a 1D window.

    Assumes any peak sits centrally in the window, so the outer ``edge_frac`` on
    each side is pure background. Returns:
        baseline = median(edge samples)
        noise    = 1.4826 * MAD(edge samples)   (≈ Gaussian σ, outlier-robust)

    This is the reusable detection kernel: the same (baseline, noise) powers
    both per-peak presence validation (:func:`estimate_raw_snr`) and, later,
    discovery of un-listed peaks — so the thresholding logic lives in exactly
    one place.

    Args:
        y_window: 1D observed intensities inside a 2θ window.
        edge_frac: fraction of the window on EACH side treated as background
            (default 0.1 → outer ~10% per edge, minimum 3 samples per edge).

    Returns:
        (baseline, noise). ``noise`` is NaN when the window is too short
        (< 5 samples) or the edge scatter is zero/degenerate (e.g. a flat
        synthetic background), so callers can fall back rather than divide by
        zero. ``baseline`` is NaN only when the window is too short.
    """
    y = np.asarray(y_window, dtype=float)
    n = len(y)
    if n < 5:
        return (float("nan"), float("nan"))
    n_edge = max(3, int(n * edge_frac))
    edges = np.concatenate([y[:n_edge], y[-n_edge:]])
    baseline = float(np.median(edges))
    noise = 1.4826 * float(np.median(np.abs(edges - baseline)))
    if not np.isfinite(noise) or noise <= 0:
        return (baseline, float("nan"))
    return (baseline, noise)


def estimate_raw_snr(
    two_theta: np.ndarray,
    yobs: np.ndarray,
    peak_limits: tuple[float, float],
    edge_frac: float = 0.1,
) -> float:
    """Model-free peak-height signal-to-noise inside a 2θ window.

    ``SNR = (max_inner - baseline) / noise``, with baseline/noise from the window
    edges via :func:`estimate_baseline_noise`. This answers "is there actually a
    peak here?" without trusting the fit, and is used by
    :func:`XRD.core.data_structures.compute_fit_ok` as the detection fallback
    when GSAS-II provides no area ESD: an absent peak has inner intensity ≈ edge
    noise → low SNR.

    Keys off ``peak_limits`` only (NOT a fitted position), matching
    :func:`estimate_initial_area`, so a pinned/garbage fitted position can't
    bias it — and so the identical call works for un-listed peak discovery over
    an arbitrary window.

    Args:
        two_theta: 1D array of 2θ bin centers (degrees), from ``histo.getdata('X')``.
        yobs: 1D observed intensities, from ``histo.getdata('Yobs')``.
        peak_limits: (lo, hi) in degrees from ``PeakParams.limits``.
        edge_frac: fraction of the window per side used for baseline/noise.

    Returns:
        Peak-height SNR (float), or NaN when the window is empty/too short or the
        noise estimate is degenerate — so the caller falls back to the
        physical-sanity checks rather than mis-rejecting.
    """
    lo, hi = peak_limits
    tt = np.asarray(two_theta)
    mask = (tt >= lo) & (tt <= hi)
    if not mask.any():
        return float("nan")
    yin = np.asarray(yobs)[mask]
    n = len(yin)
    if n < 5:
        return float("nan")
    baseline, noise = estimate_baseline_noise(yin, edge_frac=edge_frac)
    if not np.isfinite(noise) or noise <= 0:
        return float("nan")
    n_edge = max(3, int(n * edge_frac))
    inner = yin[n_edge:-n_edge] if n > 2 * n_edge else yin
    if len(inner) == 0:
        return float("nan")
    peak_amp = float(np.max(inner)) - baseline
    if not np.isfinite(peak_amp):
        return float("nan")
    return peak_amp / noise


def compute_local_rwp(
    two_theta: np.ndarray,
    yobs: np.ndarray,
    ycalc: np.ndarray,
    peak_limits: tuple[float, float],
    weights: np.ndarray | None = None,
) -> float:
    """Weighted profile R-factor over a single peak's 2θ window.

    ``local_Rwp = sqrt( Σ_win w·(Yobs − Ycalc)² / Σ_win w·Yobs² )``

    A genuine PER-PEAK goodness-of-fit — unlike the whole-histogram Rwp GSAS-II
    returns (``wR``/``chi2``), which is shared identically across every peak in an
    azimuth. High values mean the model misfits the data in this window (e.g. a
    junk shape). Reused by :func:`XRD.core.data_structures.compute_fit_ok`'s
    opt-in ``local_rwp`` gate and stored as a diagnostic column.

    Weights default to Poisson (``w = 1/max(|Yobs|, 1)``) — the counting-statistics
    convention — when GSAS-II weights are not supplied, so the metric is
    self-contained and testable.

    Args:
        two_theta: 1D 2θ bin centers (degrees), from ``histo.getdata('X')``.
        yobs: 1D observed intensities, from ``histo.getdata('Yobs')``.
        ycalc: 1D calculated profile, from ``histo.getdata('Ycalc')``.
        peak_limits: (lo, hi) in degrees from ``PeakParams.limits``.
        weights: optional per-point weights (same length as yobs); Poisson if None
            or shape-mismatched.

    Returns:
        Local weighted R-factor (float, dimensionless), or NaN when the window is
        empty, the arrays are mismatched, or the denominator is ~0 (flat/zero data).
    """
    lo, hi = peak_limits
    tt = np.asarray(two_theta)
    yo = np.asarray(yobs, dtype=float)
    yc = np.asarray(ycalc, dtype=float)
    if tt.shape != yo.shape or yo.shape != yc.shape:
        return float("nan")
    mask = (tt >= lo) & (tt <= hi)
    if not mask.any():
        return float("nan")
    yo_w = yo[mask]
    yc_w = yc[mask]
    if weights is not None and np.asarray(weights).shape == tt.shape:
        w = np.asarray(weights, dtype=float)[mask]
    else:
        w = 1.0 / np.maximum(np.abs(yo_w), 1.0)
    denom = float(np.sum(w * yo_w * yo_w))
    if not np.isfinite(denom) or denom <= 0:
        return float("nan")
    numer = float(np.sum(w * (yo_w - yc_w) ** 2))
    if not np.isfinite(numer) or numer < 0:
        return float("nan")
    return float(np.sqrt(numer / denom))


# Physical/derived measurement columns nulled for a peak that failed presence
# validation. Diagnostics (fit_ok, wR, chi2, *_esd, local_rwp, raw_snr) and the
# azimuth/frame coordinates are deliberately NOT listed — they are kept so a
# rejected peak stays distinguishable from one that was never fit.
_SUPPRESS_NULL_COLS = (
    "pos",
    "area",
    "sigma",
    "gamma",
    "d",
    "fwhm",
    "intensity",
    "strain",
)


def null_rejected_rows(
    df: pd.DataFrame, null_cols: tuple[str, ...] = _SUPPRESS_NULL_COLS
) -> pd.DataFrame:
    """Null physical/derived columns for peak rows that failed presence validation.

    A row is suppressed when ``fit_ok != 1.0`` — i.e. ``0.0`` (definitively
    rejected) OR ``NaN`` (undecidable). This "drop when unsure" policy guarantees
    no junk is persisted: because ``XRDDataset.set_frame_data`` skips NaN inputs
    over the NaN-prefilled array, nulling these columns leaves the missing-data
    sentinel on disk. It also handles the mixed case where one fitted parameter
    is NaN (→ ``fit_ok`` NaN) but the others are finite junk.

    Kept so a rejected peak stays distinguishable from one never fit, and the
    reason is auditable: ``fit_ok``, ``wR``, ``chi2``,
    ``pos_esd``/``area_esd``/``sigma_esd``/``gamma_esd``, ``local_rwp``,
    ``raw_snr``, and the ``azimuth``/``frame`` coordinates (needed by
    ``set_frame_data`` for index placement).

    No-op when the DataFrame has no ``fit_ok`` column (back-compat) or no row is
    rejected. Does not mutate the input.

    Args:
        df: per-(peak, frame) DataFrame, one row per azimuth, as built by
            :func:`extract_peak_results` (must carry a ``fit_ok`` column to have
            any effect).
        null_cols: measurement columns to null on rejected rows.

    Returns:
        A copy with rejected rows' measurement columns set to NaN, or the
        original ``df`` when there is nothing to suppress.
    """
    if "fit_ok" not in df.columns:
        return df
    fit_ok = df["fit_ok"].to_numpy()
    reject = ~(fit_ok == 1.0)  # True for 0.0 AND NaN (NaN == 1.0 is False)
    if not reject.any():
        return df
    df = df.copy()
    present = [c for c in null_cols if c in df.columns]
    df.loc[reject, present] = np.nan
    return df


def calculate_d_spacing(two_theta: Any, wavelength: float) -> Any:
    """Calculate d-spacing from 2-theta angle (degrees) and wavelength."""
    # Bragg's law: n*lambda = 2*d*sin(theta)
    # d = lambda / (2 * sin(theta))
    # theta is two_theta / 2

    # Avoid division by zero
    theta_rad = np.deg2rad(two_theta / 2)
    sin_theta = np.sin(theta_rad)

    with np.errstate(divide="ignore", invalid="ignore"):
        d = wavelength / (2 * sin_theta)

    return d


def calculate_strain(d_spacing: Any, ref_d: float) -> Any:
    """Calculate strain from d-spacing and reference."""
    if ref_d != 0 and not np.isnan(ref_d):
        return (d_spacing - ref_d) / ref_d
    return np.nan


def extract_peak_results(
    peak_list: Any,
    frame_index: int,
    azimuth: Any,
    wavelength: float,
    references: np.ndarray | None = None,
    histo_index: int = 0,
    two_theta_array: np.ndarray | None = None,
    yobs_array: np.ndarray | None = None,
    rvals: dict[str, float] | None = None,
    fit_ok_flags: list[float] | None = None,
    esds: list[dict[str, float]] | None = None,
    raw_snr_flags: list[float] | None = None,
    local_rwp_flags: list[float] | None = None,
) -> list[pd.DataFrame]:
    """
    Extract peak parameters from GSAS PeakList into DataFrames.

    Args:
        peak_list: GSAS-II scriptable PeakList with 4-element entries per peak
                   Format: [pos, area, sigma, gamma]
                   Indices: pos=0, area=1, sigma=2, gamma=3
        frame_index: Current frame number
        azimuth: Current azimuth coordinates
        wavelength: X-ray wavelength for d-spacing calc
        references: Optional array of reference d-spacings [n_peaks, n_azimuths]
        histo_index: Index of current azimuth slice (for referencing)
        two_theta_array: Optional 1D numpy array of 2-theta bin centers from histogram.
                         Used with yobs_array to look up raw intensity at peak position.
        yobs_array: Optional 1D numpy array of observed intensities (Yobs) from histogram.
                    Must be same length as two_theta_array.
        rvals: Optional dict of GSAS-II r-factors from refine_peaks() result[3].
            Expected keys: 'Rwp' (in %), 'GOF' (reduced chi²). When provided, every
            peak DataFrame for this azimuth gets identical 'wR'/'chi2' columns
            (the values are per-histogram, not per-peak).
        fit_ok_flags: Optional list of per-peak quality flags (1.0 = ok, 0.0 = broken,
            NaN = couldn't determine). Same order as peak_list. When provided, written
            as a 'fit_ok' column on each peak's DataFrame. See _compute_fit_ok in
            fitting.py / pipeline.py for the criteria.
        esds: Optional list of per-peak ESD dicts as returned by
            data_structures.extract_peak_esds — each dict has keys
            'pos', 'area', 'sigma', 'gamma' mapping to GSAS-II parameter
            uncertainties (NaN when the parameter wasn't varied). When
            provided, written as 'pos_esd', 'area_esd', 'sigma_esd',
            'gamma_esd' columns on each peak's DataFrame.
        raw_snr_flags: Optional list of per-peak raw peak-height SNR values
            (from estimate_raw_snr), same order as peak_list. Written as a
            'raw_snr' diagnostic column (NaN when not provided/available).
        local_rwp_flags: Optional list of per-peak local R-factor values
            (from compute_local_rwp), same order as peak_list. Written as a
            'local_rwp' diagnostic column (NaN when not provided/available).

    Returns:
        List[pd.DataFrame]: List of DataFrames, one for each peak
    """
    results = []

    wR_value = float(rvals.get("Rwp", np.nan)) if isinstance(rvals, dict) else np.nan
    chi2_value = float(rvals.get("GOF", np.nan)) if isinstance(rvals, dict) else np.nan

    # Local import (avoids a circular import at module load); hoisted out of the
    # per-peak loop so it resolves once per call rather than once per peak.
    from XRD.core.data_structures import estimate_peak_fwhm

    for peak_index, peakVals in enumerate(peak_list):
        # Scriptable 4-element PeakList format — indices: pos=0, area=1, sigma=2, gamma=3.
        # Cast to float so the derived values and output columns are float64 for any
        # input type — matching the previous 2-D-list DataFrame construction exactly.
        pos = float(peakVals[0])
        area = float(peakVals[1])
        sigma = float(peakVals[2])
        gamma = float(peakVals[3])

        # d-spacing (Bragg) from the fitted position.
        # Uses the provided wavelength (caller ensures it matches params).
        d_val = calculate_d_spacing(pos, wavelength)

        # Per-peak ESDs
        if esds is not None and peak_index < len(esds):
            e = esds[peak_index]
            pos_esd = float(e.get("pos", np.nan))
            area_esd = float(e.get("area", np.nan))
            sigma_esd = float(e.get("sigma", np.nan))
            gamma_esd = float(e.get("gamma", np.nan))
        else:
            pos_esd = area_esd = sigma_esd = gamma_esd = np.nan

        # Raw observed intensity at fitted peak position (nearest 2-theta bin)
        if two_theta_array is not None and yobs_array is not None and len(two_theta_array) > 0:
            idx = np.searchsorted(two_theta_array, pos)
            idx = min(idx, len(two_theta_array) - 1)
            if idx > 0 and abs(two_theta_array[idx - 1] - pos) < abs(two_theta_array[idx] - pos):
                idx = idx - 1
            intensity = float(yobs_array[idx])
        else:
            intensity = np.nan

        # Strain relative to the reference d-spacing
        if references is not None and peak_index < references.shape[0]:
            az_idx = min(histo_index, references.shape[1] - 1)
            ref_d = references[peak_index, az_idx]
            strain = calculate_strain(d_val, ref_d)
        else:
            strain = np.nan

        # Build the whole row in ONE DataFrame construction (column order preserved).
        # Previously the frame was created with 4 columns and ~18 more were appended
        # one at a time; under pandas copy-on-write each append re-blocks the frame,
        # which is costly when this runs per peak per azimuth per frame.
        row = {
            "pos": pos,
            "area": area,
            "sigma": sigma,
            "gamma": gamma,
            "azimuth": azimuth,
            "frame": frame_index,
            "wR": wR_value,
            "chi2": chi2_value,
            "fit_ok": (
                float(fit_ok_flags[peak_index])
                if fit_ok_flags is not None and peak_index < len(fit_ok_flags)
                else np.nan
            ),
            "raw_snr": (
                float(raw_snr_flags[peak_index])
                if raw_snr_flags is not None and peak_index < len(raw_snr_flags)
                else np.nan
            ),
            "local_rwp": (
                float(local_rwp_flags[peak_index])
                if local_rwp_flags is not None and peak_index < len(local_rwp_flags)
                else np.nan
            ),
            "pos_esd": pos_esd,
            "area_esd": area_esd,
            "sigma_esd": sigma_esd,
            "gamma_esd": gamma_esd,
            "d": d_val,
            "fwhm": estimate_peak_fwhm(sigma, gamma),
            "intensity": intensity,
            "strain": strain,
        }
        results.append(pd.DataFrame([row]))

    return results
