# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Automatic Peak Detection
========================
Classical (non-ML) detection of powder-diffraction peaks: finds the number and
2θ locations of peaks in a 1D pattern with no human input, so a recipe's
``active_peaks`` can be auto-populated instead of hand-entered.

Pipeline: SNIP background subtraction → robust (MAD) noise estimate → light
Gaussian smoothing → ``scipy.signal.find_peaks`` with a noise-scaled height and
prominence, plus optional second-derivative "shoulder" recovery for weak /
overlapping peaks. Deterministic, needs only numpy + scipy.

Validated on a human-labeled sample: ~0.91 precision, ~0.97 recall (F1 ≈ 0.94),
peak positions accurate to ~0.01–0.04° 2θ.

The main entry point :func:`detect_peak_params` returns ready-to-use
:class:`~XRD.core.data_structures.PeakParams`, which drop straight into
``GSASParams.active_peaks``.
"""

import logging
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks as _scipy_find_peaks
from scipy.signal import peak_prominences, peak_widths

from XRD.core.data_structures import PeakParams

if TYPE_CHECKING:
    from XRD.core.data_structures import XRDDataset

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Background / noise helpers (self-contained; GSAS-II is not required here)
# --------------------------------------------------------------------------- #


def _snip_background(y: np.ndarray, max_window: int = 40) -> np.ndarray:
    """SNIP background estimate (Ryan et al., NIMB 34 (1988) 396)."""
    y = np.asarray(y, dtype=float)
    n = y.size
    if n == 0:
        return y.copy()
    offset = float(y.min())
    v = np.log(np.log(np.sqrt(np.clip(y - offset, 0, None) + 1.0) + 1.0) + 1.0)
    for m in range(max_window, 0, -1):
        if m >= n:
            continue
        left = v.copy()
        right = v.copy()
        left[m:] = v[:-m]
        right[:-m] = v[m:]
        avg = 0.5 * (left + right)
        interior = np.zeros(n, dtype=bool)
        interior[m : n - m] = True
        v = np.where(interior, np.minimum(v, avg), v)
    bg = (np.exp(np.exp(v) - 1.0) - 1.0) ** 2 - 1.0
    return np.asarray(np.clip(bg, 0, None) + offset, dtype=float)


def _estimate_noise(y: np.ndarray) -> float:
    """Robust point-to-point noise sigma via MAD of first differences.

    Robustness for ALREADY-background-subtracted input: such patterns are mostly
    exact zeros with sparse peaks, so the MAD of their first differences is 0 and
    this would report no noise (and detection would then reject almost every peak).
    In that degenerate case, fall back to the MAD of the nonzero residuals to recover
    a real noise scale. Ordinary patterns have no zero-sea, so the first branch is
    unchanged and normal behaviour is never altered.
    """
    y = np.asarray(y, dtype=float)
    if y.size < 2:
        return 0.0
    d = np.diff(y)
    mad = float(np.median(np.abs(d - np.median(d))))
    sigma = 1.4826 * mad / np.sqrt(2.0)
    if sigma <= 0.0:
        nz = y[np.abs(y) > 0]
        if nz.size:
            sigma = 1.4826 * float(np.median(np.abs(nz - np.median(nz))))
            if sigma <= 0.0:
                sigma = float(np.median(nz)) * 0.5
    return sigma


def _resample_uniform(x: np.ndarray, y: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Resample (x, y) onto n evenly spaced points over x's range."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    xg = np.linspace(x[0], x[-1], n)
    return xg, np.interp(xg, x, y)


def _refine_centroid(x: np.ndarray, y: np.ndarray, idx: int, half: int = 3) -> float:
    """Sub-sample peak position via a local intensity-weighted centroid."""
    lo = max(0, idx - half)
    hi = min(len(x), idx + half + 1)
    w = np.clip(y[lo:hi], 0, None)
    if w.sum() <= 0:
        return float(x[idx])
    return float(np.sum(x[lo:hi] * w) / w.sum())


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #


def detect_peaks(
    two_theta: np.ndarray,
    intensity: np.ndarray,
    snr: float = 3.0,
    min_fwhm_deg: float = 0.02,
    smooth_sigma_pts: float = 0.8,
    shoulders: bool = True,
    curv_snr: float = 10.0,
    shoulder_floor: float = 0.5,
) -> dict[str, Any]:
    """Detect peaks in a 1D pattern.

    Args:
        two_theta: 1D array of 2θ values (degrees); need not be uniformly spaced.
        intensity: 1D array of intensities, same length as ``two_theta``.
        snr: detection threshold in units of noise sigma (height and prominence).
        min_fwhm_deg: minimum peak separation / width, in degrees.
        smooth_sigma_pts: Gaussian smoothing width (grid points) before finding.
        shoulders: also recover weak/overlapping peaks that appear only as a
            shoulder on a stronger peak (second-derivative test). Set False for
            maximum precision.
        curv_snr: curvature threshold (noise sigma of y'') for shoulder hits.
        shoulder_floor: keep a shoulder hit only where the smoothed intensity
            exceeds ``shoulder_floor * snr * noise`` (protects precision).

    Returns:
        dict with keys ``positions`` (list[float], 2θ), ``heights`` (list[float]),
        ``fwhm`` (list[float], degrees).
    """
    x = np.asarray(two_theta, dtype=float)
    y = np.asarray(intensity, dtype=float)
    if x.size < 2 or x.size != y.size:
        return {"positions": [], "heights": [], "fwhm": []}
    # Degenerate 2-theta axis (non-finite, or zero span because all values are equal)
    # would make the grid step dx 0/NaN and crash downstream; treat as "no peaks",
    # consistent with how every other degenerate input is handled.
    if not np.all(np.isfinite(x)) or float(x.max() - x.min()) <= 0.0:
        return {"positions": [], "heights": [], "fwhm": []}

    step = float(np.min(np.diff(np.sort(x))))
    n = round((x.max() - x.min()) / step) + 1 if step > 0 else x.size
    n = max(n, x.size)
    xg, yg = _resample_uniform(x, y, n)
    dx = (xg[-1] - xg[0]) / (n - 1) if n > 1 else 1.0

    y_corr = yg - _snip_background(yg)
    noise = _estimate_noise(y_corr) or 1.0
    y_smooth = gaussian_filter1d(y_corr, smooth_sigma_pts) if smooth_sigma_pts > 0 else y_corr

    threshold = snr * noise
    distance = max(1, round(min_fwhm_deg / dx))
    primary, _ = _scipy_find_peaks(
        y_smooth, height=threshold, prominence=threshold, distance=distance
    )
    idx_list: list[int] = list(primary)

    if shoulders:
        nd2 = -gaussian_filter1d(y_corr, max(1.0, smooth_sigma_pts), order=2)
        noise_d2 = _estimate_noise(nd2) or 1.0
        s_idx, _ = _scipy_find_peaks(nd2, height=curv_snr * noise_d2, distance=distance)
        floor = shoulder_floor * threshold
        idx_list += [int(i) for i in s_idx if y_smooth[i] > floor]

    # merge primary + shoulder candidates; dedupe within distance (keep taller)
    merged: list[int] = []
    for i in sorted(set(idx_list)):
        if merged and (i - merged[-1]) < distance:
            if y_smooth[i] > y_smooth[merged[-1]]:
                merged[-1] = i
        else:
            merged.append(i)
    idx = np.asarray(merged, dtype=int)

    if idx.size == 0:
        return {"positions": [], "heights": [], "fwhm": []}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # shoulders aren't local maxima -> zero-width warnings
        widths_pts, _, _, _ = peak_widths(y_smooth, idx, rel_height=0.5)
        _prom = peak_prominences(y_smooth, idx)[0]
    fwhm = widths_pts * dx
    positions = [float(_refine_centroid(xg, y_corr, int(i))) for i in idx]
    heights = [float(yg[int(i)]) for i in idx]
    return {
        "positions": positions,
        "heights": heights,
        "fwhm": [float(f) for f in fwhm],
    }


def detect_peak_params(
    two_theta: np.ndarray,
    intensity: np.ndarray,
    half_window: float = 0.2,
    name_prefix: str = "auto",
    **detect_kwargs: Any,
) -> list["PeakParams"]:
    """Detect peaks and return them as PeakParams, ready for ``GSASParams.active_peaks``.

    Each peak's ``limits`` window is ``max(half_window, 1.5 * FWHM)`` on each side.
    Miller index is set to ``"000"`` (unknown); rename/index downstream if desired.

    Args:
        two_theta, intensity: 1D pattern.
        half_window: minimum half-width of each peak's [low, high] limits (degrees).
        name_prefix: prefix for auto-generated peak names.
        **detect_kwargs: forwarded to :func:`detect_peaks` (snr, shoulders, ...).
    """
    res = detect_peaks(two_theta, intensity, **detect_kwargs)
    peaks: list[PeakParams] = []
    for i, pos in enumerate(res["positions"]):
        fwhm = res["fwhm"][i] if i < len(res["fwhm"]) else 0.0
        hw = max(half_window, 1.5 * fwhm) if np.isfinite(fwhm) and fwhm > 0 else half_window
        peaks.append(
            PeakParams(
                name=f"{name_prefix}-{i + 1}",
                miller_index="000",
                position=round(float(pos), 4),
                limits=(round(float(pos) - hw, 4), round(float(pos) + hw, 4)),
            )
        )
    return peaks


def detect_peaks_in_dataset(
    dataset: "XRDDataset",
    frame_reduction: str = "max",
    half_window: float = 0.2,
    **detect_kwargs: Any,
) -> list["PeakParams"]:
    """Auto-detect peaks for a whole dataset, returning PeakParams.

    Collapses ``dataset.intensity_avg`` (shape ``(n_frames, n_bins)``) across frames
    to a single high-signal pattern, then detects on ``dataset.two_theta``. ``max``
    over frames catches transient peaks; ``mean``/``sum`` also available.

    Raises:
        ValueError: if the dataset has no ``two_theta``/``intensity_avg`` populated
            (e.g. before the processing pipeline / load() has run).
    """
    if (
        getattr(dataset, "two_theta", None) is None
        or getattr(dataset, "intensity_avg", None) is None
    ):
        raise ValueError(
            "dataset.two_theta and dataset.intensity_avg must be populated "
            "(run the processing pipeline or load() first) before peak detection"
        )
    tth = np.asarray(dataset.two_theta, dtype=float)
    inten = np.asarray(dataset.intensity_avg, dtype=float)
    if inten.ndim == 2:
        reducer = {"max": np.nanmax, "mean": np.nanmean, "sum": np.nansum}[frame_reduction]
        y = reducer(inten, axis=0)
    else:
        y = inten
    return detect_peak_params(tth, y, half_window=half_window, **detect_kwargs)


# --------------------------------------------------------------------------- #
# Precision filtering + per-peak CONFIDENCE  (opt-in; additive)
# --------------------------------------------------------------------------- #
# detect_peaks() above is unchanged. The function below adds three recall-safe
# precision filters and a calibrated per-peak confidence, validated against
# independent synthetic ground truth. It is OPT-IN: callers wanting the richer,
# filtered output with confidence call detect_peaks_with_confidence(); detect_peaks()
# and detect_peak_params() keep their exact prior behaviour.


def _merge_splits(pos, height, sep_deg=0.06):
    """Collapse peaks within ``sep_deg`` of each other (the shoulder detector can
    report one physical peak as several adjacent hits), keeping the strongest in each
    cluster. ``sep_deg`` sits below the closest resolvable real peak spacing but above
    split spacing, so real close peaks survive. Returns kept indices into the
    (position-sorted) inputs."""
    if len(pos) == 0:
        return []
    order = np.argsort(pos)
    pos = np.asarray(pos)[order]
    height = np.asarray(height)[order]
    clusters = [[0]]
    for i in range(1, len(pos)):
        if pos[i] - pos[clusters[-1][-1]] <= sep_deg:
            clusters[-1].append(i)
        else:
            clusters.append([i])
    return [int(order[c[int(np.argmax(height[c]))]]) for c in clusters]


def _is_subtracted(y):
    """True when a pattern is already background-subtracted: a mostly-zero baseline.
    Such patterns carry low-angle garbage that needs rejecting; RAW patterns (sloping
    background, no zero-sea) do NOT and must not be filtered that way (doing so wrongly
    cut real peaks: 5A2 recall 0.87 -> 0.23 before this was made format-aware)."""
    y = np.asarray(y, float)
    return np.mean(np.abs(y) < 1e-9) > 0.3 or abs(np.median(y)) < 1e-6


def _garbage_ok(xg, ym, p, k=3.0, half_deg=0.08):
    """Keep ``p`` only if it rises above the GLOBAL robust baseline by > k*global
    noise. Applied ONLY to background-subtracted patterns, to drop flat low-angle
    zero-sea garbage. A global (not local) baseline is used so a real peak sitting near
    a stronger neighbour is not penalised."""
    dx = (xg[-1] - xg[0]) / (len(xg) - 1)
    j = round((p - xg[0]) / dx)
    w = max(2, round(half_deg / dx))
    peak = ym[max(0, j - w) : j + w + 1].max()
    base = np.percentile(ym, 25)
    low = ym[ym <= np.percentile(ym, 50)]
    noise = 1.4826 * np.median(np.abs(low - np.median(low))) + 1e-9
    return (peak - base) > k * noise


def _consecutive_run(xg, frames, p, sig=4.0, half_deg=0.08):
    """Longest run of consecutive frames in which a >=``sig``-sigma local bump exists
    at ``p``. Real peaks sustain a run (even transient/operando ones); noise does not."""
    dx = (xg[-1] - xg[0]) / (len(xg) - 1)
    j = round((p - xg[0]) / dx)
    w = max(2, round(half_deg / dx))
    lo, hi = max(0, j - w), min(len(xg), j + w + 1)
    blo, bhi = max(0, j - 10 * w), min(len(xg), j + 10 * w)
    best = cur = 0
    for f in range(frames.shape[0]):
        seg = frames[f, lo:hi]
        if seg.size < 3:
            cur = 0
            continue
        nb = frames[f, blo:bhi]
        base = np.median(nb)
        noise = 1.4826 * np.median(np.abs(nb - base)) + 1e-9
        if seg.max() - base > sig * noise:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


# Calibration map: raw confidence -> P(peak is real), derived from 5130 reported peaks
# over 300 synthetic patterns with known ground truth (expected calibration error 0.06).
# Points are (raw, P_real), linearly interpolated and clamped.
_CONF_CAL_X = np.array([0.0, 0.40, 0.55, 0.65, 0.75, 0.85, 0.93, 0.98, 1.0])
_CONF_CAL_Y = np.array([0.50, 0.58, 0.58, 0.65, 0.74, 0.79, 0.79, 0.98, 0.99])


def _calibrate_confidence(raw):
    """Map a raw confidence score to a calibrated probability the peak is real
    (see _CONF_CAL_*). Monotonic, clamped to [0, 1]."""
    return float(np.clip(np.interp(raw, _CONF_CAL_X, _CONF_CAL_Y), 0.0, 1.0))


def detect_peaks_with_confidence(
    two_theta,
    intensity,
    frames=None,
    *,
    run_frac=0.05,
    snr_strong=15.0,
    snr_medium=5.0,
    persist_strong=0.5,
    snr=3.0,
    min_fwhm_deg=0.02,
    smooth_sigma_pts=0.8,
    shoulders=True,
    curv_snr=10.0,
    shoulder_floor=0.5,
):
    """Detect peaks with precision filtering and a per-peak confidence score.

    Additive and opt-in: ``detect_peaks`` is unchanged. Steps: detect -> merge split
    sub-peaks -> on background-subtracted patterns only, drop flat low-angle garbage ->
    if ``frames`` (n_frames, n_bins) is given, drop peaks that never sustain a
    consecutive-frame run (noise) and fold persistence into the confidence.

    Args:
        two_theta, intensity: 1D pattern (intensity is typically the frame-reduced
            pattern, e.g. mean or max over frames).
        frames: optional (n_frames, n_bins) stack; enables the persistence filter and
            the persistence term in confidence. Must share ``two_theta``'s grid.
        run_frac: a peak must appear in a consecutive run >= run_frac * n_frames.
        snr_strong/snr_medium: SNR cutoffs for the strong/medium/weak label.
        persist_strong: persistence (fraction of frames) counted as "strong".

    Returns:
        dict with ``peaks`` (list sorted by 2theta of
        ``{pos, snr, prominence, persistence, confidence, label}``; ``persistence`` is
        None without frames; ``confidence`` is a calibrated probability), plus
        ``n_raw`` and ``n_final``.
    """
    x = np.asarray(two_theta, dtype=float)
    y = np.asarray(intensity, dtype=float)
    if x.size < 2 or x.size != y.size:
        return {"peaks": [], "n_raw": 0, "n_final": 0}
    # Degenerate 2-theta axis (non-finite, or zero span) -> no peaks (see detect_peaks).
    if not np.all(np.isfinite(x)) or float(x.max() - x.min()) <= 0.0:
        return {"peaks": [], "n_raw": 0, "n_final": 0}

    # Re-derive the uniform grid + corrected signal (same internals as detect_peaks),
    # so prominence, the grid pattern and the noise scale are available for confidence.
    step = float(np.min(np.diff(np.sort(x))))
    n = round((x.max() - x.min()) / step) + 1 if step > 0 else x.size
    n = max(n, x.size)
    xg, yg = _resample_uniform(x, y, n)
    dx = (xg[-1] - xg[0]) / (n - 1) if n > 1 else 1.0
    y_corr = yg - _snip_background(yg)
    noise = _estimate_noise(y_corr) or 1.0
    y_smooth = gaussian_filter1d(y_corr, smooth_sigma_pts) if smooth_sigma_pts > 0 else y_corr
    threshold = snr * noise
    distance = max(1, round(min_fwhm_deg / dx))
    primary, _ = _scipy_find_peaks(
        y_smooth, height=threshold, prominence=threshold, distance=distance
    )
    idx_list = list(primary)
    if shoulders:
        nd2 = -gaussian_filter1d(y_corr, max(1.0, smooth_sigma_pts), order=2)
        noise_d2 = _estimate_noise(nd2) or 1.0
        s_idx, _ = _scipy_find_peaks(nd2, height=curv_snr * noise_d2, distance=distance)
        floor = shoulder_floor * threshold
        idx_list += [int(i) for i in s_idx if y_smooth[i] > floor]
    merged_idx = []
    for i in sorted(set(idx_list)):
        if merged_idx and (i - merged_idx[-1]) < distance:
            if y_smooth[i] > y_smooth[merged_idx[-1]]:
                merged_idx[-1] = i
        else:
            merged_idx.append(i)
    idx = np.asarray(merged_idx, dtype=int)
    if idx.size == 0:
        return {"peaks": [], "n_raw": 0, "n_final": 0}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prom = peak_prominences(y_smooth, idx)[0]
    pos = np.array([float(_refine_centroid(xg, y_corr, int(i))) for i in idx])
    height = np.array([float(yg[int(i)]) for i in idx])

    # Fix 1: merge split sub-peaks (keep strongest per cluster).
    keep = _merge_splits(pos, height)
    cand = [(float(pos[i]), float(height[i]), float(prom[i])) for i in keep]

    # Fix 2: garbage guard -- subtracted patterns only (RAW patterns left to merge).
    if _is_subtracted(y):
        cand = [(p, h, pr) for (p, h, pr) in cand if _garbage_ok(xg, yg, p)]

    # Noise reference for the per-peak SNR / label. The detection `noise` above can
    # collapse to floating-point dust (~1e-20) on already-background-subtracted input
    # (a second SNIP of a flat-zero baseline leaves ~no residual), which would blow
    # peak_snr = h/noise up to ~1e19 and make the snr field and strong/medium/weak
    # label meaningless (nothing is ever "weak"). Floor the SNR-reference noise at a
    # small fraction of the robust signal scale so SNR stays physically meaningful.
    # This does NOT change which peaks are detected (that still uses `noise`), only the
    # reported snr/confidence/label.
    sig_scale = float(np.percentile(np.abs(y_corr), 99))
    snr_noise = max(noise, 1e-3 * sig_scale) if sig_scale > 0 else (noise or 1.0)

    # Fix 3: persistence (only when frames provided) + confidence / label.
    F = None if frames is None else np.asarray(frames, float)
    peaks = []
    for p, h, pr in cand:
        persistence = None
        if F is not None:
            run = _consecutive_run(xg, F, p)
            persistence = run / F.shape[0]
            if run < run_frac * F.shape[0]:
                continue
        peak_snr = h / snr_noise if snr_noise else 0.0
        snr_score = min(1.0, peak_snr / snr_strong)
        if persistence is not None:
            raw_conf = 0.5 * snr_score + 0.5 * min(1.0, persistence / persist_strong)
        else:
            raw_conf = snr_score
        conf = _calibrate_confidence(raw_conf)
        if peak_snr >= snr_strong and (persistence is None or persistence >= persist_strong):
            label = "strong"
        elif peak_snr >= snr_medium:
            label = "medium"
        else:
            label = "weak"
        peaks.append(
            {
                "pos": round(p, 4),
                "snr": round(float(peak_snr), 1),
                "prominence": round(float(pr), 4),
                "persistence": None if persistence is None else round(float(persistence), 3),
                "confidence": round(float(conf), 3),
                "label": label,
            }
        )
    peaks.sort(key=lambda d: d["pos"])
    return {"peaks": peaks, "n_raw": int(pos.size), "n_final": len(peaks)}
