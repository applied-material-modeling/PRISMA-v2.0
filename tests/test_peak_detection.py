# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for automatic peak detection (XRD.core.peak_detection).

Pure logic, no GSAS-II required: synthetic Gaussian-on-background patterns with
known peak positions; asserts the detector recovers them and returns valid
PeakParams ready for GSASParams.active_peaks.
"""

import types

import numpy as np
import pytest

from XRD.core.data_structures import PeakParams
from XRD.core.peak_detection import (
    detect_peak_params,
    detect_peaks,
    detect_peaks_in_dataset,
)


def _synthetic_pattern(positions, amps, noise=1.0, seed=0):
    """Gaussian peaks on a decaying background plus noise, over 2-12 deg."""
    rng = np.random.default_rng(seed)
    x = np.linspace(2.0, 12.0, 2500)
    y = 80.0 * np.exp(-(x - 2.0) / 6.0) + 40.0 + rng.normal(0.0, noise, x.size)
    for c, a in zip(positions, amps, strict=False):
        y += a * np.exp(-0.5 * ((x - c) / 0.03) ** 2)
    return x, y


def _recovered(detected, planted, tol=0.05):
    det = np.asarray(detected)
    return sum(bool(np.any(np.abs(det - p) <= tol)) for p in planted)


def test_detects_planted_peaks():
    planted = [4.16, 4.88, 5.36, 6.26, 6.92, 7.79, 8.46, 9.13]
    amps = [120, 900, 60, 150, 380, 90, 220, 70]
    x, y = _synthetic_pattern(planted, amps)
    res = detect_peaks(x, y)
    assert _recovered(res["positions"], planted) == len(planted)
    # positions accurate to a few hundredths of a degree
    for p in planted:
        nearest = min(res["positions"], key=lambda q: abs(q - p))
        assert abs(nearest - p) <= 0.05


def test_returns_valid_peakparams():
    planted = [4.88, 6.92, 8.46]
    amps = [900, 400, 200]
    x, y = _synthetic_pattern(planted, amps)
    peaks = detect_peak_params(x, y, half_window=0.2)
    assert len(peaks) >= len(planted)
    for pk in peaks:
        assert isinstance(pk, PeakParams)
        assert isinstance(pk.position, float)
        lo, hi = pk.limits
        assert lo < pk.position < hi          # position inside its window
        assert pk.miller_index == "000"


def test_empty_on_degenerate_input():
    res = detect_peaks(np.array([1.0]), np.array([1.0]))
    assert res["positions"] == []
    assert detect_peak_params(np.array([]), np.array([])) == []


def test_degenerate_two_theta_axis_returns_empty():
    """A degenerate 2-theta axis (all-identical values -> zero span, or NaN) must
    return empty rather than crashing (dx would be 0/NaN). Real synchrotron axes are
    always monotonic and finite, but defend against malformed input."""
    flat = np.full(100, 10.0)
    nan_axis = np.full(100, np.nan)
    y = np.ones(100)
    assert detect_peaks(flat, y)["positions"] == []
    assert detect_peaks(nan_axis, y)["positions"] == []
    from XRD.core.peak_detection import detect_peaks_with_confidence
    assert detect_peaks_with_confidence(flat, y)["n_final"] == 0
    assert detect_peaks_with_confidence(nan_axis, y)["n_final"] == 0


def _subtracted_pattern(positions, amps, seed=0):
    """Already-background-subtracted pattern: flat ZERO baseline + sparse peaks + a
    little positive noise on the peaks only (mimics PRISMA's subtracted export, where
    ~80% of bins are exact zero)."""
    rng = np.random.default_rng(seed)
    x = np.linspace(2.0, 12.0, 2500)
    y = np.zeros_like(x)
    for c, a in zip(positions, amps, strict=False):
        y += a * np.exp(-0.5 * ((x - c) / 0.03) ** 2)
    # tiny noise only where there is signal, so the baseline stays mostly exact zero
    y[y > 0.01] += rng.normal(0.0, 0.02, int(np.sum(y > 0.01)))
    return x, np.clip(y, 0.0, None)


def test_handles_background_subtracted_input():
    """Regression: a mostly-zero (already-subtracted) pattern must still yield the
    peaks. Before the _estimate_noise fix this returned ~1 peak because MAD of the
    zero-sea was 0 and the noise floor collapsed."""
    planted = [4.88, 6.92, 8.46, 9.77, 10.94]
    amps = [5.0, 3.0, 2.0, 1.5, 1.0]
    x, y = _subtracted_pattern(planted, amps)
    assert np.mean(np.abs(y) < 1e-9) > 0.5          # confirm it's a zero-sea
    res = detect_peaks(x, y)
    assert _recovered(res["positions"], planted) >= len(planted) - 1  # find ~all


def test_raw_detection_unchanged_by_fix():
    """The fix must not alter detection on normal (non-zero-sea) patterns."""
    planted = [4.88, 6.92, 8.46]
    amps = [900, 400, 200]
    x, y = _synthetic_pattern(planted, amps)
    res = detect_peaks(x, y)
    assert _recovered(res["positions"], planted) == len(planted)


def test_shoulders_flag_changes_sensitivity():
    # a weak peak sitting on the flank of a strong one -> shoulder case
    x, y = _synthetic_pattern([5.00, 5.12], [1000, 60])
    with_shoulders = detect_peaks(x, y, shoulders=True)
    without = detect_peaks(x, y, shoulders=False)
    # shoulder mode should never find fewer peaks than the conservative mode
    assert len(with_shoulders["positions"]) >= len(without["positions"])


def test_detect_peaks_in_dataset():
    # duck-typed stand-in for XRDDataset (helper only reads these two attributes)
    planted = [4.88, 6.92, 8.46]
    amps = [900, 400, 200]
    x, y = _synthetic_pattern(planted, amps)
    inten_avg = np.vstack([y, y * 0.9, y * 1.1])   # (n_frames, n_bins)
    ds = types.SimpleNamespace(two_theta=x, intensity_avg=inten_avg)
    peaks = detect_peaks_in_dataset(ds, frame_reduction="max")
    assert all(isinstance(p, PeakParams) for p in peaks)
    assert _recovered([p.position for p in peaks], planted) == len(planted)
    # 1D intensity_avg should also work
    ds1d = types.SimpleNamespace(two_theta=x, intensity_avg=y)
    assert len(detect_peaks_in_dataset(ds1d)) >= len(planted)


def test_detect_peaks_in_dataset_requires_populated_arrays():
    ds = types.SimpleNamespace(two_theta=None, intensity_avg=None)
    with pytest.raises(ValueError):
        detect_peaks_in_dataset(ds)
