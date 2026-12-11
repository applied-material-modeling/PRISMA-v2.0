# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for Processing Utils
==========================
Unit tests for XRD.core.processing_utils
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from XRD.core import processing_utils


def test_calculate_d_spacing():
    """Test Bragg's law calculation."""
    # d = lambda / (2 * sin(theta))
    # Test case: lambda=1.54, theta=30 (2theta=60)
    # sin(30) = 0.5
    # d = 1.54 / (2 * 0.5) = 1.54

    wavelength = 1.54
    two_theta = 60.0
    d = processing_utils.calculate_d_spacing(two_theta, wavelength)
    assert np.isclose(d, 1.54)

    # Array input
    two_thetas = np.array([60.0, 180.0])  # 180 -> theta=90, sin=1.0, d=0.77
    ds = processing_utils.calculate_d_spacing(two_thetas, wavelength)
    assert np.isclose(ds[0], 1.54)
    assert np.isclose(ds[1], 0.77)


def test_calculate_strain():
    """Test strain calculation."""
    # strain = (d - d0) / d0
    d = 1.01
    d0 = 1.00
    strain = processing_utils.calculate_strain(d, d0)
    assert np.isclose(strain, 0.01)

    # Invalid ref
    assert np.isnan(processing_utils.calculate_strain(d, 0))
    assert np.isnan(processing_utils.calculate_strain(d, np.nan))


def test_extract_peak_results():
    """Test conversion of peak list to dataframes."""
    # Scriptable PeakList format: [pos, area, sigma, gamma]
    # Indices: pos=0, area=1, sigma=2, gamma=3
    peak_list = [[60.0, 1000.0, 0.1, 0.1], [90.0, 500.0, 0.2, 0.2]]
    frame_index = 5
    azimuth = 45.0
    wavelength = 1.54

    # Test without references
    results = processing_utils.extract_peak_results(peak_list, frame_index, azimuth, wavelength)

    assert len(results) == 2
    assert isinstance(results[0], pd.DataFrame)

    # Check first peak
    p1 = results[0].iloc[0]
    assert p1["pos"] == 60.0
    assert p1["area"] == 1000.0
    assert p1["frame"] == 5
    assert p1["azimuth"] == 45.0
    assert np.isclose(p1["d"], 1.54)
    assert np.isnan(p1["strain"])

    # Test with references
    # references shape: (n_peaks, n_azimuths)
    # Let's say we have 2 peaks and sufficient azimuths
    refs = np.array(
        [
            [1.54, 1.54],  # Peak 0 refs
            [1.0, 1.0],  # Peak 1 refs
        ]
    )

    results = processing_utils.extract_peak_results(
        peak_list, frame_index, azimuth, wavelength, references=refs, histo_index=0
    )

    # Peak 0: d=1.54, ref=1.54 -> strain=0
    assert "intensity" in results[0].columns
    assert np.isnan(results[0].iloc[0]["intensity"])  # No X/Yobs provided
    assert np.isclose(results[0].iloc[0]["strain"], 0.0)

    # Peak 1: pos=90 -> theta=45, sin=0.707
    # d = 1.54 / (2 * 0.707) = 1.089
    # ref = 1.0
    # strain = 0.089
    p2 = results[1].iloc[0]
    expected_d = 1.54 / (2 * np.sin(np.deg2rad(45)))
    expected_strain = (expected_d - 1.0) / 1.0
    assert np.isclose(p2["strain"], expected_strain)


def test_extract_peak_results_with_intensity():
    """Test that intensity is extracted from X/Yobs arrays via nearest-bin lookup."""
    peak_list = [[60.0, 1000.0, 0.1, 0.1], [90.0, 500.0, 0.2, 0.2]]

    # Create synthetic X and Yobs arrays (0.1 degree bins from 0 to 180)
    two_theta = np.linspace(0, 180, 1801)  # 0.1 degree spacing
    yobs = np.random.random(1801) * 100

    # Plant known intensity values at the exact bin positions
    idx_60 = 600  # index for 60.0 degrees
    idx_90 = 900  # index for 90.0 degrees
    yobs[idx_60] = 5000.0
    yobs[idx_90] = 3000.0

    results = processing_utils.extract_peak_results(
        peak_list, 0, 45.0, 1.54, two_theta_array=two_theta, yobs_array=yobs
    )

    assert len(results) == 2
    assert "intensity" in results[0].columns
    assert np.isclose(results[0].iloc[0]["intensity"], 5000.0)
    assert np.isclose(results[1].iloc[0]["intensity"], 3000.0)


def test_extract_peak_results_intensity_nearest_bin():
    """Test that intensity lookup finds the nearest bin when position falls between bins."""
    # 60.08 is closer to 60.1 (bin 601) than 60.0 (bin 600)
    peak_list = [[60.08, 1000.0, 0.1, 0.1]]

    two_theta = np.linspace(0, 180, 1801)  # bins at 60.0 and 60.1
    yobs = np.zeros(1801)
    yobs[600] = 5000.0  # 60.0 degrees
    yobs[601] = 9000.0  # 60.1 degrees

    results = processing_utils.extract_peak_results(
        peak_list, 0, 45.0, 1.54, two_theta_array=two_theta, yobs_array=yobs
    )

    # 60.08 is closer to 60.1 → should pick bin 601 with value 9000.0
    assert results[0].iloc[0]["intensity"] == 9000.0


def test_extract_peak_results_without_intensity():
    """Test backward compatibility: intensity is NaN when X/Yobs arrays not provided."""
    peak_list = [[60.0, 1000.0, 0.1, 0.1]]

    results = processing_utils.extract_peak_results(peak_list, 0, 45.0, 1.54)

    assert "intensity" in results[0].columns
    assert np.isnan(results[0].iloc[0]["intensity"])


@patch("XRD.core.image_loader.ImageLoader")
@patch("XRD.core.processing_utils.tempfile")
@patch("XRD.core.processing_utils.os")
def test_prepare_frame_file(mock_os, mock_tempfile, mock_image_loader):
    """Test frame preparation logic."""
    mock_frame_info = MagicMock()
    mock_frame_info.is_multiframe = True

    mock_tempfile.gettempdir.return_value = "c:/temp"
    mock_os.path.join.return_value = "c:/temp/frame_1.tif"
    mock_os.getpid.return_value = 1234

    # Success case
    mock_image_loader.extract_frame_to_tif.return_value = True

    actual, temp = processing_utils.prepare_frame_file(mock_frame_info, 1, "orig.h5")

    assert actual == "c:/temp/frame_1.tif"
    assert temp == "c:/temp/frame_1.tif"
    mock_image_loader.extract_frame_to_tif.assert_called_with(
        mock_frame_info, "c:/temp/frame_1.tif"
    )

    # Failure case
    mock_image_loader.extract_frame_to_tif.return_value = False

    actual, temp = processing_utils.prepare_frame_file(mock_frame_info, 1, "orig.h5")

    assert actual == "orig.h5"
    assert temp is None

    # Not multiframe
    mock_frame_info.is_multiframe = False
    actual, temp = processing_utils.prepare_frame_file(mock_frame_info, 1, "orig.h5")
    assert actual == "orig.h5"
    assert temp is None


# =============================================================================
# estimate_peak_fwhm — Thompson, Cox & Hastings (1987)
# =============================================================================


class TestEstimatePeakFwhm:
    """Test FWHM estimation from sigma (centideg²) and gamma (centideg)."""

    def test_pure_gaussian(self):
        """sigma > 0, gamma = 0 → FWHM from Gaussian component only."""
        from XRD.core.data_structures import estimate_peak_fwhm

        # sigma = 100 centideg² → FWHM_G = 2.355 * sqrt(100) / 100 = 0.2355 deg
        fwhm = estimate_peak_fwhm(sigma=100.0, gamma=0.0)
        expected_g = 2.355 * np.sqrt(100.0) / 100.0  # 0.2355
        assert np.isclose(fwhm, expected_g, atol=1e-4)

    def test_pure_lorentzian(self):
        """sigma = 0, gamma > 0 → FWHM from Lorentzian component only."""
        from XRD.core.data_structures import estimate_peak_fwhm

        # gamma = 50 centideg → FWHM_L = 50 / 100 = 0.5 deg
        fwhm = estimate_peak_fwhm(sigma=0.0, gamma=50.0)
        expected_l = 50.0 / 100.0  # 0.5
        assert np.isclose(fwhm, expected_l, atol=1e-4)

    def test_mixed_voigt(self):
        """Both sigma and gamma > 0 → FWHM > max(Gaussian, Lorentzian) component."""
        from XRD.core.data_structures import estimate_peak_fwhm

        fwhm = estimate_peak_fwhm(sigma=100.0, gamma=50.0)
        fwhm_g = 2.355 * np.sqrt(100.0) / 100.0  # ~0.2355
        fwhm_l = 50.0 / 100.0  # 0.5
        # Voigt FWHM should exceed both components
        assert fwhm > max(fwhm_g, fwhm_l)

    def test_negative_inputs_clamped(self):
        """Negative sigma/gamma treated as zero (no crash)."""
        from XRD.core.data_structures import estimate_peak_fwhm

        fwhm = estimate_peak_fwhm(sigma=-10.0, gamma=-5.0)
        assert fwhm >= 0.0001  # minimum clamp

    def test_zero_inputs_return_minimum(self):
        """Both zero → returns minimum value 0.0001."""
        from XRD.core.data_structures import estimate_peak_fwhm

        fwhm = estimate_peak_fwhm(sigma=0.0, gamma=0.0)
        assert fwhm == 0.0001

    def test_typical_xrd_values(self):
        """Typical XRD peak parameters produce reasonable FWHM."""
        from XRD.core.data_structures import estimate_peak_fwhm

        # Typical: sigma ~1-10 centideg², gamma ~1-5 centideg
        fwhm = estimate_peak_fwhm(sigma=5.0, gamma=3.0)
        # Should be a small angle, order of 0.01-0.1 degrees
        assert 0.01 < fwhm < 1.0


# =============================================================================
# group_peaks_by_overlap — peak grouping for independent fitting
# =============================================================================


class TestGroupPeaksByOverlap:
    """Test peak grouping using limits-based and FWHM-based overlap detection."""

    def _make_peak(self, position, limits):
        from XRD.core.data_structures import PeakParams

        return PeakParams(name="Test", miller_index="111", position=position, limits=limits)

    def test_empty_returns_empty(self):
        from XRD.core.data_structures import group_peaks_by_overlap

        assert group_peaks_by_overlap([]) == []

    def test_single_peak_returns_one_group(self):
        from XRD.core.data_structures import group_peaks_by_overlap

        peak = self._make_peak(10.0, (9.5, 10.5))
        assert group_peaks_by_overlap([peak]) == [[0]]

    def test_non_overlapping_peaks_separate_groups(self):
        """Peaks with non-overlapping limits → separate groups."""
        from XRD.core.data_structures import group_peaks_by_overlap

        peaks = [
            self._make_peak(6.0, (5.5, 6.5)),
            self._make_peak(10.0, (9.5, 10.5)),
        ]
        groups = group_peaks_by_overlap(peaks)
        assert len(groups) == 2
        assert [0] in groups
        assert [1] in groups

    def test_overlapping_peaks_same_group(self):
        """Peaks with overlapping limits → same group."""
        from XRD.core.data_structures import group_peaks_by_overlap

        peaks = [
            self._make_peak(6.0, (5.5, 6.8)),
            self._make_peak(6.5, (6.2, 7.0)),
        ]
        groups = group_peaks_by_overlap(peaks)
        assert len(groups) == 1
        assert set(groups[0]) == {0, 1}

    def test_three_peaks_partial_overlap(self):
        """A-B overlap, B-C don't → group [A,B] and [C]."""
        from XRD.core.data_structures import group_peaks_by_overlap

        peaks = [
            self._make_peak(6.0, (5.5, 6.8)),  # overlaps with B
            self._make_peak(6.5, (6.2, 7.0)),  # overlaps with A, not C
            self._make_peak(10.0, (9.5, 10.5)),  # isolated
        ]
        groups = group_peaks_by_overlap(peaks)
        assert len(groups) == 2

    def test_isolate_forces_individual_groups(self):
        """isolate=True → each peak in its own group regardless of overlap."""
        from XRD.core.data_structures import group_peaks_by_overlap

        peaks = [
            self._make_peak(6.0, (5.5, 6.8)),
            self._make_peak(6.5, (6.2, 7.0)),
            self._make_peak(6.7, (6.4, 7.2)),
        ]
        groups = group_peaks_by_overlap(peaks, isolate=True)
        assert groups == [[0], [1], [2]]

    def test_fwhm_based_grouping_with_reference_peaks(self):
        """When reference_peaks are provided, use FWHM-based extents."""
        from XRD.core.data_structures import group_peaks_by_overlap

        # Two peaks that are far apart by limits but could overlap by FWHM
        peaks = [
            self._make_peak(6.0, (5.0, 7.0)),
            self._make_peak(6.5, (5.5, 7.5)),
        ]

        # Reference data: very narrow peaks (small sigma/gamma → small FWHM)
        # With small FWHM * n_fwhm=5, extents won't overlap
        reference_peaks = {
            "sigma": np.array([[1.0, 1.0], [1.0, 1.0]]),  # 2 peaks × 2 azimuths
            "gamma": np.array([[1.0, 1.0], [1.0, 1.0]]),
        }

        groups = group_peaks_by_overlap(peaks, reference_peaks=reference_peaks, n_fwhm=1.0)
        # With very narrow FWHM and n_fwhm=1.0, peaks 0.5 deg apart should be separate
        assert len(groups) == 2

    def test_fwhm_grouping_wide_peaks_merge(self):
        """Wide peaks (large sigma/gamma) merge even if positions are far apart."""
        from XRD.core.data_structures import group_peaks_by_overlap

        peaks = [
            self._make_peak(6.0, (5.0, 7.0)),
            self._make_peak(6.5, (5.5, 7.5)),
        ]

        # Large sigma/gamma → wide FWHM → overlap
        reference_peaks = {
            "sigma": np.array([[500.0, 500.0], [500.0, 500.0]]),
            "gamma": np.array([[200.0, 200.0], [200.0, 200.0]]),
        }

        groups = group_peaks_by_overlap(peaks, reference_peaks=reference_peaks, n_fwhm=5.0)
        # Wide peaks should merge into one group
        assert len(groups) == 1


# =============================================================================
# estimate_baseline_noise — reusable detection kernel (median + MAD)
# =============================================================================


class TestEstimateBaselineNoise:
    def test_flat_window_baseline_and_noise(self):
        rng = np.random.default_rng(0)
        y = 10.0 + rng.normal(0.0, 1.0, 101)
        baseline, noise = processing_utils.estimate_baseline_noise(y)
        assert 8.0 < baseline < 12.0
        assert 0.5 < noise < 2.0  # 1.4826*MAD ≈ σ for normal noise

    def test_short_window_returns_nan(self):
        baseline, noise = processing_utils.estimate_baseline_noise(np.array([1.0, 2.0, 3.0, 4.0]))
        assert np.isnan(baseline) and np.isnan(noise)

    def test_perfectly_flat_zero_noise_is_nan(self):
        # MAD == 0 → noise NaN (so callers skip rather than divide by zero),
        # but the baseline is still recoverable.
        baseline, noise = processing_utils.estimate_baseline_noise(np.full(20, 5.0))
        assert baseline == 5.0
        assert np.isnan(noise)


# =============================================================================
# estimate_raw_snr — model-free peak-height SNR (presence fallback)
# =============================================================================


class TestEstimateRawSnr:
    def _peak_pattern(self, amp=500.0, noise=1.0, seed=0):
        tt = np.linspace(8.0, 9.0, 201)
        rng = np.random.default_rng(seed)
        base = 10.0 + rng.normal(0.0, noise, tt.size)
        peak = amp * np.exp(-0.5 * ((tt - 8.5) / 0.03) ** 2)
        return tt, base, peak

    def test_strong_peak_high_snr(self):
        tt, base, peak = self._peak_pattern()
        snr = processing_utils.estimate_raw_snr(tt, base + peak, (8.2, 8.8))
        assert snr > 10.0

    def test_absent_peak_low_snr(self):
        tt, base, _ = self._peak_pattern()
        snr = processing_utils.estimate_raw_snr(tt, base, (8.2, 8.8))
        assert snr < 5.0

    def test_empty_window_is_nan(self):
        tt, base, peak = self._peak_pattern()
        assert np.isnan(processing_utils.estimate_raw_snr(tt, base + peak, (20.0, 21.0)))

    def test_tiny_window_is_nan(self):
        tt, base, peak = self._peak_pattern()  # 0.005 deg spacing
        # A 0.006-deg window captures < 5 bins → NaN.
        assert np.isnan(processing_utils.estimate_raw_snr(tt, base + peak, (8.500, 8.506)))

    def test_zero_noise_is_nan(self):
        tt = np.linspace(8.0, 9.0, 201)
        yobs = np.full(tt.size, 10.0)  # perfectly flat → MAD 0 → NaN
        assert np.isnan(processing_utils.estimate_raw_snr(tt, yobs, (8.2, 8.8)))

    def test_keys_off_limits_not_position(self):
        # A peak inside the window is detected regardless of any (absent) position
        # argument — the helper only takes limits.
        tt, base, peak = self._peak_pattern()
        assert processing_utils.estimate_raw_snr(tt, base + peak, (8.0, 9.0)) > 10.0


# =============================================================================
# compute_local_rwp — per-peak weighted R-factor over a window
# =============================================================================


class TestComputeLocalRwp:
    def _pattern(self):
        tt = np.linspace(8.0, 9.0, 201)
        yobs = 10.0 + 500.0 * np.exp(-0.5 * ((tt - 8.5) / 0.03) ** 2)
        return tt, yobs

    def test_perfect_fit_is_zero(self):
        tt, yobs = self._pattern()
        assert processing_utils.compute_local_rwp(tt, yobs, yobs.copy(), (8.2, 8.8)) == 0.0

    def test_bad_fit_is_larger(self):
        tt, yobs = self._pattern()
        good = processing_utils.compute_local_rwp(tt, yobs, yobs.copy(), (8.2, 8.8))
        bad = processing_utils.compute_local_rwp(tt, yobs, np.full_like(yobs, 10.0), (8.2, 8.8))
        assert bad > good
        assert bad > 0.0

    def test_empty_window_is_nan(self):
        tt, yobs = self._pattern()
        assert np.isnan(processing_utils.compute_local_rwp(tt, yobs, yobs.copy(), (20.0, 21.0)))

    def test_shape_mismatch_is_nan(self):
        tt, yobs = self._pattern()
        assert np.isnan(processing_utils.compute_local_rwp(tt, yobs, yobs[:-1], (8.2, 8.8)))

    def test_custom_weights_accepted(self):
        tt, yobs = self._pattern()
        w = np.ones_like(yobs)
        # Perfect fit is 0 regardless of weighting.
        assert (
            processing_utils.compute_local_rwp(tt, yobs, yobs.copy(), (8.2, 8.8), weights=w) == 0.0
        )


# =============================================================================
# null_rejected_rows — suppress junk for peaks that failed presence validation
# =============================================================================


class TestNullRejectedRows:
    def _df(self):
        return pd.DataFrame(
            {
                "pos": [8.5, 8.5, 8.5],
                "area": [100.0, 0.1, 50.0],
                "sigma": [5.0, 5.0, 5.0],
                "gamma": [5.0, 5.0, 5.0],
                "d": [1.0, 1.0, 1.0],
                "fwhm": [0.1, 0.1, 0.1],
                "intensity": [9.0, 9.0, 9.0],
                "strain": [0.01, 0.01, 0.01],
                "fit_ok": [1.0, 0.0, float("nan")],
                "wR": [3.0, 3.0, 3.0],
                "chi2": [1.0, 1.0, 1.0],
                "area_esd": [1.0, 1.0, 1.0],
                "raw_snr": [50.0, 1.0, float("nan")],
                "local_rwp": [0.1, 0.9, float("nan")],
                "azimuth": [0.0, 10.0, 20.0],
                "frame": [0, 0, 0],
            }
        )

    def test_nulls_physical_keeps_diagnostics(self):
        out = processing_utils.null_rejected_rows(self._df())
        # Row 0 (fit_ok==1): untouched
        assert out.loc[0, "area"] == 100.0
        assert out.loc[0, "strain"] == 0.01
        # Row 1 (fit_ok==0) and row 2 (fit_ok==NaN): physical cols nulled
        for r in (1, 2):
            for col in ("pos", "area", "sigma", "gamma", "d", "fwhm", "intensity", "strain"):
                assert np.isnan(out.loc[r, col]), (r, col)
        # Diagnostics + coordinates kept on the rejected rows
        assert out.loc[1, "fit_ok"] == 0.0
        assert np.isnan(out.loc[2, "fit_ok"])
        assert out.loc[1, "wR"] == 3.0 and out.loc[1, "chi2"] == 1.0
        assert out.loc[1, "area_esd"] == 1.0 and out.loc[1, "local_rwp"] == 0.9
        assert out.loc[1, "azimuth"] == 10.0 and out.loc[1, "frame"] == 0

    def test_suppresses_both_zero_and_nan(self):
        out = processing_utils.null_rejected_rows(self._df())
        assert not np.isnan(out.loc[0, "area"])  # kept (1.0)
        assert np.isnan(out.loc[1, "area"])  # 0.0 suppressed
        assert np.isnan(out.loc[2, "area"])  # NaN suppressed (drop-when-unsure)

    def test_no_fit_ok_column_is_noop(self):
        df = pd.DataFrame({"pos": [8.5], "area": [100.0]})
        out = processing_utils.null_rejected_rows(df)
        assert out.loc[0, "area"] == 100.0

    def test_all_ok_is_noop_and_returns_same_object(self):
        df = self._df()
        df["fit_ok"] = 1.0
        out = processing_utils.null_rejected_rows(df)
        assert out is df  # short-circuit: nothing to suppress

    def test_does_not_mutate_input(self):
        df = self._df()
        _ = processing_utils.null_rejected_rows(df)
        # Original row 1 still holds its junk area.
        assert df.loc[1, "area"] == 0.1
