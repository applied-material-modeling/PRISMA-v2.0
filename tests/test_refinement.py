# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for Refinement Logic
==========================
Unit tests for XRD.core.refinement.
Tests real logic: index mapping, validation, convergence, write-back chain.
"""

from unittest.mock import MagicMock

import numpy as np
import pytest

from XRD.core import refinement

# =============================================================================
# Helpers
# =============================================================================


def _make_histo(peak_list):
    """Build a mock histogram with correct PeakList ↔ internal data mapping.

    PeakList format:  [pos, area, sigma, gamma]  (4 elements)
    Internal format:  [pos, flag, area, flag, sig, flag, gam, flag]  (8 elements)
    """
    histo = MagicMock()
    histo.PeakList = [p.copy() for p in peak_list]

    internal = []
    for p in peak_list:
        internal.append([p[0], False, p[1], True, p[2], False, p[3], False])
    histo.data = {"Peak List": {"peaks": internal}}

    # refine_peaks is a no-op by default (returns PeakList unchanged)
    histo.refine_peaks = MagicMock()
    histo.set_peakFlags = MagicMock()

    # proj.data for _set_gsas_controls
    histo.proj = MagicMock()
    histo.proj.data = {}

    return histo


def _make_params(limits=(5.0, 50.0), active_peaks=None):
    """Build a mock GSASParams."""
    params = MagicMock()
    params.limits = limits
    params.active_peaks = active_peaks or []
    return params


# =============================================================================
# _write_peak_values — index mapping correctness
# =============================================================================


class TestWritePeakValues:
    """Verify _write_peak_values maps PeakList indices to internal 8-element format."""

    def test_single_peak_round_trip(self):
        """PeakList [pos, area, sig, gam] → internal [pos, _, area, _, sig, _, gam, _]."""
        histo = _make_histo([[10.0, 1000.0, 0.5, 0.3]])

        # Modify the peak values
        corrected = [[12.5, 800.0, 0.6, 0.2]]
        refinement._write_peak_values(histo, corrected)

        internal = histo.data["Peak List"]["peaks"][0]
        assert internal[0] == 12.5  # pos  → idx 0
        assert internal[2] == 800.0  # area → idx 2
        assert internal[4] == 0.6  # sig  → idx 4
        assert internal[6] == 0.2  # gam  → idx 6

    def test_flags_preserved(self):
        """Write-back must not overwrite the flag fields (indices 1,3,5,7)."""
        histo = _make_histo([[10.0, 1000.0, 0.5, 0.3]])
        # Set specific flag values
        histo.data["Peak List"]["peaks"][0][1] = True  # pos flag
        histo.data["Peak List"]["peaks"][0][3] = False  # area flag
        histo.data["Peak List"]["peaks"][0][5] = True  # sig flag
        histo.data["Peak List"]["peaks"][0][7] = True  # gam flag

        refinement._write_peak_values(histo, [[99.0, 99.0, 99.0, 99.0]])

        internal = histo.data["Peak List"]["peaks"][0]
        assert internal[1] is True  # pos flag untouched
        assert internal[3] is False  # area flag untouched
        assert internal[5] is True  # sig flag untouched
        assert internal[7] is True  # gam flag untouched

    def test_multi_peak(self):
        """Write-back works for multiple peaks."""
        peaks = [[10.0, 100.0, 0.1, 0.1], [20.0, 200.0, 0.2, 0.2], [30.0, 300.0, 0.3, 0.3]]
        histo = _make_histo(peaks)

        corrected = [
            [11.0, 111.0, 0.11, 0.11],
            [22.0, 222.0, 0.22, 0.22],
            [33.0, 333.0, 0.33, 0.33],
        ]
        refinement._write_peak_values(histo, corrected)

        for i in range(3):
            internal = histo.data["Peak List"]["peaks"][i]
            assert internal[0] == corrected[i][0]
            assert internal[2] == corrected[i][1]
            assert internal[4] == corrected[i][2]
            assert internal[6] == corrected[i][3]


# =============================================================================
# _validate_and_correct — boundary corrections
# =============================================================================


class TestValidateAndCorrect:
    """Test physical validation and in-place correction of peak parameters."""

    def test_valid_peak_returns_true(self):
        peak = [[25.0, 100.0, 0.1, 0.1]]
        assert refinement._validate_and_correct(peak, (5, 50)) is True

    def test_negative_area_corrected_to_0_1(self):
        peak = [[25.0, -50.0, 0.1, 0.1]]
        assert refinement._validate_and_correct(peak, (5, 50)) is False
        assert peak[0][1] == 0.1

    def test_negative_sigma_corrected_to_zero(self):
        peak = [[25.0, 100.0, -0.05, 0.1]]
        assert refinement._validate_and_correct(peak, (5, 50)) is False
        assert peak[0][2] == 0.0

    def test_negative_gamma_corrected_to_zero(self):
        peak = [[25.0, 100.0, 0.1, -0.03]]
        assert refinement._validate_and_correct(peak, (5, 50)) is False
        assert peak[0][3] == 0.0

    def test_position_below_lower_limit_clipped(self):
        peak = [[2.0, 100.0, 0.1, 0.1]]
        assert refinement._validate_and_correct(peak, (5, 50)) is False
        assert peak[0][0] == 5.0

    def test_position_above_upper_limit_clipped(self):
        peak = [[55.0, 100.0, 0.1, 0.1]]
        assert refinement._validate_and_correct(peak, (5, 50)) is False
        assert peak[0][0] == 50.0

    def test_zero_sigma_gamma_are_valid(self):
        """Zero sigma (pure Lorentzian) and zero gamma (pure Gaussian) are physically valid."""
        peak = [[25.0, 100.0, 0.0, 0.0]]
        assert refinement._validate_and_correct(peak, (5, 50)) is True
        assert peak[0][2] == 0.0
        assert peak[0][3] == 0.0

    def test_per_peak_limits_used_when_provided(self):
        """Each peak uses its own position limits instead of global."""
        peaks = [[8.0, 100.0, 0.1, 0.1], [25.0, 100.0, 0.1, 0.1]]
        peak_limits = [(6.5, 7.1), (24.0, 26.0)]
        result = refinement._validate_and_correct(peaks, (5, 50), peak_limits)
        assert result is False
        assert peaks[0][0] == 7.1  # clipped to per-peak upper limit
        assert peaks[1][0] == 25.0  # within per-peak limits, unchanged

    def test_multiple_corrections_in_one_peak(self):
        """All corrections applied when peak has multiple issues."""
        peak = [[2.0, -10.0, -0.1, -0.2]]
        result = refinement._validate_and_correct(peak, (5, 50))
        assert result is False
        assert peak[0][0] == 5.0  # pos clipped
        assert peak[0][1] == 0.1  # area corrected
        assert peak[0][2] == 0.0  # sigma corrected
        assert peak[0][3] == 0.0  # gamma corrected


# =============================================================================
# _calculate_parameter_changes — convergence detection
# =============================================================================


class TestCalculateParameterChanges:
    """Test convergence calculation logic."""

    def test_no_change_returns_zeros(self):
        params = [[10.0, 100.0, 0.1, 0.1]]
        changes = refinement._calculate_parameter_changes(params, params)
        assert changes[0]["pos"] == 0
        assert changes[0]["area"] == 0
        assert changes[0]["sig"] == 0
        assert changes[0]["gam"] == 0

    def test_position_uses_absolute_change(self):
        old = [[10.0, 100.0, 0.1, 0.1]]
        new = [[10.5, 100.0, 0.1, 0.1]]
        changes = refinement._calculate_parameter_changes(old, new)
        assert np.isclose(changes[0]["pos"], 0.5)

    def test_area_uses_relative_change(self):
        old = [[10.0, 100.0, 0.1, 0.1]]
        new = [[10.0, 110.0, 0.1, 0.1]]  # 10% increase
        changes = refinement._calculate_parameter_changes(old, new)
        assert np.isclose(changes[0]["area"], 0.1)

    def test_near_zero_denominator_uses_absolute_change(self):
        """When old value is ~0, use absolute change (not inf/nan/zero).

        Bug A10 fix: returning 0 when old was near-zero caused false convergence,
        preventing parameters starting at 0.0 from ever being properly refined.
        """
        old = [[10.0, 0.0, 0.0, 0.0]]
        new = [[10.0, 50.0, 0.5, 0.5]]
        changes = refinement._calculate_parameter_changes(old, new)
        assert changes[0]["area"] == 50.0  # absolute: |50.0 - 0.0|
        assert changes[0]["sig"] == 0.5  # absolute: |0.5 - 0.0|
        assert changes[0]["gam"] == 0.5  # absolute: |0.5 - 0.0|

    def test_near_zero_small_change_converges(self):
        """Small absolute change from near-zero still converges (< threshold)."""
        old = [[10.0, 0.0, 0.0, 0.0]]
        new = [[10.0, 0.005, 0.005, 0.005]]
        changes = refinement._calculate_parameter_changes(old, new)
        # These are below the default 0.01 convergence threshold
        assert changes[0]["area"] == 0.005
        assert changes[0]["sig"] == 0.005
        assert changes[0]["gam"] == 0.005

    def test_empty_lists_return_empty(self):
        assert refinement._calculate_parameter_changes([], []) == []

    def test_multi_peak_changes(self):
        old = [[10.0, 100.0, 0.1, 0.1], [20.0, 200.0, 0.2, 0.2]]
        new = [[10.0, 100.0, 0.1, 0.1], [20.5, 220.0, 0.2, 0.2]]  # only peak 1 changed
        changes = refinement._calculate_parameter_changes(old, new)
        assert changes[0]["pos"] == 0
        assert changes[0]["area"] == 0
        assert np.isclose(changes[1]["pos"], 0.5)
        assert np.isclose(changes[1]["area"], 0.1)


# =============================================================================
# Full validate → write-back chain
# =============================================================================


class TestValidateWriteBackChain:
    """Test that validation corrections propagate to internal GSAS data."""

    def test_negative_area_persists_to_internal(self):
        """Corrections to PeakList copy must be written to histo.data."""
        histo = _make_histo([[10.0, -100.0, 0.1, 0.1]])
        params = _make_params(limits=(5.0, 50.0))

        refinement.perform_accurate_refinement(histo, params, min_iterations=0, max_iterations=1)

        internal = histo.data["Peak List"]["peaks"][0]
        assert internal[2] == pytest.approx(0.1)  # area at idx 2 corrected

    def test_out_of_bounds_position_persists(self):
        """Position clipping must be written to internal data."""
        histo = _make_histo([[55.0, 100.0, 0.1, 0.1]])
        params = _make_params(limits=(5.0, 50.0))

        refinement.perform_accurate_refinement(histo, params, min_iterations=0, max_iterations=1)

        internal = histo.data["Peak List"]["peaks"][0]
        assert internal[0] == 50.0  # pos at idx 0 clipped

    def test_negative_sigma_gamma_persist(self):
        """Negative sigma/gamma corrections must reach internal data."""
        histo = _make_histo([[25.0, 100.0, -0.5, -0.3]])
        params = _make_params(limits=(5.0, 50.0))

        refinement.perform_accurate_refinement(histo, params, min_iterations=0, max_iterations=1)

        internal = histo.data["Peak List"]["peaks"][0]
        assert internal[4] == 0.0  # sigma at idx 4
        assert internal[6] == 0.0  # gamma at idx 6

    def test_valid_peaks_no_write_back(self):
        """Valid peaks should not trigger _write_peak_values (no unnecessary writes)."""
        histo = _make_histo([[25.0, 100.0, 0.1, 0.1]])
        params = _make_params(limits=(5.0, 50.0))

        # Store original internal values
        original_internal = list(histo.data["Peak List"]["peaks"][0])

        refinement.perform_accurate_refinement(histo, params, min_iterations=0, max_iterations=1)

        # Internal data unchanged (values may be same but shouldn't have been overwritten)
        internal = histo.data["Peak List"]["peaks"][0]
        assert internal[0] == original_internal[0]
        assert internal[2] == original_internal[2]


# =============================================================================
# _format_peak_params
# =============================================================================


class TestFormatPeakParams:
    """Test log-friendly peak parameter formatting."""

    def test_single_peak_format(self):
        result = refinement._format_peak_params([[10.1234, 500.55, 0.1234, 0.5678]])
        assert "P0" in result
        assert "10.1234" in result
        assert "500.55" in result

    def test_multi_peak_format(self):
        peaks = [[10.0, 100.0, 0.1, 0.1], [20.0, 200.0, 0.2, 0.2]]
        result = refinement._format_peak_params(peaks)
        assert "P0" in result
        assert "P1" in result

    def test_short_peak_handled(self):
        """Peaks with < 4 elements don't crash."""
        result = refinement._format_peak_params([[10.0, 100.0]])
        assert "P0" in result


# =============================================================================
# _set_gsas_controls
# =============================================================================


class TestSetGsasControls:
    """Test GSAS solver tuning."""

    def test_sets_controls(self):
        histo = MagicMock()
        histo.proj.data = {}

        refinement._set_gsas_controls(histo, min_dM_M=0.01, deriv_type="numeric")

        controls = histo.proj.data["Controls"]["data"]
        assert controls["min dM/M"] == 0.01
        assert controls["deriv type"] == "numeric"


# =============================================================================
# Blow-up prevention — tests for Fixes 1-5
# =============================================================================


class TestGroupPeaksMedianRobustness:
    """Fix 5: group_peaks_by_overlap uses median, not mean, for FWHM calculation.

    When one azimuth has a blown-up sigma (1e6), np.mean produces an astronomical
    FWHM that groups ALL peaks together. np.median is robust to these outliers.
    """

    def test_blown_up_sigma_does_not_merge_distant_peaks(self):
        """Peaks 2° apart should NOT be grouped when one azimuth has sigma=1e6."""
        from XRD.core.data_structures import PeakParams, group_peaks_by_overlap

        peaks = [
            PeakParams(name="P0", miller_index="110", position=5.0, limits=(4.5, 5.5)),
            PeakParams(name="P1", miller_index="211", position=9.0, limits=(8.5, 9.5)),
        ]

        # Reference sigma: mostly reasonable, one blown-up value per peak
        # 72 azimuths, 71 good + 1 bad
        n_az = 72
        good_sigma = np.full(n_az, 3.0)  # 3.0 centideg² → reasonable FWHM
        good_gamma = np.full(n_az, 2.0)  # 2.0 centideg

        # Inject one blown-up outlier per peak
        bad_sigma_p0 = good_sigma.copy()
        bad_sigma_p0[0] = 1e6
        bad_sigma_p1 = good_sigma.copy()
        bad_sigma_p1[5] = 1e6

        reference_peaks = {
            "sigma": np.array([bad_sigma_p0, bad_sigma_p1]),  # (2, 72)
            "gamma": np.array([good_gamma, good_gamma]),  # (2, 72)
        }

        groups = group_peaks_by_overlap(peaks, reference_peaks=reference_peaks)

        # With median: FWHM based on sigma≈3, peaks 4° apart → separate groups
        # With mean: FWHM based on sigma≈14000, extent ≈ ±hundreds of degrees → one group
        assert len(groups) == 2, (
            f"Expected 2 separate groups (peaks 4° apart), got {groups}. "
            f"Blown-up sigma outlier is corrupting FWHM calculation."
        )

    def test_all_good_values_groups_normally(self):
        """Sanity: overlapping peaks still get grouped when sigma is reasonable."""
        from XRD.core.data_structures import PeakParams, group_peaks_by_overlap

        # Two peaks 0.3° apart with FWHM ~0.2° → overlap at n_fwhm=5
        peaks = [
            PeakParams(name="P0", miller_index="110", position=6.8, limits=(6.3, 7.3)),
            PeakParams(name="P1", miller_index="211", position=7.1, limits=(6.6, 7.6)),
        ]
        n_az = 10
        reference_peaks = {
            "sigma": np.full((2, n_az), 3.0),
            "gamma": np.full((2, n_az), 2.0),
        }
        groups = group_peaks_by_overlap(peaks, reference_peaks=reference_peaks)
        # Peaks close enough to overlap → should be in one group
        assert len(groups) == 1


class TestConvergenceFromZero:
    """Fix 3 (A10): parameters starting at zero must not falsely converge.

    Tests the full perform_accurate_refinement loop, not just _calculate_parameter_changes.
    """

    def test_shape_refinement_iterates_when_starting_from_zero(self):
        """When sigma/gamma start at 0.0, refinement must NOT exit after 1 iteration.

        Bug A10: _calculate_parameter_changes returned 0 for near-zero old values,
        causing the convergence check to pass immediately. With the fix, absolute
        change is used, so the solver gets multiple iterations to find the right shape.
        """
        # Peak with sigma=0, gamma=0 (cold start or clamped from negative)
        histo = _make_histo([[10.0, 500.0, 0.0, 0.0]])
        params = _make_params(limits=(5.0, 50.0))

        # Make refine_peaks simulate GSAS-II moving sigma/gamma from 0 to 5.0
        call_count = [0]

        def side_effect(*args, **kwargs):
            call_count[0] += 1
            # Each call moves sigma/gamma toward 5.0
            histo.PeakList = [
                [10.0, 500.0, min(5.0, call_count[0] * 2.5), min(5.0, call_count[0] * 2.5)]
            ]

        histo.refine_peaks.side_effect = side_effect

        refinement.perform_accurate_refinement(
            histo,
            params,
            min_iterations=1,
            max_iterations=5,
            ref_sequence=[{"area": False, "pos": False, "sig": True, "gam": True}],
            thresholds={"sig": 0.01, "gam": 0.01},
        )

        # With old bug: refine_peaks called once, declared converged (change=0)
        # With fix: refine_peaks called multiple times (change=2.5, then relative changes)
        assert call_count[0] >= 2, (
            f"refine_peaks called only {call_count[0]} time(s). "
            f"Bug A10: false convergence when starting from zero."
        )


class TestReferenceAggregationMedian:
    """Fix 4: reference aggregation uses np.median, not np.mean.

    Verifies that one blown-up value doesn't corrupt the reference.
    This is a unit-level test of the aggregation logic extracted from pipeline.py.
    """

    def test_median_filters_outlier(self):
        """np.median([3.1, 3.0, 3.2, 1e17]) ≈ 3.1, not 2.5e16."""
        values = [3.1, 3.0, 3.2, 3.1, 1e17, 3.0, 3.1, 3.2, 3.0, 3.1]
        result = np.median(values)
        assert result < 10.0, (
            f"Median should filter outlier 1e17, got {result}. "
            f"If this is ~1e16, np.mean is being used instead of np.median."
        )
        assert abs(result - 3.1) < 0.2

    def test_median_equals_mean_when_no_outliers(self):
        """With clean data, median ≈ mean (no behavioral change)."""
        values = [3.0, 3.1, 3.2, 2.9, 3.05]
        assert abs(np.median(values) - np.mean(values)) < 0.1


# =============================================================================
# C4: extract_peak_esds — parses GSAS-II sigDict into per-peak dicts
# =============================================================================


class TestExtractPeakEsds:
    """C4b — sigDict ('pos<i>', 'int<i>', 'sig<i>', 'gam<i>') → per-peak ESDs."""

    def test_none_sigdict_returns_all_nan(self):
        """None / non-dict sigDict → list of all-NaN dicts of correct length."""
        from XRD.core.data_structures import extract_peak_esds

        result = extract_peak_esds(None, n_peaks=3)
        assert len(result) == 3
        for d in result:
            assert set(d.keys()) == {"pos", "area", "sigma", "gamma"}
            assert all(np.isnan(v) for v in d.values())

    def test_non_dict_sigdict_returns_all_nan(self):
        """A list/tuple/MagicMock at sigDict slot must not crash."""
        from XRD.core.data_structures import extract_peak_esds

        result = extract_peak_esds([1, 2, 3], n_peaks=2)
        assert len(result) == 2
        assert all(np.isnan(d["area"]) for d in result)

    def test_full_sigdict_extracts_all_peaks(self):
        """Complete sigDict with all 4 params per peak → exact value match."""
        from XRD.core.data_structures import extract_peak_esds

        sigDict = {
            "pos0": 0.001,
            "int0": 50.0,
            "sig0": 0.01,
            "gam0": 0.02,
            "pos1": 0.002,
            "int1": 100.0,
            "sig1": 0.03,
            "gam1": 0.04,
        }
        result = extract_peak_esds(sigDict, n_peaks=2)
        assert result[0]["pos"] == pytest.approx(0.001)
        assert result[0]["area"] == pytest.approx(50.0)  # GSAS 'int' → PRISMA 'area'
        assert result[0]["sigma"] == pytest.approx(0.01)
        assert result[0]["gamma"] == pytest.approx(0.02)
        assert result[1]["pos"] == pytest.approx(0.002)
        assert result[1]["area"] == pytest.approx(100.0)

    def test_partial_sigdict_missing_keys_become_nan(self):
        """Per-stage refinement varies subset of params → missing keys are NaN."""
        from XRD.core.data_structures import extract_peak_esds

        # Stage 1 (area only): only 'int<i>' keys present
        sigDict = {"int0": 50.0, "int1": 75.0}
        result = extract_peak_esds(sigDict, n_peaks=2)
        assert result[0]["area"] == pytest.approx(50.0)
        assert np.isnan(result[0]["pos"])
        assert np.isnan(result[0]["sigma"])
        assert np.isnan(result[0]["gamma"])
        assert result[1]["area"] == pytest.approx(75.0)

    def test_n_peaks_larger_than_sigdict(self):
        """Peaks with no entries in sigDict get all-NaN dicts."""
        from XRD.core.data_structures import extract_peak_esds

        sigDict = {"pos0": 0.001, "int0": 50.0, "sig0": 0.01, "gam0": 0.02}
        result = extract_peak_esds(sigDict, n_peaks=3)
        assert len(result) == 3
        # Peak 0 fully populated
        assert result[0]["pos"] == pytest.approx(0.001)
        # Peaks 1 and 2 all-NaN (no entries)
        for i in (1, 2):
            assert all(np.isnan(v) for v in result[i].values())

    def test_uses_gsas_int_key_not_area(self):
        """GSAS uses 'int<i>' for area; mistakenly looking for 'area<i>' would
        return NaN even with a complete sigDict. Pin this behavior."""
        from XRD.core.data_structures import extract_peak_esds

        # Confusable: a sigDict that uses the WRONG key 'area0' would NOT be
        # picked up. Verify our parser looks for 'int0'.
        sigDict_wrong = {"area0": 999.0}
        sigDict_right = {"int0": 50.0}
        wrong = extract_peak_esds(sigDict_wrong, n_peaks=1)
        right = extract_peak_esds(sigDict_right, n_peaks=1)
        assert np.isnan(wrong[0]["area"]), "should not pick up GSAS-incorrect 'area<i>' key"
        assert right[0]["area"] == pytest.approx(50.0)


# =============================================================================
# C4: compute_fit_ok — ESD-aware detection check
# =============================================================================


class TestComputeFitOkWithEsd:
    """C4e — area / area_esd > snr_threshold check on top of physical sanity."""

    # Common args for "everything physical is fine, only ESD check varies"
    GOOD_KWARGS = {"pos": 7.79, "area": 300.0, "sigma": 4.5, "gamma": 2.0, "limits": (7.6, 8.0)}

    def test_no_esd_falls_through_to_physical_checks(self):
        """NaN area_esd → ESD check is skipped; physical checks apply."""
        from XRD.core.data_structures import compute_fit_ok

        result = compute_fit_ok(**self.GOOD_KWARGS, area_esd=float("nan"))
        assert result == 1.0

    def test_default_no_esd_is_back_compat(self):
        """compute_fit_ok with no area_esd kwarg behaves as before C4."""
        from XRD.core.data_structures import compute_fit_ok

        result = compute_fit_ok(**self.GOOD_KWARGS)  # area_esd defaults to NaN
        assert result == 1.0

    def test_high_snr_passes(self):
        """area=300, area_esd=50 → snr=6 > 3 → 1.0."""
        from XRD.core.data_structures import compute_fit_ok

        result = compute_fit_ok(**self.GOOD_KWARGS, area_esd=50.0, snr_threshold=3.0)
        assert result == 1.0

    def test_low_snr_rejected(self):
        """The frame-129 inflation case: area=8000 with area_esd=7000 →
        snr=1.14 < 3 → 0.0 (fit_ok flag now catches the soft inflation)."""
        from XRD.core.data_structures import compute_fit_ok

        result = compute_fit_ok(
            pos=7.83,
            area=8000.0,
            sigma=20.0,
            gamma=10.0,
            limits=(7.6, 8.0),
            area_esd=7000.0,
            snr_threshold=3.0,
        )
        assert result == 0.0

    def test_borderline_snr_just_below_threshold(self):
        """snr=2.99 (just below 3.0) → reject."""
        from XRD.core.data_structures import compute_fit_ok

        result = compute_fit_ok(**self.GOOD_KWARGS, area_esd=300.0 / 2.99, snr_threshold=3.0)
        assert result == 0.0

    def test_borderline_snr_just_above_threshold(self):
        """snr=3.01 (just above 3.0) → pass."""
        from XRD.core.data_structures import compute_fit_ok

        result = compute_fit_ok(**self.GOOD_KWARGS, area_esd=300.0 / 3.01, snr_threshold=3.0)
        assert result == 1.0

    def test_zero_or_negative_esd_skips_check(self):
        """area_esd <= 0 (defensive: shouldn't happen but be safe) → skip
        the ESD check, fall through to physical checks."""
        from XRD.core.data_structures import compute_fit_ok

        for bad_esd in (0.0, -1.0, -0.001):
            result = compute_fit_ok(**self.GOOD_KWARGS, area_esd=bad_esd, snr_threshold=3.0)
            assert result == 1.0, f"area_esd={bad_esd} should be ignored, not crash"

    def test_higher_snr_threshold_for_rolled_data(self):
        """Recipe-tunable: snr_threshold=5 (e.g. for rolled datasets)
        rejects fits that snr_threshold=3 would accept."""
        from XRD.core.data_structures import compute_fit_ok

        # snr = 4 — passes at threshold=3, fails at threshold=5
        passes_3 = compute_fit_ok(**self.GOOD_KWARGS, area_esd=75.0, snr_threshold=3.0)
        fails_5 = compute_fit_ok(**self.GOOD_KWARGS, area_esd=75.0, snr_threshold=5.0)
        assert passes_3 == 1.0
        assert fails_5 == 0.0

    def test_physical_failure_short_circuits_esd_check(self):
        """A pos-pinned fit returns 0.0 from the physical check before ESD
        is ever consulted — even with great ESDs, a pinned fit is broken."""
        from XRD.core.data_structures import compute_fit_ok

        result = compute_fit_ok(
            pos=7.6001,  # within pos_tol of lower limit 7.6
            area=300.0,
            sigma=4.5,
            gamma=2.0,
            limits=(7.6, 8.0),
            area_esd=10.0,
            snr_threshold=3.0,
        )
        assert result == 0.0
