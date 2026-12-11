# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
P0-8 · fit-quality science: FWHM, fit_ok gating, and ESD extraction
===================================================================
The pure scientific functions that decide which peak fits are trustworthy and
that feed the (pipeline-embedded) reference aggregation. Getting these wrong
silently corrupts every downstream reference and strain value.

- estimate_peak_fwhm: pseudo-Voigt FWHM (deg 2θ) from GSAS sigma (Gaussian
  variance, centideg²) and gamma (Lorentzian FWHM, centideg).
    pure Gaussian  → 2.355·√sigma / 100
    pure Lorentzian→ gamma / 100
- compute_fit_ok: 1.0 good / 0.0 rejected / NaN undecidable, from physical
  sanity floors + an area/area_esd SNR gate (with a raw peak-height SNR
  fallback when no ESD is available) + an opt-in per-peak local-Rwp gate.
- extract_peak_esds: parse GSAS sigDict; note 'int<i>' maps to 'area'.

(Full reference-median aggregation is exercised end-to-end in the M2 pipeline
test; it lives inline in fit_images and is not independently importable.)
"""

from __future__ import annotations

import math

import pytest

from XRD.core.data_structures import compute_fit_ok, estimate_peak_fwhm, extract_peak_esds

LIMITS = (6.5, 7.1)


class TestEstimatePeakFWHM:
    def test_pure_gaussian(self):
        # sigma=100 centideg² → 2.355·√100/100 = 0.2355 deg
        assert estimate_peak_fwhm(100.0, 0.0) == pytest.approx(2.355 * math.sqrt(100.0) / 100.0)

    def test_pure_lorentzian(self):
        # gamma=100 centideg → 1.0 deg (Voigt reduces to the Lorentzian term)
        assert estimate_peak_fwhm(0.0, 100.0) == pytest.approx(1.0, rel=1e-6)

    def test_mixed_between_components(self):
        g = estimate_peak_fwhm(100.0, 0.0)
        lo = estimate_peak_fwhm(0.0, 100.0)
        mixed = estimate_peak_fwhm(100.0, 100.0)
        # Voigt FWHM exceeds either pure component individually.
        assert mixed > g
        assert mixed > lo

    def test_floor_applied(self):
        assert estimate_peak_fwhm(0.0, 0.0) == pytest.approx(0.0001)

    def test_negative_inputs_clamped(self):
        # max(sigma,0)/max(gamma,0) → same as (0,0) → floor.
        assert estimate_peak_fwhm(-50.0, -50.0) == pytest.approx(0.0001)

    def test_monotonic_in_sigma(self):
        vals = [estimate_peak_fwhm(s, 0.0) for s in (25.0, 100.0, 400.0)]
        assert vals[0] < vals[1] < vals[2]


class TestComputeFitOk:
    def test_good_fit_passes(self):
        assert compute_fit_ok(6.78, 100.0, 100.0, 0.0, LIMITS) == 1.0

    def test_position_pinned_to_limit_rejected(self):
        # within pos_tol (0.005) of a limit → optimizer hit the boundary → 0.0
        assert compute_fit_ok(6.5001, 100.0, 100.0, 0.0, LIMITS) == 0.0
        assert compute_fit_ok(7.0999, 100.0, 100.0, 0.0, LIMITS) == 0.0

    def test_fwhm_too_wide_rejected(self):
        # sigma huge → fwhm >> 1.0° ceiling
        assert compute_fit_ok(6.78, 100.0, 1e6, 0.0, LIMITS) == 0.0

    def test_fwhm_too_narrow_rejected(self):
        # sigma=gamma=0 → fwhm 0.0001 < 0.005 floor
        assert compute_fit_ok(6.78, 100.0, 0.0, 0.0, LIMITS) == 0.0

    def test_area_below_floor_rejected(self):
        assert compute_fit_ok(6.78, 0.3, 100.0, 0.0, LIMITS) == 0.0

    def test_snr_gate_rejects_low_significance(self):
        # area/area_esd = 100/50 = 2.0 < 3.0 → not a real detection
        assert compute_fit_ok(6.78, 100.0, 100.0, 0.0, LIMITS, area_esd=50.0) == 0.0

    def test_snr_gate_passes_high_significance(self):
        # area/area_esd = 100/10 = 10 ≥ 3.0
        assert compute_fit_ok(6.78, 100.0, 100.0, 0.0, LIMITS, area_esd=10.0) == 1.0

    def test_nan_esd_skips_snr_check(self):
        assert compute_fit_ok(6.78, 100.0, 100.0, 0.0, LIMITS, area_esd=float("nan")) == 1.0

    # --- raw peak-height SNR fallback (used only when area_esd is unavailable) ---

    def test_raw_snr_fallback_rejects_when_esd_nan(self):
        # No ESD → fall back to raw peak-height SNR; 1.5 < 3.0 → not a detection.
        assert (
            compute_fit_ok(6.78, 100.0, 100.0, 0.0, LIMITS, area_esd=float("nan"), raw_snr=1.5)
            == 0.0
        )

    def test_raw_snr_fallback_passes_when_esd_nan(self):
        assert (
            compute_fit_ok(6.78, 100.0, 100.0, 0.0, LIMITS, area_esd=float("nan"), raw_snr=6.0)
            == 1.0
        )

    def test_esd_preferred_over_raw_snr(self):
        # Finite passing ESD wins even if raw_snr would reject...
        assert compute_fit_ok(6.78, 100.0, 100.0, 0.0, LIMITS, area_esd=10.0, raw_snr=0.0) == 1.0
        # ...and a failing ESD rejects even if raw_snr would pass.
        assert compute_fit_ok(6.78, 100.0, 100.0, 0.0, LIMITS, area_esd=50.0, raw_snr=100.0) == 0.0

    def test_both_esd_and_raw_snr_nan_skips_check(self):
        # Neither detection signal available → physical-sanity checks stand → pass.
        assert (
            compute_fit_ok(
                6.78, 100.0, 100.0, 0.0, LIMITS, area_esd=float("nan"), raw_snr=float("nan")
            )
            == 1.0
        )

    def test_raw_snr_respects_threshold(self):
        assert (
            compute_fit_ok(
                6.78,
                100.0,
                100.0,
                0.0,
                LIMITS,
                area_esd=float("nan"),
                raw_snr=4.0,
                snr_threshold=3.0,
            )
            == 1.0
        )
        assert (
            compute_fit_ok(
                6.78,
                100.0,
                100.0,
                0.0,
                LIMITS,
                area_esd=float("nan"),
                raw_snr=4.0,
                snr_threshold=5.0,
            )
            == 0.0
        )

    # --- opt-in per-peak local-Rwp gate ---

    def test_local_rwp_gate_off_by_default(self):
        # A high local_rwp does nothing unless local_rwp_max is set.
        assert compute_fit_ok(6.78, 100.0, 100.0, 0.0, LIMITS, area_esd=10.0, local_rwp=0.9) == 1.0

    def test_local_rwp_gate_rejects_when_max_set(self):
        assert (
            compute_fit_ok(
                6.78, 100.0, 100.0, 0.0, LIMITS, area_esd=10.0, local_rwp=0.9, local_rwp_max=0.5
            )
            == 0.0
        )

    def test_local_rwp_gate_passes_below_max(self):
        assert (
            compute_fit_ok(
                6.78, 100.0, 100.0, 0.0, LIMITS, area_esd=10.0, local_rwp=0.3, local_rwp_max=0.5
            )
            == 1.0
        )

    def test_local_rwp_nan_never_gates(self):
        # NaN local_rwp cannot gate even when a max is set.
        assert (
            compute_fit_ok(
                6.78,
                100.0,
                100.0,
                0.0,
                LIMITS,
                area_esd=10.0,
                local_rwp=float("nan"),
                local_rwp_max=0.5,
            )
            == 1.0
        )

    def test_non_finite_input_is_nan(self):
        assert math.isnan(compute_fit_ok(float("nan"), 100.0, 100.0, 0.0, LIMITS))
        assert math.isnan(compute_fit_ok(6.78, float("inf"), 100.0, 0.0, LIMITS))


class TestExtractPeakESDs:
    def test_int_key_maps_to_area(self):
        sig = {"pos0": 0.1, "int0": 0.2, "sig0": 0.3, "gam0": 0.4}
        out = extract_peak_esds(sig, n_peaks=1)
        assert out == [{"pos": 0.1, "area": 0.2, "sigma": 0.3, "gamma": 0.4}]

    def test_two_peaks_indexed_independently(self):
        sig = {"pos0": 0.1, "int0": 0.2, "pos1": 1.1, "int1": 1.2}
        out = extract_peak_esds(sig, n_peaks=2)
        assert out[0]["pos"] == 0.1
        assert out[0]["area"] == 0.2
        assert out[1]["pos"] == 1.1
        assert out[1]["area"] == 1.2
        # unspecified params default to NaN
        assert math.isnan(out[0]["sigma"])
        assert math.isnan(out[1]["gamma"])

    def test_missing_keys_are_nan(self):
        out = extract_peak_esds({}, n_peaks=1)
        assert all(math.isnan(v) for v in out[0].values())

    def test_non_dict_returns_all_nan(self):
        out = extract_peak_esds(None, n_peaks=3)
        assert len(out) == 3
        for peak in out:
            assert set(peak.keys()) == {"pos", "area", "sigma", "gamma"}
            assert all(math.isnan(v) for v in peak.values())
