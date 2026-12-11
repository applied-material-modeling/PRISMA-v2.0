# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
P0-1 · d-spacing scientific correctness
=======================================
Validates Bragg's law d-spacing against **hand-computed reference values**
(not self-comparison), for both implementations that exist in the codebase:

- XRD.utils.utils.calculate_d_spacing        (scalar, ``@lru_cache``)
- XRD.core.processing_utils.calculate_d_spacing (array-capable, no cache)

Bragg: d = λ / (2·sin(θ)), with θ = 2θ/2.

Reference values are computed by hand here so a regression in the formula
(wrong factor, radians/degrees slip, θ vs 2θ) is caught, not masked. No data
files are committed — every constant is inline and independently checkable.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from XRD.core.processing_utils import calculate_d_spacing as d_array
from XRD.utils.utils import calculate_d_spacing as d_cached

# --- INF-3: inline, hand-computed Bragg reference table -----------------------
# Each row: (two_theta_deg, wavelength_A, expected_d_A). Verified by hand:
#   2θ=60°, λ=1.54  → θ=30°, sin=0.5      → 1.54 / 1.0      = 1.540000
#   2θ=90°, λ=1.54  → θ=45°, sin=√2/2     → 1.54 / 1.414214 = 1.088944
#   2θ=6.78°,λ=0.1173→θ=3.39°,sin=0.059146→0.1173/0.118293 = 0.991606
REFERENCE_TABLE = [
    (60.0, 1.54, 1.54 / (2 * math.sin(math.radians(30.0)))),
    (90.0, 1.54, 1.54 / (2 * math.sin(math.radians(45.0)))),
    (6.78, 0.1173, 0.1173 / (2 * math.sin(math.radians(3.39)))),
    (120.0, 1.0, 1.0 / (2 * math.sin(math.radians(60.0)))),
]


class TestBraggReferenceValues:
    """Both implementations must reproduce hand-computed d-spacings."""

    @pytest.mark.parametrize(("two_theta", "wavelength", "expected"), REFERENCE_TABLE)
    def test_cached_scalar_matches_reference(self, two_theta, wavelength, expected):
        assert d_cached(two_theta, wavelength) == pytest.approx(expected, rel=1e-9)

    @pytest.mark.parametrize(("two_theta", "wavelength", "expected"), REFERENCE_TABLE)
    def test_array_impl_matches_reference(self, two_theta, wavelength, expected):
        assert float(d_array(two_theta, wavelength)) == pytest.approx(expected, rel=1e-9)

    def test_sixty_deg_cu_is_exactly_wavelength(self):
        # sin(30°)=0.5 so d = λ/(2·0.5) = λ exactly. A clean anchor value.
        assert d_cached(60.0, 1.54) == pytest.approx(1.54, rel=1e-12)
        assert float(d_array(60.0, 1.54)) == pytest.approx(1.54, rel=1e-12)

    def test_two_implementations_agree(self):
        for two_theta, wavelength, _ in REFERENCE_TABLE:
            assert d_cached(two_theta, wavelength) == pytest.approx(
                float(d_array(two_theta, wavelength)), rel=1e-12
            )


class TestEdgeCases:
    """Degenerate 2θ and non-finite inputs must not crash and must be sane."""

    def test_zero_two_theta_is_inf(self):
        # sin(0)=0 → division by zero → +inf (both use np.errstate/np.sin path).
        assert math.isinf(d_cached(0.0, 1.54))
        assert np.isinf(float(d_array(0.0, 1.54)))

    def test_nan_two_theta_propagates(self):
        assert math.isnan(d_cached(float("nan"), 1.54))
        assert np.isnan(float(d_array(float("nan"), 1.54)))

    def test_180_deg_is_half_wavelength(self):
        # θ=90°, sin=1 → d = λ/2. Backscatter limit.
        assert d_cached(180.0, 1.54) == pytest.approx(0.77, rel=1e-9)


class TestArrayBroadcasting:
    """The processing_utils implementation must be shape-preserving."""

    def test_1d_array_input(self):
        tt = np.array([60.0, 90.0, 120.0])
        out = d_array(tt, 1.54)
        assert out.shape == (3,)
        np.testing.assert_allclose(
            out, [1.54, 1.54 / math.sqrt(2), 1.54 / (2 * math.sin(math.radians(60.0)))], rtol=1e-9
        )

    def test_2d_array_input(self):
        tt = np.array([[60.0, 90.0], [120.0, 60.0]])
        out = d_array(tt, 1.54)
        assert out.shape == (2, 2)
        assert out[0, 0] == pytest.approx(1.54, rel=1e-9)
        assert out[1, 1] == pytest.approx(1.54, rel=1e-9)


class TestCacheBehavior:
    """The scalar implementation is memoized; verify the cache actually engages."""

    def test_repeated_call_is_cached(self):
        d_cached.cache_clear()
        d_cached(73.21, 1.2345)
        first = d_cached.cache_info()
        assert first.misses >= 1
        d_cached(73.21, 1.2345)  # identical args → hit
        second = d_cached.cache_info()
        assert second.hits == first.hits + 1
