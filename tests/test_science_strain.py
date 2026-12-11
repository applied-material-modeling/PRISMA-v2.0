# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
P0-2 · strain scientific correctness (both implementations)
===========================================================
strain = (d - d_ref) / d_ref, computed against **known** d/d_ref pairs.

Both implementations follow the NaN-is-uncomputable convention (a resolved
finding — the array method previously wrote 0.0 on invalid input, which was
indistinguishable from a real zero-strain bin and contradicted the missing-data
sentinel used everywhere else in the dataset):

- XRDDataset.calculate_strain (array method, data_structures.py): where d or
  d_ref is 0/NaN it leaves **NaN** (``strain = np.full_like(..., nan)`` then
  fills only the valid mask).
- processing_utils.calculate_strain (scalar helper): returns **NaN** when
  ref_d == 0 or NaN.

A real zero-strain bin (d == d_ref, both finite and nonzero) is still 0.0 —
only uncomputable bins are NaN. This matters for peak-presence validation:
suppressed/absent peaks have NaN d, so their strain must be NaN, not a spurious 0.
"""

from __future__ import annotations

import numpy as np
import pytest

from XRD.core.processing_utils import calculate_strain as strain_scalar


class TestScalarStrainHelper:
    """processing_utils.calculate_strain — scalar, NaN on invalid reference."""

    def test_reference_values(self):
        assert strain_scalar(1.515, 1.5) == pytest.approx(0.01, abs=1e-9)
        assert strain_scalar(0.99, 1.0) == pytest.approx(-0.01, abs=1e-9)
        assert strain_scalar(1.5, 1.5) == pytest.approx(0.0, abs=1e-12)

    def test_zero_reference_is_nan(self):
        assert np.isnan(strain_scalar(1.5, 0.0))

    def test_nan_reference_is_nan(self):
        assert np.isnan(strain_scalar(1.5, float("nan")))

    def test_array_dspacing_with_scalar_reference(self):
        d = np.array([1.515, 1.5, 1.53])
        out = strain_scalar(d, 1.5)
        np.testing.assert_allclose(out, [0.01, 0.0, 0.02], atol=1e-9)


class TestDatasetStrainMethod:
    """XRDDataset.calculate_strain — array method, NaN on invalid (construction path)."""

    def _make(self, make_dataset, d_row, cols=("d", "strain", "abs strain")):
        ds = make_dataset(1, 1, 3, list(cols), finalize=False)
        ds._numpy_data[0, 0, :, ds.col_idx["d"]] = np.asarray(d_row, dtype="float32")
        return ds

    def test_reference_values(self, make_dataset):
        ds = self._make(make_dataset, [1.515, 1.5, 1.53])
        ds.calculate_strain(np.array([[1.5, 1.5, 1.5]], dtype="float32"))
        strain = ds._numpy_data[0, 0, :, ds.col_idx["strain"]]
        np.testing.assert_allclose(strain, [0.01, 0.0, 0.02], atol=1e-5)

    def test_real_zero_strain_stays_zero(self, make_dataset):
        # d == d_ref (both finite/nonzero) is a REAL zero-strain measurement → 0.0,
        # not NaN. Only uncomputable bins are NaN (see the invalid-input tests below).
        ds = self._make(make_dataset, [1.515, 1.5, 1.53])
        ds.calculate_strain(np.array([[1.5, 1.5, 1.5]], dtype="float32"))
        strain = ds._numpy_data[0, 0, :, ds.col_idx["strain"]]
        assert strain[1] == 0.0
        assert not np.isnan(strain[1])

    def test_abs_strain_column(self, make_dataset):
        ds = self._make(make_dataset, [1.485, 1.5, 1.53])  # first is negative strain
        ds.calculate_strain(np.array([[1.5, 1.5, 1.5]], dtype="float32"))
        strain = ds._numpy_data[0, 0, :, ds.col_idx["strain"]]
        abs_strain = ds._numpy_data[0, 0, :, ds.col_idx["abs strain"]]
        assert strain[0] == pytest.approx(-0.01, abs=1e-5)
        np.testing.assert_allclose(abs_strain, np.abs(strain), atol=1e-6)

    def test_zero_dspacing_yields_nan(self, make_dataset):
        # Middle d == 0 is invalid → NaN (the missing-data sentinel), NOT 0.0.
        ds = self._make(make_dataset, [1.515, 0.0, 1.53])
        ds.calculate_strain(np.array([[1.5, 1.5, 1.5]], dtype="float32"))
        strain = ds._numpy_data[0, 0, :, ds.col_idx["strain"]]
        assert np.isnan(strain[1])
        assert strain[0] == pytest.approx(0.01, abs=1e-5)

    def test_zero_reference_yields_nan(self, make_dataset):
        ds = self._make(make_dataset, [1.515, 1.52, 1.53])
        ds.calculate_strain(np.array([[1.5, 0.0, 1.5]], dtype="float32"))
        strain = ds._numpy_data[0, 0, :, ds.col_idx["strain"]]
        assert np.isnan(strain[1])  # invalid reference → NaN, not 0.0
        assert strain[2] == pytest.approx(0.02, abs=1e-5)

    def test_nan_dspacing_yields_nan(self, make_dataset):
        # A suppressed/absent peak has NaN d — its strain must be NaN, not 0.
        ds = self._make(make_dataset, [1.515, np.nan, 1.53])
        ds.calculate_strain(np.array([[1.5, 1.5, 1.5]], dtype="float32"))
        strain = ds._numpy_data[0, 0, :, ds.col_idx["strain"]]
        assert np.isnan(strain[1])

    def test_reference_broadcast_over_frames(self, make_dataset):
        # ref_d shape (peaks, az) must broadcast across the frames axis.
        ds = make_dataset(1, 3, 2, ["d", "strain", "abs strain"], finalize=False)
        for f in range(3):
            ds._numpy_data[0, f, :, ds.col_idx["d"]] = [1.515, 1.53]
        ds.calculate_strain(np.array([[1.5, 1.5]], dtype="float32"))
        strain = ds._numpy_data[0, :, :, ds.col_idx["strain"]]
        assert strain.shape == (3, 2)
        for f in range(3):
            np.testing.assert_allclose(strain[f], [0.01, 0.02], atol=1e-5)


class TestImplementationsAgree:
    """Resolved contract: both implementations now yield NaN on invalid input."""

    def test_agree_nan_on_zero_reference(self, make_dataset):
        # scalar helper → NaN
        assert np.isnan(strain_scalar(1.5, 0.0))
        # array method → NaN (was 0.0 before the fix)
        ds = make_dataset(1, 1, 1, ["d", "strain", "abs strain"], finalize=False)
        ds._numpy_data[0, 0, 0, ds.col_idx["d"]] = 1.5
        ds.calculate_strain(np.array([[0.0]], dtype="float32"))
        assert np.isnan(ds._numpy_data[0, 0, 0, ds.col_idx["strain"]])
