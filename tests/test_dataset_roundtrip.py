# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
P0-3 · NaN-vs-0 sentinel survives the zarr save/load roundtrip
==============================================================
XRDDataset initializes ``_numpy_data`` to **NaN** (not 0) so consumers can tell
"no fit ran" (NaN) apart from "fit converged to zero" (0.0). This distinction is
only meaningful if it survives serialization through zarr's Blosc/zstd codecs and
``da.from_zarr`` reload — and if the reloaded dataset is actually usable.

Uses the real XRD.core.io save/load path (dask + zarr are real in CI). No data
is committed; the dataset is built at runtime.
"""

from __future__ import annotations

import numpy as np


def _mixed_data(n_peaks, n_frames, n_azimuths, n_meas):
    """Deterministic array containing finite values, explicit 0.0, and NaN holes."""
    rng = np.random.RandomState(7)
    arr = rng.random((n_peaks, n_frames, n_azimuths, n_meas)).astype("float32")
    arr[0, 0, 0, :] = 0.0  # explicit zeros ("fit → zero")
    arr[0, 1, :, 0] = np.nan  # a NaN hole ("no fit ran")
    arr[-1, -1, -1, -1] = np.nan
    return arr


class TestNaNSentinelRoundtrip:
    def test_nan_mask_survives_zarr(self, make_dataset, assert_dataset_roundtrip, tmp_path):
        cols = ["pos", "area", "d"]
        data = _mixed_data(2, 4, 6, len(cols))
        ds = make_dataset(2, 4, 6, cols, data=data, finalize=True)
        # assert_dataset_roundtrip enforces np.isnan(orig)==np.isnan(loaded) elementwise.
        loaded = assert_dataset_roundtrip(ds, tmp_path / "nan_rt")
        reloaded = loaded.data.compute()
        # Explicit zeros must remain exactly zero (not coerced to NaN or drift).
        assert np.all(reloaded[0, 0, 0, :] == 0.0)
        # The planted NaN holes must still be NaN.
        assert np.all(np.isnan(reloaded[0, 1, :, 0]))
        assert np.isnan(reloaded[-1, -1, -1, -1])

    def test_finite_count_preserved(self, make_dataset, tmp_path):
        from XRD.core.data_structures import XRDDataset

        cols = ["pos", "area", "d"]
        data = _mixed_data(2, 4, 6, len(cols))
        ds = make_dataset(2, 4, 6, cols, data=data, finalize=True)
        before = int(np.sum(np.isfinite(ds.data.compute())))

        path = str(tmp_path / "finite_rt")
        ds.save(path)
        loaded = XRDDataset.load(path, ds.params)
        after = int(np.sum(np.isfinite(loaded.data.compute())))
        assert after == before

    def test_all_nan_dataset_roundtrips(self, make_dataset, assert_dataset_roundtrip, tmp_path):
        # A dataset where every fit failed is all-NaN; it must still save+load and
        # come back all-NaN (a real failure mode the pipeline must persist honestly).
        ds = make_dataset(1, 3, 4, ["pos", "area", "d"], finalize=True)  # default NaN
        loaded = assert_dataset_roundtrip(ds, tmp_path / "allnan_rt")
        assert np.all(np.isnan(loaded.data.compute()))


class TestReloadedDatasetIsUsable:
    def test_accessors_and_strain_after_reload(self, make_dataset, tmp_path):
        from XRD.core.data_structures import XRDDataset

        # No pre-existing "strain" column: on a finalized/reloaded dataset,
        # calculate_strain routes through add_measurement, which APPENDS a new
        # column (and is a silent no-op if the column already exists — so a
        # freshly-computed strain requires the column to be absent).
        cols = ["pos", "area", "d"]
        rng = np.random.RandomState(3)
        data = rng.random((2, 5, 4, len(cols))).astype("float32")
        data[:, :, :, cols.index("d")] = 1.6  # uniform d so strain is well-defined
        ds = make_dataset(2, 5, 4, cols, data=data, finalize=True)

        path = str(tmp_path / "usable_rt")
        ds.save(path)
        loaded = XRDDataset.load(path, ds.params)

        # Accessors compute without error and return correct shapes.
        assert loaded.get_peak(0).compute().shape == (5, 4, len(cols))
        assert loaded.get_measurement("d").compute().shape == (2, 5, 4)

        # A reloaded dataset (construction_mode=False) can still run strain math;
        # the "strain"/"abs strain" columns are appended.
        ref_d = np.full((2, 4), 1.6, dtype="float32")
        loaded.calculate_strain(ref_d)
        assert "strain" in loaded.col_idx
        strain = loaded.get_measurement("strain").compute()
        # d == ref everywhere → strain ~ 0.
        assert np.allclose(strain, 0.0, atol=1e-6)

    def test_col_idx_and_metadata_preserved(self, make_dataset, tmp_path):
        from XRD.core.data_structures import XRDDataset

        cols = ["pos", "area", "sigma", "gamma", "d"]
        ds = make_dataset(3, 4, 6, cols, finalize=True)
        path = str(tmp_path / "meta_rt")
        ds.save(path)
        loaded = XRDDataset.load(path, ds.params)
        assert loaded.col_idx == ds.col_idx
        assert loaded.measurement_cols == cols
        assert loaded.n_peaks == 3
        assert loaded.n_azimuths == 6


class TestReferenceValuesRoundtrip:
    def test_reference_values_survive(self, make_dataset, tmp_path):
        from XRD.core.data_structures import XRDDataset

        ds = make_dataset(2, 4, 6, ["pos", "area", "d"], finalize=True)
        ref_d = np.array([[1.5] * 6, [2.8] * 6], dtype="float32")
        ds.reference_values = {"d": ref_d, "area": np.full((2, 6), 1000.0, dtype="float32")}

        path = str(tmp_path / "ref_rt")
        ds.save(path)
        loaded = XRDDataset.load(path, ds.params)

        assert loaded.reference_values is not None
        assert set(loaded.reference_values.keys()) == {"d", "area"}
        np.testing.assert_array_almost_equal(loaded.reference_values["d"], ref_d, decimal=5)
        # reference_d is derived from reference_values["d"] on load.
        np.testing.assert_array_almost_equal(loaded.reference_d, ref_d, decimal=5)
