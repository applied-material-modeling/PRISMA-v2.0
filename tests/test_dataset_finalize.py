# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
P0-4 · finalize() is lossless, idempotent, and NaN/edge-preserving
==================================================================
finalize() converts the construction-time numpy buffer to a dask array. That
conversion must not alter values (including NaN, ±Inf, tiny/large magnitudes),
must keep float32 dtype, must be idempotent, and must lock further mutation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _assert_equal_with_nan(a, b):
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    finite = ~np.isnan(a)
    # array_equal (not almost_equal) — same float32 bits, so exact incl. ±Inf.
    assert np.array_equal(a[finite], b[finite])


class TestFinalizeLossless:
    def test_edge_values_survive_compute(self, make_dataset):
        vals = np.array([1e-7, -1e-7, 1e38, -1e38, np.inf, -np.inf, np.nan], dtype="float32")
        ds = make_dataset(1, 1, 7, ["pos"], finalize=False)
        ds._numpy_data[0, 0, :, 0] = vals
        original = ds._numpy_data.copy()

        ds.finalize()
        computed = ds.data.compute()

        assert computed.dtype == np.float32
        _assert_equal_with_nan(computed, original)

    def test_nan_count_invariant(self, make_dataset):
        rng = np.random.RandomState(11)
        data = rng.random((2, 3, 4, 3)).astype("float32")
        data[0, 0] = np.nan
        data[1, 2, 3, 2] = np.nan
        ds = make_dataset(2, 3, 4, ["pos", "area", "d"], data=data, finalize=False)
        before = int(np.sum(np.isnan(ds._numpy_data)))
        ds.finalize()
        after = int(np.sum(np.isnan(ds.data.compute())))
        assert after == before

    def test_default_dataset_is_all_nan_after_finalize(self, make_dataset):
        # No data written → construction buffer is all NaN → survives finalize.
        ds = make_dataset(1, 2, 3, ["pos", "area", "d"], finalize=True)
        assert np.all(np.isnan(ds.data.compute()))


class TestFinalizeIdempotent:
    def test_second_finalize_is_noop(self, make_dataset):
        data = np.arange(1 * 2 * 3 * 3, dtype="float32").reshape(1, 2, 3, 3)
        ds = make_dataset(1, 2, 3, ["pos", "area", "d"], data=data, finalize=True)
        first = ds.data.compute().copy()
        chunks_before = ds.data.chunks

        ds.finalize()  # already finalized → guarded no-op
        second = ds.data.compute()

        assert np.array_equal(first, second)
        assert ds.data.chunks == chunks_before
        assert ds._construction_mode is False


class TestFinalizeLocksMutation:
    def test_set_frame_data_after_finalize_raises(self, make_dataset):
        ds = make_dataset(1, 2, 3, ["pos", "area", "d"], finalize=True)
        df = pd.DataFrame(
            {
                "azimuth": [-90, 0, 90],
                "frame": [0, 0, 0],
                "pos": [1, 2, 3],
                "area": [1, 1, 1],
                "d": [1.5, 1.5, 1.5],
            }
        )
        with pytest.raises(RuntimeError, match="Cannot modify data after finalization"):
            ds.set_frame_data(0, 0, df)


class TestConstructionCalcThenFinalize:
    def test_strain_computed_in_construction_survives_finalize(self, make_dataset):
        ds = make_dataset(1, 2, 2, ["d", "strain", "abs strain"], finalize=False)
        for f in range(2):
            ds._numpy_data[0, f, :, ds.col_idx["d"]] = [1.515, 1.53]
        ds.calculate_strain(np.array([[1.5, 1.5]], dtype="float32"))
        strain_before = ds._numpy_data[0, :, :, ds.col_idx["strain"]].copy()

        ds.finalize()
        strain_after = ds.data.compute()[0, :, :, ds.col_idx["strain"]]

        np.testing.assert_array_almost_equal(strain_after, strain_before, decimal=6)
        np.testing.assert_allclose(strain_after[0], [0.01, 0.02], atol=1e-5)
