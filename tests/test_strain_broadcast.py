# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""Construction-mode strain calculation (reference_d broadcast).

`calculate_strain` broadcasts a 2-D (peaks, azimuths) reference to the full
(peaks, frames, azimuths) grid. The broadcast result is only ever *read*
(through the valid-value masks and the masked division), never mutated, so it
must not need a dense `.copy()`. These tests pin the exact values written to the
`strain` / `abs strain` columns — NaN where either side is missing/zero — so any
change to the broadcast handling that perturbed a value would be caught.
"""

import numpy as np

from XRD.core.data_structures import XRDDataset


def _ds(params, d_plane, cols=("d", "strain", "abs strain")):
    n_peaks, n_frames, n_azimuths = d_plane.shape
    ds = XRDDataset(n_peaks, n_frames, n_azimuths, list(cols), params)
    assert ds._construction_mode is True  # pre-finalize path under test
    ds._numpy_data[:, :, :, ds.col_idx["d"]] = d_plane.astype("float32")
    return ds


def _expected_strain(d_plane, reference_d):
    ref = np.broadcast_to(
        reference_d[:, np.newaxis, :], d_plane.shape
    ).astype("float32")
    d = d_plane.astype("float32")
    strain = np.full(d.shape, np.nan, dtype="float32")
    mask = (d != 0) & ~np.isnan(d) & (ref != 0) & ~np.isnan(ref)
    strain[mask] = (d[mask] - ref[mask]) / ref[mask]
    return strain


def test_construction_strain_matches_formula(real_gsas_params):
    rng = np.random.default_rng(0)
    d_plane = rng.uniform(5.0, 9.0, size=(2, 5, 4)).astype("float32")
    # Plant sentinels that exercise every masked branch:
    d_plane[0, 0, 0] = 0.0          # d == 0  -> NaN out
    d_plane[1, 2, 1] = np.nan       # d NaN   -> NaN out
    reference_d = rng.uniform(5.0, 9.0, size=(2, 4)).astype("float32")
    reference_d[0, 3] = 0.0         # ref == 0  -> NaN out (whole frame column)
    reference_d[1, 0] = np.nan      # ref NaN   -> NaN out

    ds = _ds(real_gsas_params, d_plane)
    ds.calculate_strain(reference_d)

    strain = ds._numpy_data[:, :, :, ds.col_idx["strain"]]
    abs_strain = ds._numpy_data[:, :, :, ds.col_idx["abs strain"]]
    expected = _expected_strain(d_plane, reference_d)

    assert strain.dtype == np.float32
    assert np.array_equal(strain, expected, equal_nan=True)
    assert np.array_equal(abs_strain, np.abs(expected), equal_nan=True)


def test_construction_strain_all_valid_is_dense_and_finite(real_gsas_params):
    # No sentinels -> every cell valid -> result fully finite, equals formula.
    d_plane = np.full((3, 4, 2), 6.0, dtype="float32")
    d_plane[1] = 6.6  # vary one peak so strain != 0 everywhere there
    reference_d = np.full((3, 2), 6.0, dtype="float32")

    ds = _ds(real_gsas_params, d_plane)
    ds.calculate_strain(reference_d)
    strain = ds._numpy_data[:, :, :, ds.col_idx["strain"]]

    assert np.isfinite(strain).all()
    assert np.array_equal(strain, _expected_strain(d_plane, reference_d))
