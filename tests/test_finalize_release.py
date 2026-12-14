# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""finalize() releases the raw numpy backing arrays (memory win, bit-identical).

After finalize(), the dataset is served entirely from the dask
self.data/frame_numbers/azimuth_angles; nothing reads the _numpy_* attributes
again. Releasing them at the construction->finalized transition avoids holding a
full duplicate of the cube in memory, without changing any value or saved byte.
load_dataset applies the same release to the full-size backing array the
constructor allocates but a loaded dataset never reads.

These tests pin the invariant (_numpy_* is None once finalized) — which fails on
stock, where the arrays stay resident — and prove save/load stays bit-identical.
"""

import numpy as np

from XRD.core import io
from XRD.core.data_structures import XRDDataset


def _built(make_dataset, real_gsas_params):
    cols = ["pos", "area", "d"]
    rng = np.random.default_rng(3)
    data = rng.uniform(1.0, 9.0, size=(2, 5, 4, len(cols))).astype("float32")
    data[0, 1, 2, 0] = np.nan  # carry a NaN through finalize + save/load
    ds = make_dataset(
        n_peaks=2,
        n_frames=5,
        n_azimuths=4,
        measurement_cols=cols,
        data=data,
        finalize=False,
        params=real_gsas_params,
    )
    ds._numpy_frame_numbers[0] = np.arange(5)
    ds._numpy_frame_numbers[1] = np.arange(5)
    ds._numpy_azimuth_angles[0] = np.array([-90.0, -30.0, 30.0, 90.0], dtype="float32")
    ds._numpy_azimuth_angles[1] = np.array([-90.0, -30.0, 30.0, 90.0], dtype="float32")
    return ds, data


def test_finalize_releases_numpy_backing(make_dataset, real_gsas_params):
    ds, data = _built(make_dataset, real_gsas_params)
    ds.finalize()
    # Released once finalized (this assertion fails on stock, which keeps them).
    assert ds._numpy_data is None
    assert ds._numpy_frame_numbers is None
    assert ds._numpy_azimuth_angles is None
    # The dask arrays still serve the full cube, bit-identical to the input.
    assert ds.data is not None
    computed = ds.data.compute()
    assert computed.dtype == np.float32
    assert np.array_equal(computed, data, equal_nan=True)


def test_finalize_idempotent_after_release(make_dataset, real_gsas_params):
    ds, _ = _built(make_dataset, real_gsas_params)
    ds.finalize()
    first = ds.data
    ds.finalize()  # no-op; must not touch the now-None buffers or crash
    assert ds.data is first
    assert ds._numpy_data is None
    assert ds._construction_mode is False


def test_save_roundtrip_identical_with_release(make_dataset, real_gsas_params, tmp_path):
    ds, _ = _built(make_dataset, real_gsas_params)
    ds.finalize()
    before = ds.data.compute()
    before_frames = ds.frame_numbers.compute()
    before_az = ds.azimuth_angles.compute()

    path = str(tmp_path / "ds")
    io.save_dataset(ds, path)
    loaded = io.load_dataset(path, real_gsas_params, XRDDataset)

    # Companion win: a loaded dataset drops its unread construction backing.
    assert loaded._numpy_data is None
    assert loaded._numpy_frame_numbers is None
    assert loaded._numpy_azimuth_angles is None

    # Round-trip is bit-identical (values + dtype), NaNs preserved.
    after = loaded.data.compute()
    assert after.dtype == before.dtype
    assert np.array_equal(after, before, equal_nan=True)
    assert np.array_equal(loaded.frame_numbers.compute(), before_frames)
    assert np.array_equal(loaded.azimuth_angles.compute(), before_az)
