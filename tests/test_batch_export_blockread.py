# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""Batch-export reads one peak block once (instead of once per measurement).

`run_batch_analysis` used to call ``data[peak_idx, :, :, m].compute()`` inside
the per-measurement loop. Because the zarr chunk spans the whole measurement
axis, every such call re-read/decompressed the entire peak block — N_measurements
times per peak, plus re-reading the loop-invariant frame/azimuth vectors. The
fix reads ``data[peak_idx].compute()`` once per peak and slices in NumPy.

Two guarantees are tested:
  * value identity — a NumPy slice of the whole-peak block equals the old
    per-measurement zarr slice, element-for-element (NaN-aware), same dtype;
  * the improvement itself — exactly one block read (and one frame / one azimuth
    read) per peak, which fails against the pre-fix per-measurement code.
"""

import numpy as np
import pytest


def _finalized(make_dataset, real_gsas_params):
    cols = ["pos", "area", "d", "strain"]
    rng = np.random.default_rng(1)
    data = rng.uniform(0.001, 0.01, size=(2, 6, 4, len(cols))).astype("float32")
    data[0, 1, 2, 0] = np.nan  # ensure NaN cells are carried identically
    data[1, 4, 0, 3] = np.nan
    ds = make_dataset(
        n_peaks=2,
        n_frames=6,
        n_azimuths=4,
        measurement_cols=cols,
        data=data,
        finalize=False,
        params=real_gsas_params,
    )
    ds._numpy_frame_numbers[0] = np.arange(6)
    ds._numpy_frame_numbers[1] = np.arange(6)
    ds._numpy_azimuth_angles[0] = np.array([-90.0, -30.0, 30.0, 90.0], dtype="float32")
    ds._numpy_azimuth_angles[1] = np.array([-90.0, -30.0, 30.0, 90.0], dtype="float32")
    ds.finalize()
    ds.reference_values = {c: np.full((2, 4), 0.005, dtype="float32") for c in cols}
    return ds


def test_block_slice_equals_per_measurement(make_dataset, real_gsas_params):
    """Whole-peak block sliced in NumPy == per-measurement zarr slice."""
    ds = _finalized(make_dataset, real_gsas_params)
    n_peaks, _, _, n_meas = ds.data.shape
    expected_frames = np.arange(6)
    expected_azimuths = np.array([-90.0, -30.0, 30.0, 90.0], dtype="float32")
    for p in range(n_peaks):
        block = ds.data[p].compute()  # the fix's single read
        for m in range(n_meas):
            per_meas = ds.data[p, :, :, m].compute()  # the old per-measurement read
            assert block[:, :, m].dtype == per_meas.dtype
            assert np.array_equal(block[:, :, m], per_meas, equal_nan=True)
        # The hoisted frame/azimuth reads are loop-invariant in measurement and
        # read via the same per-peak expression as before — pin them to ground
        # truth so a future mis-index of the peak axis would be caught.
        assert np.array_equal(ds.frame_numbers[p, :].compute(), expected_frames)
        assert np.array_equal(ds.azimuth_angles[p, :].compute(), expected_azimuths)


class _CountingResult:
    """Wraps a sliced (lazy) array, counting the .compute() that materializes it."""

    def __init__(self, inner, counter, key):
        self._inner = inner
        self._counter = counter
        self._key = key

    def compute(self):
        self._counter[self._key] += 1
        return self._inner.compute() if hasattr(self._inner, "compute") else self._inner

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _CountingArray:
    """Proxy over a dataset array that counts compute()-triggering slice reads."""

    def __init__(self, inner, counter, key):
        self._inner = inner
        self._counter = counter
        self._key = key

    def __getitem__(self, idx):
        return _CountingResult(self._inner[idx], self._counter, self._key)

    @property
    def shape(self):
        return self._inner.shape

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_batch_analysis_one_block_read_per_peak(qapp, make_dataset, real_gsas_params, monkeypatch):
    """run_batch_analysis reads each peak's block exactly once (fails pre-fix)."""
    from PySide6.QtWidgets import QMessageBox

    from XRD.gui.data_analyzer import DataAnalyzer

    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)

    ds = _finalized(make_dataset, real_gsas_params)
    n_peaks = ds.data.shape[0]
    counter = {"data": 0, "frames": 0, "azimuths": 0}
    ds.data = _CountingArray(ds.data, counter, "data")
    ds.frame_numbers = _CountingArray(ds.frame_numbers, counter, "frames")
    ds.azimuth_angles = _CountingArray(ds.azimuth_angles, counter, "azimuths")

    window = DataAnalyzer()
    try:
        window.current_dataset = ds
        window.azimuth_range_data = [
            {"name": "R1", "lower": -95, "upper": -85},
            {"name": "R2", "lower": 85, "upper": 95},
        ]
        window.run_batch_analysis()
        assert window.batch_results, "run_batch_analysis produced no results"
        # One block + one frame + one azimuth read per peak — not once per measurement.
        assert counter["data"] == n_peaks, counter
        assert counter["frames"] == n_peaks, counter
        assert counter["azimuths"] == n_peaks, counter
    finally:
        window.close()
        window.deleteLater()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-o", "addopts="]))
