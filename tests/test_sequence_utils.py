# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for XRD.processing.sequence_utils
========================================
Tests for split_recipe_by_peaks() and combine_datasets().
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

# =============================================================================
# Mock Classes (avoid GSAS-II dependency)
# =============================================================================


@dataclass
class MockPeakParams:
    name: str
    miller_index: str
    position: float
    limits: tuple[float, float]


class MockStage:
    @property
    def name(self) -> str:
        return "IN"


@dataclass
class MockGSASParams:
    sample: str = "TestSample"
    setting: str = "Setting1"
    stage: Any = None
    home_dir: str = ""
    images_path: str = ""
    refs_path: str = None
    control_file: str = ""
    mask_file: str = ""
    exposure: float = 0.5
    active_peaks: list = None
    available_peaks: list = None
    azimuths: tuple = (-90, 90)
    frames: tuple = (0, 100)
    spacing: int = 5
    step: int = 1
    wavelength: float = 0.115079

    def __post_init__(self):
        if self.stage is None:
            self.stage = MockStage()
        if self.active_peaks is None:
            self.active_peaks = [
                MockPeakParams("Martensite", "211", 6.78, (6.5, 7.1)),
                MockPeakParams("Austenite", "200", 5.92, (5.7, 6.1)),
                MockPeakParams("Austenite", "220", 8.38, (8.1, 8.6)),
            ]
        if self.available_peaks is None:
            self.available_peaks = []

    def get_miller_indices(self) -> list[int]:
        return [int(p.miller_index) for p in self.active_peaks]

    def save_path(self, timestamp: str | None = None) -> str:
        return os.path.join(self.home_dir, "Processed", self.sample, "dataset.zarr")


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def multi_peak_recipe() -> dict:
    """Recipe with 3 active peaks."""
    return {
        "sample": "TestSample",
        "setting": "Setting1",
        "stage": "EX",
        "exposure": 0.5,
        "images_path": "C:/Data/raw-images",
        "control_file": "control.gpx",
        "mask_file": "mask.immask",
        "active_peaks": [
            {"name": "Martensite", "miller_index": "211", "position": 6.78, "limits": [6.5, 7.1]},
            {"name": "Austenite", "miller_index": "200", "position": 5.92, "limits": [5.7, 6.1]},
            {"name": "Austenite", "miller_index": "220", "position": 8.38, "limits": [8.1, 8.6]},
        ],
        "AVAILABLE_PEAKS": [
            {"name": "Background", "miller_index": "100", "position": 4.0, "limits": [3.8, 4.2]},
        ],
        "az_start": -90,
        "az_end": 90,
        "frame_start": 0,
        "frame_end": 100,
        "spacing": 5,
        "step": 1,
        "detector_params": {
            "pixel_size": [172.0, 172.0],
            "wavelength": 0.115079,
            "detector_size": [1475, 1679],
        },
    }


@pytest.fixture
def single_peak_recipe() -> dict:
    """Recipe with 1 active peak."""
    return {
        "sample": "TestSample",
        "setting": "Setting1",
        "stage": "EX",
        "exposure": 0.5,
        "images_path": "C:/Data/raw-images",
        "control_file": "control.gpx",
        "mask_file": "mask.immask",
        "active_peaks": [
            {"name": "Martensite", "miller_index": "211", "position": 6.78, "limits": [6.5, 7.1]},
        ],
        "az_start": -90,
        "az_end": 90,
        "frame_start": 0,
        "frame_end": 100,
        "spacing": 5,
        "step": 1,
    }


def _make_dataset(n_peaks, n_frames, n_azimuths, measurement_cols, params):
    """Helper to create an XRDDataset with random data."""
    from XRD.core.gsas_processing import XRDDataset

    ds = XRDDataset(
        n_peaks=n_peaks,
        n_frames=n_frames,
        n_azimuths=n_azimuths,
        measurement_cols=measurement_cols,
        params=params,
    )
    # Fill with identifiable data
    ds._numpy_data[:] = np.random.rand(*ds._numpy_data.shape).astype(np.float32)
    ds._numpy_frame_numbers[:] = np.arange(n_frames, dtype=np.int32)
    ds._numpy_azimuth_angles[:] = np.linspace(-90, 85, n_azimuths, dtype=np.float32)
    ds.peak_miller_indices[:] = [int(p.miller_index) for p in params.active_peaks]
    return ds


# =============================================================================
# Tests: split_recipe_by_peaks
# =============================================================================


class TestSplitRecipeByPeaks:
    def test_single_peak_noop(self, single_peak_recipe):
        from XRD.processing.sequence_utils import split_recipe_by_peaks

        result = split_recipe_by_peaks(single_peak_recipe)
        assert len(result) == 1
        assert result[0] is single_peak_recipe  # same object, not a copy

    def test_empty_peaks_noop(self):
        from XRD.processing.sequence_utils import split_recipe_by_peaks

        recipe = {"sample": "Test", "active_peaks": []}
        result = split_recipe_by_peaks(recipe)
        assert len(result) == 1
        assert result[0] is recipe

    def test_multi_peak_splits(self, multi_peak_recipe):
        from XRD.processing.sequence_utils import split_recipe_by_peaks

        result = split_recipe_by_peaks(multi_peak_recipe)
        assert len(result) == 3

        # Each sub-recipe has exactly one active peak
        for i, sub in enumerate(result):
            assert len(sub["active_peaks"]) == 1
            assert sub["active_peaks"][0] == multi_peak_recipe["active_peaks"][i]

    def test_preserves_available_peaks(self, multi_peak_recipe):
        from XRD.processing.sequence_utils import split_recipe_by_peaks

        result = split_recipe_by_peaks(multi_peak_recipe)
        for sub in result:
            assert "AVAILABLE_PEAKS" in sub
            assert len(sub["AVAILABLE_PEAKS"]) == 1
            assert sub["AVAILABLE_PEAKS"][0]["name"] == "Background"

    def test_preserves_other_fields(self, multi_peak_recipe):
        from XRD.processing.sequence_utils import split_recipe_by_peaks

        result = split_recipe_by_peaks(multi_peak_recipe)
        for sub in result:
            assert sub["sample"] == "TestSample"
            assert sub["setting"] == "Setting1"
            assert sub["spacing"] == 5

    def test_deep_copies_are_independent(self, multi_peak_recipe):
        from XRD.processing.sequence_utils import split_recipe_by_peaks

        result = split_recipe_by_peaks(multi_peak_recipe)

        # Mutate first sub-recipe
        result[0]["sample"] = "MUTATED"
        result[0]["active_peaks"][0]["name"] = "MUTATED"

        # Other sub-recipes should be unaffected
        assert result[1]["sample"] == "TestSample"
        assert result[2]["sample"] == "TestSample"

        # Original recipe should also be unaffected
        assert multi_peak_recipe["sample"] == "TestSample"
        assert multi_peak_recipe["active_peaks"][0]["name"] == "Martensite"


# =============================================================================
# Tests: combine_datasets
# =============================================================================


class TestCombineDatasets:
    def test_empty_raises(self):
        from XRD.processing.sequence_utils import combine_datasets

        params = MockGSASParams()
        with pytest.raises(ValueError, match="No datasets"):
            combine_datasets([], params)

    def test_single_dataset_noop(self, tmp_path):
        from XRD.processing.sequence_utils import combine_datasets

        params = MockGSASParams(
            home_dir=str(tmp_path),
            active_peaks=[MockPeakParams("M", "211", 6.78, (6.5, 7.1))],
        )
        ds = _make_dataset(1, 10, 36, ["pos", "area", "d"], params)
        result = combine_datasets([ds], params)
        assert result is ds  # same object

    def test_combines_correct_shape(self, tmp_path):
        from XRD.processing.sequence_utils import combine_datasets

        n_frames, n_azimuths = 10, 36
        cols = ["pos", "area", "d"]

        datasets = []
        for _i, peak in enumerate(
            [
                MockPeakParams("M", "211", 6.78, (6.5, 7.1)),
                MockPeakParams("A", "200", 5.92, (5.7, 6.1)),
                MockPeakParams("A", "220", 8.38, (8.1, 8.6)),
            ]
        ):
            p = MockGSASParams(home_dir=str(tmp_path), active_peaks=[peak])
            ds = _make_dataset(1, n_frames, n_azimuths, cols, p)
            datasets.append(ds)

        combined_params = MockGSASParams(home_dir=str(tmp_path))
        combined = combine_datasets(datasets, combined_params)

        assert combined.data.shape == (3, n_frames, n_azimuths, len(cols))
        assert combined.n_peaks == 3

    def test_combines_data_correctly(self, tmp_path):
        from XRD.processing.sequence_utils import combine_datasets

        n_frames, n_azimuths = 5, 4
        cols = ["pos", "area"]

        datasets = []
        for i, peak in enumerate(
            [
                MockPeakParams("M", "211", 6.78, (6.5, 7.1)),
                MockPeakParams("A", "200", 5.92, (5.7, 6.1)),
            ]
        ):
            p = MockGSASParams(home_dir=str(tmp_path), active_peaks=[peak])
            ds = _make_dataset(1, n_frames, n_azimuths, cols, p)
            # Set identifiable data
            ds._numpy_data[0, :, :, :] = float(i + 1)
            datasets.append(ds)

        combined_params = MockGSASParams(
            home_dir=str(tmp_path),
            active_peaks=[
                MockPeakParams("M", "211", 6.78, (6.5, 7.1)),
                MockPeakParams("A", "200", 5.92, (5.7, 6.1)),
            ],
        )
        combined = combine_datasets(datasets, combined_params)

        data = combined.data.compute()
        assert np.allclose(data[0], 1.0)
        assert np.allclose(data[1], 2.0)

    def test_validates_frame_mismatch(self, tmp_path):
        from XRD.processing.sequence_utils import combine_datasets

        cols = ["pos", "area"]
        p1 = MockGSASParams(
            home_dir=str(tmp_path), active_peaks=[MockPeakParams("M", "211", 6.78, (6.5, 7.1))]
        )
        p2 = MockGSASParams(
            home_dir=str(tmp_path), active_peaks=[MockPeakParams("A", "200", 5.92, (5.7, 6.1))]
        )

        ds1 = _make_dataset(1, 10, 36, cols, p1)
        ds2 = _make_dataset(1, 20, 36, cols, p2)  # different n_frames

        combined_params = MockGSASParams(home_dir=str(tmp_path))
        with pytest.raises(ValueError, match="frames"):
            combine_datasets([ds1, ds2], combined_params)

    def test_validates_azimuth_mismatch(self, tmp_path):
        from XRD.processing.sequence_utils import combine_datasets

        cols = ["pos", "area"]
        p1 = MockGSASParams(
            home_dir=str(tmp_path), active_peaks=[MockPeakParams("M", "211", 6.78, (6.5, 7.1))]
        )
        p2 = MockGSASParams(
            home_dir=str(tmp_path), active_peaks=[MockPeakParams("A", "200", 5.92, (5.7, 6.1))]
        )

        ds1 = _make_dataset(1, 10, 36, cols, p1)
        ds2 = _make_dataset(1, 10, 72, cols, p2)  # different n_azimuths

        combined_params = MockGSASParams(home_dir=str(tmp_path))
        with pytest.raises(ValueError, match="azimuths"):
            combine_datasets([ds1, ds2], combined_params)

    def test_validates_column_mismatch(self, tmp_path):
        from XRD.processing.sequence_utils import combine_datasets

        p1 = MockGSASParams(
            home_dir=str(tmp_path), active_peaks=[MockPeakParams("M", "211", 6.78, (6.5, 7.1))]
        )
        p2 = MockGSASParams(
            home_dir=str(tmp_path), active_peaks=[MockPeakParams("A", "200", 5.92, (5.7, 6.1))]
        )

        ds1 = _make_dataset(1, 10, 36, ["pos", "area"], p1)
        ds2 = _make_dataset(1, 10, 36, ["pos", "d"], p2)  # different columns

        combined_params = MockGSASParams(home_dir=str(tmp_path))
        with pytest.raises(ValueError, match="measurement columns"):
            combine_datasets([ds1, ds2], combined_params)

    def test_sets_miller_indices(self, tmp_path):
        from XRD.processing.sequence_utils import combine_datasets

        cols = ["pos", "area"]
        datasets = []
        for peak in [
            MockPeakParams("M", "211", 6.78, (6.5, 7.1)),
            MockPeakParams("A", "200", 5.92, (5.7, 6.1)),
        ]:
            p = MockGSASParams(home_dir=str(tmp_path), active_peaks=[peak])
            datasets.append(_make_dataset(1, 5, 4, cols, p))

        combined_params = MockGSASParams(
            home_dir=str(tmp_path),
            active_peaks=[
                MockPeakParams("M", "211", 6.78, (6.5, 7.1)),
                MockPeakParams("A", "200", 5.92, (5.7, 6.1)),
            ],
        )
        combined = combine_datasets(datasets, combined_params)
        assert list(combined.peak_miller_indices) == [211, 200]

    def test_combines_reference_values(self, tmp_path):
        from XRD.processing.sequence_utils import combine_datasets

        n_azimuths = 4
        cols = ["pos", "area"]
        datasets = []
        for i, peak in enumerate(
            [
                MockPeakParams("M", "211", 6.78, (6.5, 7.1)),
                MockPeakParams("A", "200", 5.92, (5.7, 6.1)),
            ]
        ):
            p = MockGSASParams(home_dir=str(tmp_path), active_peaks=[peak])
            ds = _make_dataset(1, 5, n_azimuths, cols, p)
            ds.reference_values = {
                "d": np.full((1, n_azimuths), float(i + 1)),
                "area": np.full((1, n_azimuths), float(i + 10)),
            }
            datasets.append(ds)

        combined_params = MockGSASParams(
            home_dir=str(tmp_path),
            active_peaks=[
                MockPeakParams("M", "211", 6.78, (6.5, 7.1)),
                MockPeakParams("A", "200", 5.92, (5.7, 6.1)),
            ],
        )
        combined = combine_datasets(datasets, combined_params)

        assert combined.reference_values is not None
        assert combined.reference_values["d"].shape == (2, n_azimuths)
        assert np.allclose(combined.reference_values["d"][0], 1.0)
        assert np.allclose(combined.reference_values["d"][1], 2.0)

    def test_no_reference_values(self, tmp_path):
        from XRD.processing.sequence_utils import combine_datasets

        cols = ["pos", "area"]
        datasets = []
        for peak in [
            MockPeakParams("M", "211", 6.78, (6.5, 7.1)),
            MockPeakParams("A", "200", 5.92, (5.7, 6.1)),
        ]:
            p = MockGSASParams(home_dir=str(tmp_path), active_peaks=[peak])
            datasets.append(_make_dataset(1, 5, 4, cols, p))

        combined_params = MockGSASParams(
            home_dir=str(tmp_path),
            active_peaks=[
                MockPeakParams("M", "211", 6.78, (6.5, 7.1)),
                MockPeakParams("A", "200", 5.92, (5.7, 6.1)),
            ],
        )
        combined = combine_datasets(datasets, combined_params)
        assert combined.reference_values is None

    def test_unions_failed_frames(self, tmp_path):
        from XRD.processing.sequence_utils import combine_datasets

        cols = ["pos", "area"]
        datasets = []
        for i, peak in enumerate(
            [
                MockPeakParams("M", "211", 6.78, (6.5, 7.1)),
                MockPeakParams("A", "200", 5.92, (5.7, 6.1)),
            ]
        ):
            p = MockGSASParams(home_dir=str(tmp_path), active_peaks=[peak])
            ds = _make_dataset(1, 5, 4, cols, p)
            ds.failed_frames = [i, i + 2]
            datasets.append(ds)

        combined_params = MockGSASParams(
            home_dir=str(tmp_path),
            active_peaks=[
                MockPeakParams("M", "211", 6.78, (6.5, 7.1)),
                MockPeakParams("A", "200", 5.92, (5.7, 6.1)),
            ],
        )
        combined = combine_datasets(datasets, combined_params)
        assert combined.failed_frames == [0, 1, 2, 3]

    def test_combines_finalized_datasets(self, tmp_path):
        """Combine datasets that have already been finalized (dask arrays)."""
        from XRD.processing.sequence_utils import combine_datasets

        cols = ["pos", "area"]
        datasets = []
        for i, peak in enumerate(
            [
                MockPeakParams("M", "211", 6.78, (6.5, 7.1)),
                MockPeakParams("A", "200", 5.92, (5.7, 6.1)),
            ]
        ):
            p = MockGSASParams(home_dir=str(tmp_path), active_peaks=[peak])
            ds = _make_dataset(1, 5, 4, cols, p)
            ds._numpy_data[0, :, :, :] = float(i + 1)
            ds.finalize()  # Convert to dask
            assert not ds._construction_mode
            datasets.append(ds)

        combined_params = MockGSASParams(
            home_dir=str(tmp_path),
            active_peaks=[
                MockPeakParams("M", "211", 6.78, (6.5, 7.1)),
                MockPeakParams("A", "200", 5.92, (5.7, 6.1)),
            ],
        )
        combined = combine_datasets(datasets, combined_params)

        data = combined.data.compute()
        assert data.shape == (2, 5, 4, 2)
        assert np.allclose(data[0], 1.0)
        assert np.allclose(data[1], 2.0)

    def test_takes_powder_from_first(self, tmp_path):
        from XRD.processing.sequence_utils import combine_datasets

        cols = ["pos", "area"]
        datasets = []
        for i, peak in enumerate(
            [
                MockPeakParams("M", "211", 6.78, (6.5, 7.1)),
                MockPeakParams("A", "200", 5.92, (5.7, 6.1)),
            ]
        ):
            p = MockGSASParams(home_dir=str(tmp_path), active_peaks=[peak])
            ds = _make_dataset(1, 5, 4, cols, p)
            ds.two_theta = np.linspace(0, 10, 100) * (i + 1)
            datasets.append(ds)

        combined_params = MockGSASParams(
            home_dir=str(tmp_path),
            active_peaks=[
                MockPeakParams("M", "211", 6.78, (6.5, 7.1)),
                MockPeakParams("A", "200", 5.92, (5.7, 6.1)),
            ],
        )
        combined = combine_datasets(datasets, combined_params)
        # Should take two_theta from the first dataset (multiplier 1)
        assert np.allclose(combined.two_theta, np.linspace(0, 10, 100))
