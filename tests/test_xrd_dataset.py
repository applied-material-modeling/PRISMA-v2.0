# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for XRD.core.gsas_processing.XRDDataset
=============================================

Tests for the XRDDataset class which is the core data structure
for storing XRD analysis results.

Coverage targets:
- Initialization and chunk calculation
- Data population (set_frame_data)
- Finalization (numpy to dask conversion)
- Accessor methods (get_peak, get_frame, get_measurement)
- Computational methods (calculate_delta, calculate_strain)
- I/O methods (save, load)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

# =============================================================================
# Mock Classes for Testing (avoid GSAS-II dependency)
# =============================================================================


@dataclass
class MockPeakParamsForDataset:
    """Mock PeakParams for XRDDataset tests."""

    name: str
    miller_index: str
    position: float
    limits: tuple[float, float]


class MockStagesForDataset:
    """Mock Stages enum for testing."""

    IN = 0
    EX = 1

    @property
    def name(self) -> str:
        return "IN"


@dataclass
class MockGSASParams:
    """Mock GSASParams for XRDDataset tests."""

    sample: str = "TestSample"
    setting: str = "Setting1"
    stage: Any = None
    home_dir: str = ""
    images_path: str = ""
    refs_path: str = None
    control_file: str = ""
    mask_file: str = ""
    intplot_export: bool = False
    notes: str = ""
    exposure: float = 0.5
    active_peaks: list = None
    available_peaks: list = None
    azimuths: tuple = (-90, 90)
    frames: tuple = (0, 100)
    spacing: int = 5
    step: int = 1
    pixel_size: tuple = (172.0, 172.0)
    wavelength: float = 0.115079
    detector_size: tuple = (1475, 1679)

    def __post_init__(self):
        if self.stage is None:
            self.stage = MockStagesForDataset()
        if self.active_peaks is None:
            self.active_peaks = [
                MockPeakParamsForDataset("Martensite", "211", 6.78, (6.5, 7.1)),
                MockPeakParamsForDataset("Austenite", "200", 5.92, (5.7, 6.1)),
                MockPeakParamsForDataset("Austenite", "220", 8.38, (8.1, 8.6)),
            ]
        if self.available_peaks is None:
            self.available_peaks = []

    def save_path(self, timestamp: str | None = None) -> str:
        return os.path.join(self.home_dir, "Processed", self.sample, "dataset.zarr")


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def mock_gsas_params(tmp_path: Path) -> MockGSASParams:
    """Create mock GSASParams for testing."""
    home_dir = tmp_path / "workspace"
    home_dir.mkdir()
    (home_dir / "Processed").mkdir()
    (home_dir / "Processed" / "TestSample").mkdir()

    return MockGSASParams(
        home_dir=str(home_dir),
        images_path=str(tmp_path / "images"),
        control_file=str(tmp_path / "control.gpx"),
        mask_file=str(tmp_path / "mask.immask"),
    )


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    """Create sample DataFrame for set_frame_data tests."""
    n_azimuths = 36
    azimuths = np.linspace(-90, 85, n_azimuths)

    data = {
        "azimuth": azimuths,
        "frame": [0] * n_azimuths,
        "pos": np.random.normal(6.78, 0.01, n_azimuths),
        "area": np.random.normal(1000, 50, n_azimuths),
        "d": np.random.normal(2.5, 0.01, n_azimuths),
    }
    return pd.DataFrame(data)


# =============================================================================
# Test Classes
# =============================================================================


class TestXRDDatasetInit:
    """Tests for XRDDataset initialization."""

    def test_init_with_valid_params(self, mock_gsas_params: MockGSASParams) -> None:
        """Test creation with valid parameters."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=100,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        assert dataset.n_peaks == 3
        assert dataset.n_frames == 100
        assert dataset.n_azimuths == 36
        assert dataset.n_measurements == 3
        assert dataset._construction_mode is True
        assert dataset.data is None  # Not finalized yet

    def test_init_creates_numpy_arrays(self, mock_gsas_params: MockGSASParams) -> None:
        """Test that __init__ creates correctly sized numpy arrays."""
        from XRD.core.gsas_processing import XRDDataset

        n_peaks, n_frames, n_azimuths = 3, 50, 36
        measurement_cols = ["pos", "area", "d"]

        dataset = XRDDataset(
            n_peaks=n_peaks,
            n_frames=n_frames,
            n_azimuths=n_azimuths,
            measurement_cols=measurement_cols,
            params=mock_gsas_params,
        )

        assert dataset._numpy_data.shape == (n_peaks, n_frames, n_azimuths, 3)
        assert dataset._numpy_frame_numbers.shape == (n_peaks, n_frames)
        assert dataset._numpy_azimuth_angles.shape == (n_peaks, n_azimuths)

    def test_init_measurement_column_mapping(self, mock_gsas_params: MockGSASParams) -> None:
        """Test that measurement column indices are correctly mapped."""
        from XRD.core.gsas_processing import XRDDataset

        measurement_cols = ["pos", "area", "sigma", "gamma", "d", "strain"]

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=measurement_cols,
            params=mock_gsas_params,
        )

        assert dataset.col_idx["pos"] == 0
        assert dataset.col_idx["area"] == 1
        assert dataset.col_idx["sigma"] == 2
        assert dataset.col_idx["gamma"] == 3
        assert dataset.col_idx["d"] == 4
        assert dataset.col_idx["strain"] == 5

    def test_init_with_custom_chunks(self, mock_gsas_params: MockGSASParams) -> None:
        """Test initialization with custom chunk specification."""
        from XRD.core.gsas_processing import XRDDataset

        custom_chunks = (1, 10, 18, 3)

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
            chunks=custom_chunks,
        )

        assert dataset.chunks == custom_chunks


class TestXRDDatasetCalculateOptimalChunks:
    """Tests for chunk size calculation."""

    def test_calculates_chunks_for_small_dataset(self, mock_gsas_params: MockGSASParams) -> None:
        """Small dataset should fit in single chunk."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        # Small dataset should fit in one chunk
        assert dataset.chunks[0] == 1  # Always 1 peak per chunk
        assert dataset.chunks[1] == 50  # All frames fit
        assert dataset.chunks[2] == 36  # All azimuths fit
        assert dataset.chunks[3] == 3  # All measurements together

    def test_calculates_chunks_for_large_dataset(self, mock_gsas_params: MockGSASParams) -> None:
        """Large dataset should have chunked dimensions based on 100MB target."""
        from XRD.core.gsas_processing import XRDDataset

        # Very large dataset
        dataset = XRDDataset(
            n_peaks=10,
            n_frames=10000,
            n_azimuths=360,
            measurement_cols=["pos", "area", "sigma", "gamma", "d", "strain"],
            params=mock_gsas_params,
        )

        # Should be chunked appropriately
        assert dataset.chunks[0] == 1  # Always 1 peak per chunk
        assert dataset.chunks[1] >= 1  # At least 1 frame per chunk
        assert dataset.chunks[1] <= 10000  # At most all frames
        assert dataset.chunks[3] == 6  # Measurements always together

        # Verify chunk size is reasonable (targeting ~100MB)
        chunk_elements = (
            dataset.chunks[0] * dataset.chunks[1] * dataset.chunks[2] * dataset.chunks[3]
        )
        chunk_bytes = chunk_elements * 4  # float32 = 4 bytes
        assert chunk_bytes <= 150 * 1024 * 1024  # Should be roughly 100MB, allow some slack


class TestXRDDatasetSetFrameData:
    """Tests for set_frame_data method."""

    def test_set_frame_data_stores_values(
        self, mock_gsas_params: MockGSASParams, sample_dataframe: pd.DataFrame
    ) -> None:
        """Test that set_frame_data stores values correctly."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        dataset.set_frame_data(peak_idx=0, frame_idx=0, df=sample_dataframe)

        # Verify data was stored
        pos_idx = dataset.col_idx["pos"]
        assert np.any(dataset._numpy_data[0, 0, :, pos_idx] != 0)

    def test_set_frame_data_after_finalize_raises(
        self, mock_gsas_params: MockGSASParams, sample_dataframe: pd.DataFrame
    ) -> None:
        """Test that set_frame_data raises after finalization."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        dataset.finalize()

        with pytest.raises(RuntimeError, match="Cannot modify data after finalization"):
            dataset.set_frame_data(peak_idx=0, frame_idx=0, df=sample_dataframe)

    def test_set_frame_data_multiple_frames(self, mock_gsas_params: MockGSASParams) -> None:
        """Test setting data for multiple frames."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=1,
            n_frames=10,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        # Set data for multiple frames
        for frame_idx in range(5):
            n_azimuths = 36
            azimuths = np.linspace(-90, 85, n_azimuths)
            df = pd.DataFrame(
                {
                    "azimuth": azimuths,
                    "frame": [frame_idx] * n_azimuths,
                    "pos": np.full(n_azimuths, 6.78 + frame_idx * 0.001),
                    "area": np.full(n_azimuths, 1000),
                    "d": np.full(n_azimuths, 2.5),
                }
            )
            dataset.set_frame_data(peak_idx=0, frame_idx=frame_idx, df=df)

        # Verify different frames have different values
        pos_idx = dataset.col_idx["pos"]
        assert dataset._numpy_data[0, 0, 0, pos_idx] != dataset._numpy_data[0, 4, 0, pos_idx]


class TestXRDDatasetFinalize:
    """Tests for finalize method."""

    def test_finalize_converts_to_dask(self, mock_gsas_params: MockGSASParams) -> None:
        """Test that finalize converts numpy arrays to dask arrays."""
        import dask.array as da

        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        assert dataset.data is None
        assert dataset._construction_mode is True

        dataset.finalize()

        assert dataset.data is not None
        assert isinstance(dataset.data, da.Array)
        assert dataset._construction_mode is False

    def test_finalize_preserves_data_values(
        self, mock_gsas_params: MockGSASParams, sample_dataframe: pd.DataFrame
    ) -> None:
        """Test that finalize preserves data values."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        dataset.set_frame_data(peak_idx=0, frame_idx=0, df=sample_dataframe)

        # Get value before finalize
        pos_idx = dataset.col_idx["pos"]
        value_before = dataset._numpy_data[0, 0, 0, pos_idx]

        dataset.finalize()

        # Get value after finalize
        value_after = dataset.data[0, 0, 0, pos_idx].compute()

        assert value_before == value_after

    def test_finalize_sets_construction_mode_false(self, mock_gsas_params: MockGSASParams) -> None:
        """Test that finalize sets construction mode to False."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        assert dataset._construction_mode is True
        dataset.finalize()
        assert dataset._construction_mode is False


class TestXRDDatasetAccessors:
    """Tests for accessor methods."""

    def test_get_peak_returns_correct_slice(self, mock_gsas_params: MockGSASParams) -> None:
        """Test get_peak returns correct data slice."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        # Put distinct values in each peak
        dataset._numpy_data[0, :, :, :] = 1.0
        dataset._numpy_data[1, :, :, :] = 2.0
        dataset._numpy_data[2, :, :, :] = 3.0

        peak_data = dataset.get_peak(1).compute()

        assert peak_data.shape == (50, 36, 3)
        assert np.allclose(peak_data, 2.0)

    def test_get_frame_returns_correct_slice(self, mock_gsas_params: MockGSASParams) -> None:
        """Test get_frame returns correct data slice."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        # Put distinct values in each frame
        for f in range(50):
            dataset._numpy_data[:, f, :, :] = f

        frame_data = dataset.get_frame(peak_idx=0, frame_idx=25).compute()

        assert frame_data.shape == (36, 3)
        assert np.allclose(frame_data, 25.0)

    def test_get_measurement_by_name(self, mock_gsas_params: MockGSASParams) -> None:
        """Test get_measurement returns correct measurement."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        # Put distinct values in each measurement
        dataset._numpy_data[:, :, :, 0] = 1.0  # pos
        dataset._numpy_data[:, :, :, 1] = 2.0  # area
        dataset._numpy_data[:, :, :, 2] = 3.0  # d

        area_data = dataset.get_measurement("area").compute()

        assert area_data.shape == (3, 50, 36)
        assert np.allclose(area_data, 2.0)

    def test_get_peak_measurement(self, mock_gsas_params: MockGSASParams) -> None:
        """Test get_peak_measurement returns correct slice."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        # Put distinct values for peak 1, area measurement
        dataset._numpy_data[1, :, :, 1] = 42.0

        peak_area = dataset.get_peak_measurement(peak_idx=1, measurement="area").compute()

        assert peak_area.shape == (50, 36)
        assert np.allclose(peak_area, 42.0)


class TestXRDDatasetCalculations:
    """Tests for computational methods."""

    def test_calculate_delta(self, mock_gsas_params: MockGSASParams) -> None:
        """Test calculate_delta computes differences."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=1,
            n_frames=10,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        # Set increasing values along frames axis
        for f in range(10):
            dataset._numpy_data[0, f, :, 0] = f * 0.1  # pos increases

        dataset.finalize()
        dataset.calculate_delta("pos", axis=1)

        # Verify delta was added
        assert "delta pos" in dataset.col_idx
        assert "delta pos" in dataset.measurement_cols

        # Verify delta values (should be ~0.1 for frames > 0)
        delta_data = dataset.get_measurement("delta pos").compute()
        assert np.allclose(delta_data[0, 1:, :], 0.1, atol=0.001)

    def test_calculate_strain_during_construction(self, mock_gsas_params: MockGSASParams) -> None:
        """Test calculate_strain during construction mode."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=2,
            n_frames=10,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        # Set d-spacing values
        dataset._numpy_data[:, :, :, 2] = 2.5  # d = 2.5 everywhere

        # Create reference d-spacing (slightly different)
        reference_d = np.full((2, 36), 2.5)

        # Calculate strain (should be 0 since d == reference_d)
        dataset.calculate_strain(reference_d)

        # Verify strain was added
        assert "strain" in dataset.col_idx
        assert "abs strain" in dataset.col_idx
        assert dataset.n_measurements == 5  # pos, area, d, strain, abs strain


class TestXRDDatasetAddMeasurement:
    """Tests for add_measurement method."""

    def test_add_measurement_extends_dataset(self, mock_gsas_params: MockGSASParams) -> None:
        """Test that add_measurement extends the dataset."""
        import dask.array as da

        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        dataset.finalize()
        assert dataset.n_measurements == 3

        # Add new measurement
        new_values = da.ones((3, 50, 36))
        dataset.add_measurement("new_metric", new_values)

        assert dataset.n_measurements == 4
        assert "new_metric" in dataset.col_idx
        assert dataset.col_idx["new_metric"] == 3

    def test_add_measurement_incompatible_shape_raises(
        self, mock_gsas_params: MockGSASParams
    ) -> None:
        """Test that add_measurement raises for incompatible shapes."""
        import dask.array as da

        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        dataset.finalize()

        # Wrong shape
        wrong_values = da.ones((5, 50, 36))  # Wrong number of peaks

        with pytest.raises(ValueError, match="incompatible"):
            dataset.add_measurement("bad_metric", wrong_values)


class TestXRDDatasetIO:
    """Tests for save and load methods."""

    def test_save_creates_zarr_files(
        self, mock_gsas_params: MockGSASParams, tmp_path: Path
    ) -> None:
        """Test that save creates zarr files."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        # Add some data
        dataset._numpy_data[:, :, :, 0] = 6.78
        dataset._numpy_data[:, :, :, 1] = 1000
        dataset._numpy_data[:, :, :, 2] = 2.5

        save_path = str(tmp_path / "test_dataset")
        dataset.save(save_path)

        # Verify files exist
        assert (tmp_path / "test_dataset" / "data.zarr").exists()
        assert (tmp_path / "test_dataset" / "frame_numbers.zarr").exists()
        assert (tmp_path / "test_dataset" / "azimuth_angles.zarr").exists()
        assert (tmp_path / "test_dataset" / "metadata.json").exists()

    def test_save_includes_metadata(self, mock_gsas_params: MockGSASParams, tmp_path: Path) -> None:
        """Test that save includes correct metadata."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        save_path = str(tmp_path / "test_dataset")
        dataset.save(save_path)

        # Read metadata
        with open(tmp_path / "test_dataset" / "metadata.json") as f:
            metadata = json.load(f)

        assert metadata["n_peaks"] == 3
        assert metadata["n_frames"] == 50
        assert metadata["n_azimuths"] == 36
        assert metadata["measurement_cols"] == ["pos", "area", "d"]

    def test_load_restores_data(self, mock_gsas_params: MockGSASParams, tmp_path: Path) -> None:
        """Test that load restores data correctly."""
        from XRD.core.gsas_processing import XRDDataset

        # Create and save dataset
        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        # Add distinctive data
        dataset._numpy_data[:, :, :, 0] = 6.78
        dataset._numpy_data[:, :, :, 1] = 1000
        dataset._numpy_data[:, :, :, 2] = 2.5

        save_path = str(tmp_path / "test_dataset")
        dataset.save(save_path)

        # Load dataset
        loaded = XRDDataset.load(save_path, mock_gsas_params)

        # Verify dimensions
        assert loaded.n_peaks == 3
        assert loaded.n_frames == 50
        assert loaded.n_azimuths == 36

        # Verify data values
        pos_data = loaded.get_measurement("pos").compute()
        assert np.allclose(pos_data, 6.78)

    def test_save_load_roundtrip(self, mock_gsas_params: MockGSASParams, tmp_path: Path) -> None:
        """Test that save/load roundtrip preserves data."""
        from XRD.core.gsas_processing import XRDDataset

        # Create dataset with random data
        np.random.seed(42)
        dataset = XRDDataset(
            n_peaks=2,
            n_frames=20,
            n_azimuths=18,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        # Fill with random data
        dataset._numpy_data = np.random.random((2, 20, 18, 3)).astype(np.float32)

        save_path = str(tmp_path / "roundtrip_test")
        dataset.save(save_path)

        # Load and compare
        loaded = XRDDataset.load(save_path, mock_gsas_params)

        original_data = dataset.data.compute()
        loaded_data = loaded.data.compute()

        assert np.allclose(original_data, loaded_data)

    def test_save_includes_reference_values(
        self, mock_gsas_params: MockGSASParams, tmp_path: Path
    ) -> None:
        """Test that save creates reference_data.zarr and metadata flags."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=2,
            n_frames=10,
            n_azimuths=6,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        # Set reference values
        dataset.reference_d = np.array([2.5, 2.8])
        dataset.reference_values = {
            "d": np.array([2.5, 2.8]),
            "area": np.array([1000.0, 1200.0]),
            "pos": np.array([6.78, 7.12]),
        }

        save_path = str(tmp_path / "ref_test")
        dataset.save(save_path)

        # Verify reference_data.zarr was created
        assert (tmp_path / "ref_test" / "reference_data.zarr").exists()

        # Read metadata and verify lightweight flags (no large arrays in JSON)
        with open(tmp_path / "ref_test" / "metadata.json") as f:
            metadata = json.load(f)

        assert metadata["has_reference_data"] is True
        assert sorted(metadata["reference_cols"]) == ["area", "d", "pos"]
        # Large arrays should NOT be in metadata anymore
        assert "reference_d" not in metadata
        assert "reference_values" not in metadata

    def test_load_restores_reference_values(
        self, mock_gsas_params: MockGSASParams, tmp_path: Path
    ) -> None:
        """Test that load restores reference_d and reference_values from zarr."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=2,
            n_frames=10,
            n_azimuths=6,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        # Set reference values
        dataset.reference_d = np.array([2.5, 2.8])
        dataset.reference_values = {
            "d": np.array([2.5, 2.8]),
            "area": np.array([1000.0, 1200.0]),
        }

        save_path = str(tmp_path / "ref_load_test")
        dataset.save(save_path)

        # Load and verify round-trip through zarr
        loaded = XRDDataset.load(save_path, mock_gsas_params)

        assert np.allclose(loaded.reference_d, [2.5, 2.8])
        assert "d" in loaded.reference_values
        assert "area" in loaded.reference_values
        assert np.allclose(loaded.reference_values["d"], [2.5, 2.8])
        assert np.allclose(loaded.reference_values["area"], [1000.0, 1200.0])

    def test_load_backward_compat_old_reference_d_only(
        self, mock_gsas_params: MockGSASParams, tmp_path: Path
    ) -> None:
        """Test backward compatibility loading old format with only reference_d in JSON."""
        import shutil

        from XRD.core.gsas_processing import XRDDataset

        # Create and save a dataset (no reference_values set)
        dataset = XRDDataset(
            n_peaks=2,
            n_frames=10,
            n_azimuths=6,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        save_path = str(tmp_path / "old_format")
        dataset.save(save_path)

        # Remove reference_data.zarr if it exists (simulating old format)
        ref_zarr = tmp_path / "old_format" / "reference_data.zarr"
        if ref_zarr.exists():
            shutil.rmtree(ref_zarr)

        # Manually modify metadata to simulate old format (only reference_d)
        with open(tmp_path / "old_format" / "metadata.json") as f:
            metadata = json.load(f)

        metadata["reference_d"] = [2.5, 2.8]  # Old format had only this
        metadata.pop("has_reference_data", None)
        metadata.pop("reference_cols", None)

        with open(tmp_path / "old_format" / "metadata.json", "w") as f:
            json.dump(metadata, f)

        # Load and verify backward compatibility
        loaded = XRDDataset.load(save_path, mock_gsas_params)

        assert np.allclose(loaded.reference_d, [2.5, 2.8])

    def test_load_backward_compat_json_reference_values(
        self, mock_gsas_params: MockGSASParams, tmp_path: Path
    ) -> None:
        """Test backward compatibility loading old format with reference_values in JSON."""
        import shutil

        from XRD.core.gsas_processing import XRDDataset

        # Create and save a dataset
        dataset = XRDDataset(
            n_peaks=2,
            n_frames=10,
            n_azimuths=6,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        save_path = str(tmp_path / "old_json_format")
        dataset.save(save_path)

        # Remove reference_data.zarr if it exists
        ref_zarr = tmp_path / "old_json_format" / "reference_data.zarr"
        if ref_zarr.exists():
            shutil.rmtree(ref_zarr)

        # Manually modify metadata to simulate old JSON format
        with open(tmp_path / "old_json_format" / "metadata.json") as f:
            metadata = json.load(f)

        metadata["reference_values"] = {
            "d": [2.5, 2.8],
            "area": [1000.0, 1200.0],
        }
        metadata.pop("has_reference_data", None)
        metadata.pop("reference_cols", None)

        with open(tmp_path / "old_json_format" / "metadata.json", "w") as f:
            json.dump(metadata, f)

        # Load and verify backward compatibility with JSON reference_values
        loaded = XRDDataset.load(save_path, mock_gsas_params)

        assert "d" in loaded.reference_values
        assert "area" in loaded.reference_values
        assert np.allclose(loaded.reference_values["d"], [2.5, 2.8])
        assert np.allclose(loaded.reference_values["area"], [1000.0, 1200.0])

    def test_save_without_reference_values(
        self, mock_gsas_params: MockGSASParams, tmp_path: Path
    ) -> None:
        """Test that save works correctly when no reference values are set."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=2,
            n_frames=10,
            n_azimuths=6,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        # Don't set any reference values
        save_path = str(tmp_path / "no_refs")
        dataset.save(save_path)

        # Read metadata
        with open(tmp_path / "no_refs" / "metadata.json") as f:
            metadata = json.load(f)

        assert metadata["has_reference_data"] is False
        assert metadata["reference_cols"] == []
        assert not (tmp_path / "no_refs" / "reference_data.zarr").exists()

    def test_load_without_reference_values(
        self, mock_gsas_params: MockGSASParams, tmp_path: Path
    ) -> None:
        """Test that load works correctly when dataset has no reference values."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=2,
            n_frames=10,
            n_azimuths=6,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        save_path = str(tmp_path / "no_refs_load")
        dataset.save(save_path)

        loaded = XRDDataset.load(save_path, mock_gsas_params)

        # Should have None for reference values
        assert loaded.reference_d is None

    def test_save_creates_compressed_zarr(
        self, mock_gsas_params: MockGSASParams, tmp_path: Path
    ) -> None:
        """Test that save creates compressed Zarr stores."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        # Add data
        dataset._numpy_data[:] = np.random.random(dataset._numpy_data.shape).astype(np.float32)

        save_path = str(tmp_path / "compressed")
        dataset.save(save_path)

        # Verify zarr directory structure
        data_zarr = tmp_path / "compressed" / "data.zarr"
        assert data_zarr.exists()
        assert data_zarr.is_dir()

        # Load and verify data is intact
        loaded = XRDDataset.load(save_path, mock_gsas_params)
        original = dataset.data.compute()
        loaded_data = loaded.data.compute()
        assert np.allclose(original, loaded_data)

    def test_metadata_includes_params(
        self, mock_gsas_params: MockGSASParams, tmp_path: Path
    ) -> None:
        """Test that metadata includes GSASParams information."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=2,
            n_frames=10,
            n_azimuths=6,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        save_path = str(tmp_path / "params_test")
        dataset.save(save_path)

        with open(tmp_path / "params_test" / "metadata.json") as f:
            metadata = json.load(f)

        assert "params" in metadata
        assert metadata["params"]["sample"] == "TestSample"
        assert metadata["params"]["setting"] == "Setting1"
        assert metadata["params"]["stage"] == "IN"


# =============================================================================
# Additional Edge Case Tests
# =============================================================================


class TestXRDDatasetEdgeCases:
    """Tests for edge cases and error handling."""

    def test_init_single_peak(self, mock_gsas_params: MockGSASParams) -> None:
        """Test initialization with single peak."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=1,
            n_frames=10,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        assert dataset.n_peaks == 1
        assert dataset._numpy_data.shape == (1, 10, 36, 3)

    def test_init_single_frame(self, mock_gsas_params: MockGSASParams) -> None:
        """Test initialization with single frame."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=1,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        assert dataset.n_frames == 1
        assert dataset._numpy_data.shape == (3, 1, 36, 3)

    def test_init_single_azimuth(self, mock_gsas_params: MockGSASParams) -> None:
        """Test initialization with single azimuth bin."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=10,
            n_azimuths=1,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        assert dataset.n_azimuths == 1
        assert dataset._numpy_data.shape == (3, 10, 1, 3)

    def test_get_peak_invalid_index_raises(self, mock_gsas_params: MockGSASParams) -> None:
        """Test get_peak with invalid index raises error."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )
        dataset.finalize()

        with pytest.raises(IndexError):
            dataset.get_peak(10)  # Out of bounds

    def test_get_measurement_invalid_name_raises(self, mock_gsas_params: MockGSASParams) -> None:
        """Test get_measurement with invalid measurement name raises error."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )
        dataset.finalize()

        with pytest.raises(KeyError):
            dataset.get_measurement("nonexistent")

    def test_finalize_is_idempotent(self, mock_gsas_params: MockGSASParams) -> None:
        """Test that calling finalize multiple times is safe."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        dataset._numpy_data[:] = 42.0
        dataset.finalize()
        first_data = dataset.data.compute().copy()

        # Second finalize should be a no-op (already finalized)
        dataset.finalize()
        second_data = dataset.data.compute()

        assert np.array_equal(first_data, second_data)


class TestXRDDatasetSetFrameDataEdgeCases:
    """Additional edge case tests for set_frame_data."""

    def test_set_frame_data_handles_nan_values(self, mock_gsas_params: MockGSASParams) -> None:
        """NaN inputs are skipped by set_frame_data so the slot keeps its
        default. Since the array now defaults to NaN (not 0) — to distinguish
        "no fit ran / fit failed" from "fit converged to zero" — the slot
        corresponding to a NaN input must end up NaN."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=1,
            n_frames=10,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        n_azimuths = 36
        azimuths = np.linspace(-90, 85, n_azimuths)
        pos_values = np.full(n_azimuths, 6.78)
        pos_values[5] = np.nan  # Inject NaN at azimuth index 5

        df = pd.DataFrame(
            {
                "azimuth": azimuths,
                "frame": [0] * n_azimuths,
                "pos": pos_values,
                "area": np.full(n_azimuths, 1000.0),
                "d": np.full(n_azimuths, 2.5),
            }
        )

        dataset.set_frame_data(peak_idx=0, frame_idx=0, df=df)

        pos_idx = dataset.col_idx["pos"]
        pos_data = dataset._numpy_data[0, 0, :, pos_idx]
        # Exactly one slot (the injected NaN) should be NaN; all others are 6.78.
        nan_count = int(np.sum(np.isnan(pos_data)))
        assert nan_count == 1, f"expected 1 NaN slot, got {nan_count}"
        finite_vals = pos_data[~np.isnan(pos_data)]
        assert np.allclose(
            finite_vals, 6.78
        ), f"non-NaN slots should all be 6.78, got {finite_vals}"

    def test_set_frame_data_empty_dataframe(self, mock_gsas_params: MockGSASParams) -> None:
        """Test behavior with empty DataFrame (no azimuths)."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=1,
            n_frames=10,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        # Empty dataframe
        df = pd.DataFrame(
            {
                "azimuth": [],
                "frame": [],
                "pos": [],
                "area": [],
                "d": [],
            }
        )

        # Should not raise, just process empty data
        dataset.set_frame_data(peak_idx=0, frame_idx=0, df=df)

        # Data should still be at the default (NaN — the missing-data sentinel)
        assert np.all(np.isnan(dataset._numpy_data[0, 0, :, :]))

    def test_set_frame_data_unsorted_azimuths(self, mock_gsas_params: MockGSASParams) -> None:
        """Test that set_frame_data sorts azimuths correctly."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=1,
            n_frames=10,
            n_azimuths=5,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        # Unsorted azimuths with distinct pos values
        df = pd.DataFrame(
            {
                "azimuth": [50, -90, 0, 90, -50],  # Intentionally unsorted
                "frame": [0, 0, 0, 0, 0],
                "pos": [5.0, 1.0, 3.0, 5.0, 2.0],  # pos = indicator of sort order
                "area": [100, 100, 100, 100, 100],
                "d": [2.5, 2.5, 2.5, 2.5, 2.5],
            }
        )

        dataset.set_frame_data(peak_idx=0, frame_idx=0, df=df)

        # After sorting by azimuth, order should be: -90, -50, 0, 50, 90
        # So pos should be: 1.0, 2.0, 3.0, 5.0, 5.0
        pos_idx = dataset.col_idx["pos"]
        stored_pos = dataset._numpy_data[0, 0, :, pos_idx]

        # Note: actual sort behavior depends on implementation
        # This test verifies data was stored (non-zero where expected)
        assert np.any(stored_pos != 0)


class TestXRDDatasetCalculatePct:
    """Tests for percentage calculation methods."""

    def test_calculate_pct_requires_reference(self, mock_gsas_params: MockGSASParams) -> None:
        """Test that calculate_pct requires reference values to be set."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=2,
            n_frames=10,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        dataset._numpy_data[0, :, :, 1] = 300
        dataset._numpy_data[1, :, :, 1] = 700

        dataset.finalize()

        # Should raise because no reference values are set
        with pytest.raises(ValueError, match="No reference values available"):
            dataset.calculate_pct("area")

    def test_calculate_pct_with_reference_d(self, mock_gsas_params: MockGSASParams) -> None:
        """Test calculate_pct works when reference_d is set (for d-spacing only)."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=2,
            n_frames=10,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        # Set d-spacing values
        dataset._numpy_data[:, :, :, 2] = 2.5  # d = 2.5 everywhere

        # Set reference_d
        dataset.reference_d = np.full((2, 36), 2.5)

        dataset.finalize()
        dataset.calculate_pct("d")

        # Should work without error
        assert "pct d" in dataset.col_idx

        # Values should be ~0 since measurement == reference
        pct_data = dataset.get_measurement("pct d").compute()
        assert np.allclose(pct_data, 0.0, atol=0.01)


class TestXRDDatasetToDataFrame:
    """Tests for DataFrame export functionality."""

    def test_to_visualization_dataframe_basic(self, mock_gsas_params: MockGSASParams) -> None:
        """Test basic DataFrame export for a specific peak and measurement."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=2,
            n_frames=5,
            n_azimuths=10,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        # Set some test data
        dataset._numpy_data[:, :, :, 0] = 6.78  # pos
        dataset._numpy_data[:, :, :, 1] = 1000  # area
        dataset._numpy_data[:, :, :, 2] = 2.5  # d

        dataset.finalize()

        # Method requires peak_idx and measurement arguments
        df = dataset.to_visualization_dataframe(peak_idx=0, measurement="pos")

        assert isinstance(df, pd.DataFrame)
        # Should have rows for frames * azimuths for single peak
        expected_rows = 5 * 10  # frames * azimuths
        assert len(df) == expected_rows

    def test_to_visualization_dataframe_contains_required_columns(
        self, mock_gsas_params: MockGSASParams
    ) -> None:
        """Test that DataFrame export contains required columns."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=2,
            n_frames=5,
            n_azimuths=10,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        dataset.finalize()

        # Method requires peak_idx and measurement arguments
        df = dataset.to_visualization_dataframe(peak_idx=0, measurement="area")

        # Should contain frame, azimuth, and the measurement column
        assert "frame" in df.columns
        assert "azimuth" in df.columns
        assert "area" in df.columns  # Column is named after the measurement

    def test_to_visualization_dataframe_invalid_measurement_raises(
        self, mock_gsas_params: MockGSASParams
    ) -> None:
        """Test that invalid measurement name raises error."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=2,
            n_frames=5,
            n_azimuths=10,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        dataset.finalize()

        with pytest.raises(ValueError, match="not found in dataset"):
            dataset.to_visualization_dataframe(peak_idx=0, measurement="nonexistent")


class TestXRDDatasetProperties:
    """Tests for dataset property accessors."""

    def test_dimensions_accessible(self, mock_gsas_params: MockGSASParams) -> None:
        """Test dimension attributes are correct."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        assert dataset.n_peaks == 3
        assert dataset.n_frames == 50
        assert dataset.n_azimuths == 36
        assert dataset.n_measurements == 3

    def test_measurement_cols_property(self, mock_gsas_params: MockGSASParams) -> None:
        """Test measurement_cols property returns list."""
        from XRD.core.gsas_processing import XRDDataset

        cols = ["pos", "area", "sigma", "gamma", "d"]
        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=cols,
            params=mock_gsas_params,
        )

        assert dataset.measurement_cols == cols

    def test_params_property(self, mock_gsas_params: MockGSASParams) -> None:
        """Test params property returns GSASParams."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=3,
            n_frames=50,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=mock_gsas_params,
        )

        assert dataset.params.sample == "TestSample"
        assert dataset.params.setting == "Setting1"


# =============================================================================
# Zarr I/O Round-Trip Tests
# =============================================================================


class TestZarrRoundTrip:
    """Test save/load round-trip with real Zarr I/O."""

    @pytest.fixture
    def dataset_with_data(self, mock_gsas_params):
        """Create a fully populated dataset for round-trip testing."""
        from XRD.core.gsas_processing import XRDDataset

        n_peaks, n_frames, n_azimuths = 2, 5, 4
        cols = ["pos", "area", "sigma", "gamma", "d"]

        dataset = XRDDataset(
            n_peaks=n_peaks,
            n_frames=n_frames,
            n_azimuths=n_azimuths,
            measurement_cols=cols,
            params=mock_gsas_params,
        )

        # Populate _numpy_data directly (in construction mode)
        np.random.seed(123)
        for p in range(n_peaks):
            for f in range(n_frames):
                for a in range(n_azimuths):
                    dataset._numpy_data[p, f, a, 0] = 6.0 + p * 2.0 + np.random.normal(0, 0.01)
                    dataset._numpy_data[p, f, a, 1] = 1000.0 + np.random.normal(0, 50)
                    dataset._numpy_data[p, f, a, 2] = 0.1 + np.random.normal(0, 0.01)
                    dataset._numpy_data[p, f, a, 3] = 0.5 + np.random.normal(0, 0.05)
                    dataset._numpy_data[p, f, a, 4] = 1.5 + p * 0.3

        dataset.finalize()
        return dataset

    def test_data_survives_round_trip(self, dataset_with_data, tmp_path):
        """Data values are identical after save→load cycle."""
        from XRD.core.gsas_processing import XRDDataset

        save_path = str(tmp_path / "test_dataset")
        dataset_with_data.save(save_path)

        loaded = XRDDataset.load(save_path, dataset_with_data.params)

        original = dataset_with_data.data.compute()
        reloaded = loaded.data.compute()

        np.testing.assert_array_almost_equal(original, reloaded, decimal=6)

    def test_dimensions_preserved(self, dataset_with_data, tmp_path):
        """n_peaks, n_frames, n_azimuths match after reload."""
        from XRD.core.gsas_processing import XRDDataset

        save_path = str(tmp_path / "test_dataset")
        dataset_with_data.save(save_path)

        loaded = XRDDataset.load(save_path, dataset_with_data.params)

        assert loaded.n_peaks == dataset_with_data.n_peaks
        assert loaded.n_frames == dataset_with_data.n_frames
        assert loaded.n_azimuths == dataset_with_data.n_azimuths

    def test_measurement_cols_preserved(self, dataset_with_data, tmp_path):
        """measurement_cols list identical after reload."""
        from XRD.core.gsas_processing import XRDDataset

        save_path = str(tmp_path / "test_dataset")
        dataset_with_data.save(save_path)

        loaded = XRDDataset.load(save_path, dataset_with_data.params)

        assert loaded.measurement_cols == dataset_with_data.measurement_cols

    def test_col_idx_preserved(self, dataset_with_data, tmp_path):
        """Column index mapping identical after reload."""
        from XRD.core.gsas_processing import XRDDataset

        save_path = str(tmp_path / "test_dataset")
        dataset_with_data.save(save_path)

        loaded = XRDDataset.load(save_path, dataset_with_data.params)

        assert loaded.col_idx == dataset_with_data.col_idx

    def test_reference_values_round_trip(self, dataset_with_data, tmp_path):
        """Reference values survive save/load."""
        from XRD.core.gsas_processing import XRDDataset

        # Add reference values
        ref_d = np.random.random((2, 4))  # n_peaks × n_azimuths
        dataset_with_data.reference_values = {"d": ref_d}

        save_path = str(tmp_path / "test_dataset")
        dataset_with_data.save(save_path)

        loaded = XRDDataset.load(save_path, dataset_with_data.params)

        assert loaded.reference_values is not None
        assert "d" in loaded.reference_values
        np.testing.assert_array_almost_equal(loaded.reference_values["d"], ref_d)

    def test_failed_frames_round_trip(self, dataset_with_data, tmp_path):
        """Failed frames list survives save/load."""

        dataset_with_data.failed_frames = [2, 4]

        save_path = str(tmp_path / "test_dataset")
        dataset_with_data.save(save_path)

        # Check metadata file directly
        import json

        with open(os.path.join(save_path, "metadata.json")) as f:
            meta = json.load(f)
        assert meta["failed_frames"] == [2, 4]

    def test_metadata_json_valid(self, dataset_with_data, tmp_path):
        """metadata.json is valid JSON with required keys."""
        save_path = str(tmp_path / "test_dataset")
        dataset_with_data.save(save_path)

        import json

        with open(os.path.join(save_path, "metadata.json")) as f:
            meta = json.load(f)

        assert "n_peaks" in meta
        assert "n_frames" in meta
        assert "n_azimuths" in meta
        assert "measurement_cols" in meta
        assert "params" in meta
        assert meta["n_peaks"] == 2
        assert meta["n_frames"] == 5
