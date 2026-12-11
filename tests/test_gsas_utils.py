# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for GSAS Processing Utility Functions
============================================

Tests for utility functions in gsas_processing.py that support
HPC optimization, caching, and environment configuration.

These are pure Python functions that don't require GSAS-II.
"""

from __future__ import annotations

import numpy as np
import pytest

# =============================================================================
# Stages Enum Tests
# =============================================================================


class TestStagesEnum:
    """Tests for Stages enumeration."""

    def test_stages_values(self) -> None:
        """Test that Stages enum has expected values."""
        from XRD.core.gsas_processing import Stages

        assert Stages.IN.value == 0
        assert Stages.EX.value == 1

    def test_stages_name_property(self) -> None:
        """Test that Stages can be accessed by name."""
        from XRD.core.gsas_processing import Stages

        assert Stages.IN.name == "IN"
        assert Stages.EX.name == "EX"


# =============================================================================
# XRDDataset Additional Edge Case Tests
# =============================================================================


class TestXRDDatasetEdgeCases:
    """Additional edge case tests for XRDDataset."""

    @pytest.fixture
    def mock_params(self, tmp_path):
        """Create mock params for testing."""
        from dataclasses import dataclass
        from typing import Any

        @dataclass
        class MockPeak:
            name: str
            miller_index: str
            position: float
            limits: tuple

        class MockStage:
            name = "IN"

        @dataclass
        class MockGSASParams:
            sample: str = "Test"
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
            wavelength: float = 0.115
            detector_size: tuple = (1475, 1679)

            def __post_init__(self):
                if self.stage is None:
                    self.stage = MockStage()
                if self.active_peaks is None:
                    self.active_peaks = [MockPeak("M211", "211", 6.78, (6.5, 7.1))]
                if self.available_peaks is None:
                    self.available_peaks = []

            def save_path(self, timestamp=None):
                return str(tmp_path / "dataset.zarr")

        home = tmp_path / "workspace"
        home.mkdir()
        (home / "Processed").mkdir()

        return MockGSASParams(home_dir=str(home))

    def test_get_azimuth_timeseries(self, mock_params) -> None:
        """Test get_azimuth_timeseries accessor."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=2,
            n_frames=10,
            n_azimuths=18,
            measurement_cols=["pos", "area", "d"],
            params=mock_params,
        )

        # Set specific values for one azimuth
        dataset._numpy_data[0, :, 5, 0] = np.arange(10) * 0.1

        dataset.finalize()

        timeseries = dataset.get_azimuth_timeseries(peak_idx=0, azimuth_idx=5).compute()

        assert timeseries.shape == (10, 3)  # frames x measurements
        assert np.allclose(timeseries[:, 0], np.arange(10) * 0.1)

    def test_single_peak_single_frame(self, mock_params) -> None:
        """Test with minimal dimensions."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=1,
            n_frames=1,
            n_azimuths=5,
            measurement_cols=["pos"],
            params=mock_params,
        )

        dataset._numpy_data[0, 0, :, 0] = [1, 2, 3, 4, 5]
        dataset.finalize()

        data = dataset.get_peak(0).compute()
        assert data.shape == (1, 5, 1)

    def test_add_measurement_numpy_array(self, mock_params) -> None:
        """Test add_measurement with numpy array (auto-converts to dask)."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=2,
            n_frames=5,
            n_azimuths=10,
            measurement_cols=["pos", "area"],
            params=mock_params,
        )

        dataset.finalize()

        # Add numpy array (should be converted internally)
        new_data = np.ones((2, 5, 10))
        dataset.add_measurement("new_col", new_data)

        assert "new_col" in dataset.col_idx
        assert dataset.n_measurements == 3

    def test_finalize_idempotent(self, mock_params) -> None:
        """Test that calling finalize multiple times is safe."""
        from XRD.core.gsas_processing import XRDDataset

        dataset = XRDDataset(
            n_peaks=1,
            n_frames=10,
            n_azimuths=18,
            measurement_cols=["pos", "area"],
            params=mock_params,
        )

        dataset.finalize()

        # Second finalize should be safe (either no-op or same result)
        dataset.finalize()

        assert dataset.data is not None


# =============================================================================
# PeakParams Tests
# =============================================================================


class TestPeakParamsEdgeCases:
    """Additional edge case tests for PeakParams."""

    def test_from_dict_with_list_limits(self) -> None:
        """Test from_dict converts list limits to tuple."""
        from XRD.core.gsas_processing import PeakParams

        data = {
            "name": "TestPeak",
            "miller_index": "211",
            "position": 6.78,
            "limits": [6.5, 7.1],  # List, not tuple
        }

        peak = PeakParams.from_dict(data)

        assert isinstance(peak.limits, tuple)
        assert peak.limits == (6.5, 7.1)

    def test_peak_equality(self) -> None:
        """Test PeakParams dataclass equality."""
        from XRD.core.gsas_processing import PeakParams

        peak1 = PeakParams("M211", "211", 6.78, (6.5, 7.1))
        peak2 = PeakParams("M211", "211", 6.78, (6.5, 7.1))

        assert peak1 == peak2

    def test_peak_inequality(self) -> None:
        """Test PeakParams dataclass inequality."""
        from XRD.core.gsas_processing import PeakParams

        peak1 = PeakParams("M211", "211", 6.78, (6.5, 7.1))
        peak2 = PeakParams("A220", "220", 8.38, (8.1, 8.6))

        assert peak1 != peak2
