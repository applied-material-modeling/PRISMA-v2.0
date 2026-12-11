# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for XRD.core.gsas_processing GSASParams and PeakParams
=============================================================

Tests for parameter configuration classes that don't require GSAS-II.
These are pure Python classes with validation logic.

Coverage targets:
- PeakParams creation and from_dict()
- GSASParams validation in __post_init__()
- GSASParams properties (limits, miller, num_peaks, backgrounds)
- GSASParams methods (get_intplot_mode, filename, total_angle, etc.)
- Path generation methods (save_path, intensity_plot_path, get_dataset_id)
- Peak metadata methods (get_active_peak_positions, get_background_candidates, etc.)
"""

from __future__ import annotations

from pathlib import Path

import pytest

# =============================================================================
# PeakParams Tests
# =============================================================================


class TestPeakParams:
    """Tests for PeakParams dataclass."""

    def test_creation(self) -> None:
        """Test basic PeakParams creation."""
        from XRD.core.gsas_processing import PeakParams

        peak = PeakParams(name="Martensite", miller_index="211", position=6.78, limits=(6.5, 7.1))

        assert peak.name == "Martensite"
        assert peak.miller_index == "211"
        assert peak.position == 6.78
        assert peak.limits == (6.5, 7.1)

    def test_from_dict(self) -> None:
        """Test PeakParams.from_dict() factory method."""
        from XRD.core.gsas_processing import PeakParams

        data = {
            "name": "Austenite",
            "miller_index": "200",
            "position": 5.92,
            "limits": [5.7, 6.1],  # List, not tuple
        }

        peak = PeakParams.from_dict(data)

        assert peak.name == "Austenite"
        assert peak.miller_index == "200"
        assert peak.position == 5.92
        assert peak.limits == (5.7, 6.1)  # Converted to tuple

    def test_from_dict_preserves_float_limits(self) -> None:
        """Test that from_dict preserves float precision in limits."""
        from XRD.core.gsas_processing import PeakParams

        data = {"name": "Test", "miller_index": "111", "position": 5.123, "limits": [5.001, 5.999]}

        peak = PeakParams.from_dict(data)

        assert peak.limits[0] == 5.001
        assert peak.limits[1] == 5.999


# =============================================================================
# GSASParams Fixtures
# =============================================================================


@pytest.fixture
def sample_peaks() -> list:
    """Sample peak configurations."""
    from XRD.core.gsas_processing import PeakParams

    return [
        PeakParams("Martensite", "211", 6.78, (6.5, 7.1)),
        PeakParams("Austenite", "200", 5.92, (5.7, 6.1)),
        PeakParams("Austenite", "220", 8.38, (8.1, 8.6)),
    ]


@pytest.fixture
def available_peaks() -> list:
    """Sample available (background) peaks."""
    from XRD.core.gsas_processing import PeakParams

    return [
        PeakParams("Background1", "100", 4.5, (4.3, 4.7)),
        PeakParams("Background2", "110", 7.5, (7.3, 7.7)),
    ]


@pytest.fixture
def valid_gsas_params(tmp_path: Path, sample_peaks: list) -> dict:
    """Valid parameters for GSASParams creation."""
    from XRD.core.gsas_processing import Stages

    home_dir = tmp_path / "workspace"
    home_dir.mkdir()
    images_dir = tmp_path / "images"
    images_dir.mkdir()

    return {
        "home_dir": str(home_dir),
        "images_path": str(images_dir),
        "refs_path": None,
        "control_file": str(tmp_path / "control.gpx"),
        "mask_file": str(tmp_path / "mask.immask"),
        "intplot_export": False,
        "sample": "TestSample",
        "setting": "Setting1",
        "stage": Stages.IN,
        "notes": "Test notes",
        "exposure": "0.5",
        "active_peaks": sample_peaks,
        "azimuths": (-90, 90),
        "frames": (0, 100),
        "spacing": 5,
        "step": 1,
        "pixel_size": (172.0, 172.0),
        "wavelength": 0.115079,
        "detector_size": (1475, 1679),
    }


# =============================================================================
# GSASParams Validation Tests
# =============================================================================


class TestGSASParamsValidation:
    """Tests for GSASParams __post_init__ validation."""

    def test_valid_params_creates_instance(self, valid_gsas_params: dict) -> None:
        """Valid params should create GSASParams without error."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)

        assert params.sample == "TestSample"
        assert params.setting == "Setting1"

    def test_creates_home_dir_if_missing(self, tmp_path: Path, valid_gsas_params: dict) -> None:
        """Should create home_dir if it doesn't exist."""
        from XRD.core.gsas_processing import GSASParams

        new_home = tmp_path / "new_home"
        assert not new_home.exists()

        valid_gsas_params["home_dir"] = str(new_home)
        GSASParams(**valid_gsas_params)

        assert new_home.exists()

    def test_home_dir_not_directory_raises(self, tmp_path: Path, valid_gsas_params: dict) -> None:
        """Should raise if home_dir exists but is not a directory."""
        from XRD.core.exceptions import ConfigurationError
        from XRD.core.gsas_processing import GSASParams

        # Create a file instead of directory
        file_path = tmp_path / "not_a_dir.txt"
        file_path.write_text("file content")

        valid_gsas_params["home_dir"] = str(file_path)

        with pytest.raises(ConfigurationError, match="is not a directory"):
            GSASParams(**valid_gsas_params)

    def test_empty_active_peaks_raises(self, valid_gsas_params: dict) -> None:
        """Should raise if active_peaks is empty."""
        from XRD.core.exceptions import ConfigurationError
        from XRD.core.gsas_processing import GSASParams

        valid_gsas_params["active_peaks"] = []

        with pytest.raises(ConfigurationError, match="at least one active peak"):
            GSASParams(**valid_gsas_params)

    def test_invalid_frame_range_raises(self, valid_gsas_params: dict) -> None:
        """Should raise if frame start > end (and end != -1)."""
        from XRD.core.exceptions import ConfigurationError
        from XRD.core.gsas_processing import GSASParams

        valid_gsas_params["frames"] = (100, 50)  # Invalid: start > end

        with pytest.raises(ConfigurationError, match="Invalid frame range"):
            GSASParams(**valid_gsas_params)

    def test_frame_range_with_minus_one_valid(self, valid_gsas_params: dict) -> None:
        """Frame range with end=-1 should be valid (means 'all frames')."""
        from XRD.core.gsas_processing import GSASParams

        valid_gsas_params["frames"] = (50, -1)  # Valid: process from 50 to end

        params = GSASParams(**valid_gsas_params)
        assert params.frames == (50, -1)

    def test_invalid_azimuth_range_raises(self, valid_gsas_params: dict) -> None:
        """Should raise if azimuth start >= end."""
        from XRD.core.exceptions import ConfigurationError
        from XRD.core.gsas_processing import GSASParams

        valid_gsas_params["azimuths"] = (90, -90)  # Invalid: start > end

        with pytest.raises(ConfigurationError, match="Invalid azimuth range"):
            GSASParams(**valid_gsas_params)

    def test_equal_azimuth_range_raises(self, valid_gsas_params: dict) -> None:
        """Should raise if azimuth start == end."""
        from XRD.core.exceptions import ConfigurationError
        from XRD.core.gsas_processing import GSASParams

        valid_gsas_params["azimuths"] = (0, 0)  # Invalid: start == end

        with pytest.raises(ConfigurationError, match="Invalid azimuth range"):
            GSASParams(**valid_gsas_params)

    def test_available_peaks_default_empty(self, valid_gsas_params: dict) -> None:
        """available_peaks should default to empty list."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)

        assert params.available_peaks == []


# =============================================================================
# GSASParams Properties Tests
# =============================================================================


class TestGSASParamsProperties:
    """Tests for GSASParams property accessors."""

    def test_miller_property(self, valid_gsas_params: dict) -> None:
        """miller property should return first peak's miller index as int."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)

        assert params.miller == 211  # First peak is Martensite 211

    def test_limits_property_combines_all_peaks(self, valid_gsas_params: dict) -> None:
        """limits property should return combined range covering all peaks."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)

        # Peaks: Martensite (6.5-7.1), Austenite 200 (5.7-6.1), Austenite 220 (8.1-8.6)
        # Combined should be (5.7, 8.6)
        assert params.limits == (5.7, 8.6)

    def test_limits_single_peak(self, valid_gsas_params: dict) -> None:
        """limits with single peak should return that peak's limits."""
        from XRD.core.gsas_processing import GSASParams, PeakParams

        valid_gsas_params["active_peaks"] = [PeakParams("Single", "111", 5.0, (4.5, 5.5))]
        params = GSASParams(**valid_gsas_params)

        assert params.limits == (4.5, 5.5)

    def test_backgrounds_same_as_limits(self, valid_gsas_params: dict) -> None:
        """backgrounds property should return same as limits."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)

        assert params.backgrounds == params.limits

    def test_num_peaks_property(self, valid_gsas_params: dict) -> None:
        """num_peaks should return count of active peaks."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)

        assert params.num_peaks == 3  # Three sample peaks


# =============================================================================
# GSASParams Methods Tests
# =============================================================================


class TestGSASParamsMethods:
    """Tests for GSASParams utility methods."""

    def test_get_intplot_mode_false(self, valid_gsas_params: dict) -> None:
        """intplot_export=False should return 'disabled'."""
        from XRD.core.gsas_processing import GSASParams

        valid_gsas_params["intplot_export"] = False
        params = GSASParams(**valid_gsas_params)

        assert params.get_intplot_mode() == "disabled"

    def test_get_intplot_mode_true(self, valid_gsas_params: dict) -> None:
        """intplot_export=True should return 'plots'."""
        from XRD.core.gsas_processing import GSASParams

        valid_gsas_params["intplot_export"] = True
        params = GSASParams(**valid_gsas_params)

        assert params.get_intplot_mode() == "plots"

    def test_get_intplot_mode_zarr_only_string(self, valid_gsas_params: dict) -> None:
        """intplot_export='zarr_only' should return 'zarr_only'."""
        from XRD.core.gsas_processing import GSASParams

        valid_gsas_params["intplot_export"] = "zarr_only"
        params = GSASParams(**valid_gsas_params)

        assert params.get_intplot_mode() == "zarr_only"

    def test_get_intplot_mode_plots_string(self, valid_gsas_params: dict) -> None:
        """intplot_export='plots' should return 'plots'."""
        from XRD.core.gsas_processing import GSASParams

        valid_gsas_params["intplot_export"] = "plots"
        params = GSASParams(**valid_gsas_params)

        assert params.get_intplot_mode() == "plots"

    def test_get_intplot_mode_invalid_string(self, valid_gsas_params: dict) -> None:
        """Invalid string should return 'disabled'."""
        from XRD.core.gsas_processing import GSASParams

        valid_gsas_params["intplot_export"] = "invalid"
        params = GSASParams(**valid_gsas_params)

        assert params.get_intplot_mode() == "disabled"

    def test_filename_includes_sample_and_stage(self, valid_gsas_params: dict) -> None:
        """filename should include sample and stage."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)
        filename = params.filename()

        assert "TestSample" in filename
        assert "IN" in filename

    def test_filename_includes_miller_indices(self, valid_gsas_params: dict) -> None:
        """filename should include first two peak miller indices."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)
        filename = params.filename()

        assert "211" in filename  # First peak
        assert "200" in filename  # Second peak

    def test_total_angle(self, valid_gsas_params: dict) -> None:
        """total_angle should calculate azimuth range."""
        from XRD.core.gsas_processing import GSASParams

        valid_gsas_params["azimuths"] = (-90, 90)
        params = GSASParams(**valid_gsas_params)

        assert params.total_angle() == 180

    def test_total_angle_asymmetric(self, valid_gsas_params: dict) -> None:
        """total_angle should work with asymmetric ranges."""
        from XRD.core.gsas_processing import GSASParams

        valid_gsas_params["azimuths"] = (0, 360)
        params = GSASParams(**valid_gsas_params)

        assert params.total_angle() == 360

    def test_image_file_returns_images_path(self, valid_gsas_params: dict) -> None:
        """image_file should return images_path."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)

        assert params.image_file() == valid_gsas_params["images_path"]

    def test_ref_file_returns_refs_path(self, valid_gsas_params: dict, tmp_path: Path) -> None:
        """ref_file should return refs_path."""
        from XRD.core.gsas_processing import GSASParams

        refs_dir = tmp_path / "refs"
        refs_dir.mkdir()
        valid_gsas_params["refs_path"] = str(refs_dir)

        params = GSASParams(**valid_gsas_params)

        assert params.ref_file() == str(refs_dir)

    def test_ref_file_none_when_no_refs(self, valid_gsas_params: dict) -> None:
        """ref_file should return None when refs_path is None."""
        from XRD.core.gsas_processing import GSASParams

        valid_gsas_params["refs_path"] = None
        params = GSASParams(**valid_gsas_params)

        assert params.ref_file() is None


# =============================================================================
# GSASParams Path Generation Tests
# =============================================================================


class TestGSASParamsPathGeneration:
    """Tests for path generation methods."""

    def test_save_path_includes_sample(self, valid_gsas_params: dict) -> None:
        """save_path should include sample name."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)
        path = params.save_path(timestamp="120000")

        assert "TestSample" in path

    def test_save_path_includes_zarr(self, valid_gsas_params: dict) -> None:
        """save_path should be in Zarr directory."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)
        path = params.save_path(timestamp="120000")

        assert "Zarr" in path

    def test_save_path_includes_params_string(self, valid_gsas_params: dict) -> None:
        """save_path should include sample, setting, stage, and peak millers."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)
        path = params.save_path(timestamp="120000")

        # Should include sample, setting, stage in the folder name
        assert params.sample in path
        assert params.setting in path
        assert params.stage.name in path

    def test_intensity_plot_path_includes_sample(self, valid_gsas_params: dict) -> None:
        """intensity_plot_path should include sample name."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)
        path = params.intensity_plot_path(timestamp="120000")

        assert "TestSample" in path

    def test_intensity_plot_path_includes_intensity(self, valid_gsas_params: dict) -> None:
        """intensity_plot_path should be in Intensity directory."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)
        path = params.intensity_plot_path(timestamp="120000")

        assert "Intensity" in path

    def test_get_dataset_id_returns_8_chars(self, valid_gsas_params: dict) -> None:
        """get_dataset_id should return 8-character hex string."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)
        dataset_id = params.get_dataset_id()

        assert len(dataset_id) == 8
        assert all(c in "0123456789abcdef" for c in dataset_id)

    def test_get_dataset_id_deterministic(self, valid_gsas_params: dict) -> None:
        """get_dataset_id should return same ID for same params."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)

        id1 = params.get_dataset_id()
        id2 = params.get_dataset_id()

        assert id1 == id2


# =============================================================================
# GSASParams Peak Metadata Tests
# =============================================================================


class TestGSASParamsPeakMetadata:
    """Tests for peak metadata methods."""

    def test_get_active_peak_positions(self, valid_gsas_params: dict) -> None:
        """get_active_peak_positions should return list of positions."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)
        positions = params.get_active_peak_positions()

        assert len(positions) == 3
        assert 6.78 in positions  # Martensite
        assert 5.92 in positions  # Austenite 200
        assert 8.38 in positions  # Austenite 220

    def test_get_available_peak_positions_empty_by_default(self, valid_gsas_params: dict) -> None:
        """get_available_peak_positions should be empty by default."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)
        positions = params.get_available_peak_positions()

        assert positions == []

    def test_get_available_peak_positions_with_peaks(
        self, valid_gsas_params: dict, available_peaks: list
    ) -> None:
        """get_available_peak_positions should return available peaks."""
        from XRD.core.gsas_processing import GSASParams

        valid_gsas_params["available_peaks"] = available_peaks
        params = GSASParams(**valid_gsas_params)
        positions = params.get_available_peak_positions()

        assert len(positions) == 2
        assert 4.5 in positions
        assert 7.5 in positions

    def test_get_background_candidates_filters_by_range(
        self, valid_gsas_params: dict, available_peaks: list
    ) -> None:
        """get_background_candidates should filter to within limits."""
        from XRD.core.gsas_processing import GSASParams

        valid_gsas_params["available_peaks"] = available_peaks
        params = GSASParams(**valid_gsas_params)

        # Limits (5.7, 8.6) - Background1 (4.5) is outside, Background2 (7.5) is inside
        candidates = params.get_background_candidates((5.7, 8.6))

        assert 7.5 in candidates
        assert 4.5 not in candidates

    def test_get_background_candidates_excludes_active(self, valid_gsas_params: dict) -> None:
        """get_background_candidates should exclude active peaks."""
        from XRD.core.gsas_processing import GSASParams, PeakParams

        # Add a peak that's also in active_peaks
        valid_gsas_params["available_peaks"] = [
            PeakParams("Duplicate", "211", 6.78, (6.5, 7.1))  # Same as active peak
        ]
        params = GSASParams(**valid_gsas_params)

        candidates = params.get_background_candidates((5.0, 9.0))

        # Should be empty because the only available peak is also active
        assert candidates == []

    def test_get_miller_indices(self, valid_gsas_params: dict) -> None:
        """get_miller_indices should return list of int miller indices."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)
        indices = params.get_miller_indices()

        assert indices == [211, 200, 220]

    def test_get_peak_names(self, valid_gsas_params: dict) -> None:
        """get_peak_names should return list of peak names."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)
        names = params.get_peak_names()

        assert names == ["Martensite", "Austenite", "Austenite"]

    def test_get_peak_metadata_active_peak(self, valid_gsas_params: dict) -> None:
        """get_peak_metadata should return metadata for active peak."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)
        metadata = params.get_peak_metadata(6.78)

        assert metadata["name"] == "Martensite"
        assert metadata["miller_index"] == "211"
        assert metadata["category"] == "active"

    def test_get_peak_metadata_available_peak(
        self, valid_gsas_params: dict, available_peaks: list
    ) -> None:
        """get_peak_metadata should return metadata for available peak."""
        from XRD.core.gsas_processing import GSASParams

        valid_gsas_params["available_peaks"] = available_peaks
        params = GSASParams(**valid_gsas_params)
        metadata = params.get_peak_metadata(7.5)

        assert metadata["name"] == "Background2"
        assert metadata["miller_index"] == "110"
        assert metadata["category"] == "available"

    def test_get_peak_metadata_unknown_peak(self, valid_gsas_params: dict) -> None:
        """get_peak_metadata should return default for unknown peak."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)
        metadata = params.get_peak_metadata(99.99)  # Unknown position

        assert "Peak" in metadata["name"]
        assert metadata["miller_index"] == "000"
        assert metadata["category"] == "unknown"

    def test_get_peak_metadata_uses_tolerance(self, valid_gsas_params: dict) -> None:
        """get_peak_metadata should match within 0.01 tolerance."""
        from XRD.core.gsas_processing import GSASParams

        params = GSASParams(**valid_gsas_params)

        # Slightly off position should still match
        metadata = params.get_peak_metadata(6.785)  # Within 0.01 of 6.78

        assert metadata["name"] == "Martensite"
        assert metadata["category"] == "active"
