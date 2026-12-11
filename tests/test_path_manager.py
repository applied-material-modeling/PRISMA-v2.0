# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for XRD.utils.path_manager
================================

Tests for path generation and management utilities.
These are pure functions with no external dependencies, making them
easy to test comprehensively.

Coverage targets:
- Date and timestamp utilities
- Filename utilities (formatting, cleaning)
- Parameter string generation
- Path generation functions
- Metadata management
- Directory utilities
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

# =============================================================================
# Test Date and Timestamp Utilities
# =============================================================================


class TestDateTimestamp:
    """Tests for date and timestamp utility functions."""

    def test_get_datestamp_format(self) -> None:
        """Test datestamp follows YYYY-MM-DD format."""
        from XRD.utils.path_manager import get_datestamp

        datestamp = get_datestamp()

        # Should be in format YYYY-MM-DD
        parts = datestamp.split("-")
        assert len(parts) == 3
        assert len(parts[0]) == 4  # Year
        assert len(parts[1]) == 2  # Month
        assert len(parts[2]) == 2  # Day

    def test_get_datestamp_is_current(self) -> None:
        """Test datestamp returns current date."""
        from XRD.utils.path_manager import get_datestamp

        datestamp = get_datestamp()
        expected = datetime.now().strftime("%Y-%m-%d")

        assert datestamp == expected

    def test_get_timestamp_format(self) -> None:
        """Test timestamp follows HHMMSS format."""
        from XRD.utils.path_manager import get_timestamp

        timestamp = get_timestamp()

        # Should be 6 digits
        assert len(timestamp) == 6
        assert timestamp.isdigit()

    def test_get_timestamp_for_filename_same_as_timestamp(self) -> None:
        """Test get_timestamp_for_filename returns same format as get_timestamp."""
        from XRD.utils.path_manager import get_timestamp, get_timestamp_for_filename

        # They should return the same format
        ts1 = get_timestamp()
        ts2 = get_timestamp_for_filename()

        assert len(ts1) == len(ts2)
        assert ts1.isdigit()
        assert ts2.isdigit()


# =============================================================================
# Test Filename Utilities
# =============================================================================


class TestFormatNumberForFilename:
    """Tests for number formatting in filenames."""

    def test_positive_number(self) -> None:
        """Test positive number formatting."""
        from XRD.utils.path_manager import format_number_for_filename

        assert format_number_for_filename(90) == "90"
        assert format_number_for_filename(100) == "100"
        assert format_number_for_filename(0) == "0"

    def test_negative_number(self) -> None:
        """Test negative number formatting uses 'minus' prefix."""
        from XRD.utils.path_manager import format_number_for_filename

        assert format_number_for_filename(-110) == "minus110"
        assert format_number_for_filename(-90) == "minus90"
        assert format_number_for_filename(-1) == "minus1"

    def test_float_truncates_to_int(self) -> None:
        """Test that floats are truncated to integers."""
        from XRD.utils.path_manager import format_number_for_filename

        assert format_number_for_filename(90.5) == "90"
        assert format_number_for_filename(-110.9) == "minus110"


class TestCleanNameForFilename:
    """Tests for name cleaning for filenames."""

    def test_removes_spaces(self) -> None:
        """Test that spaces are removed."""
        from XRD.utils.path_manager import clean_name_for_filename

        assert clean_name_for_filename("Martensite 211") == "Martensite211"
        assert clean_name_for_filename("A B C") == "ABC"

    def test_replaces_slashes(self) -> None:
        """Test that slashes are converted to dashes."""
        from XRD.utils.path_manager import clean_name_for_filename

        assert clean_name_for_filename("A/B") == "A-B"
        assert clean_name_for_filename("A\\B") == "A-B"

    def test_removes_special_characters(self) -> None:
        """Test that special characters are removed."""
        from XRD.utils.path_manager import clean_name_for_filename

        assert clean_name_for_filename("Test@#$%") == "Test"
        assert clean_name_for_filename("Name!") == "Name"

    def test_preserves_safe_characters(self) -> None:
        """Test that alphanumeric, dash, underscore are preserved."""
        from XRD.utils.path_manager import clean_name_for_filename

        assert clean_name_for_filename("Test_Name-123") == "Test_Name-123"
        assert clean_name_for_filename("ABC123") == "ABC123"


class TestGenerateDatasetId:
    """Tests for dataset ID generation."""

    def test_returns_8_char_hex(self) -> None:
        """Test that dataset ID is 8 hex characters."""
        from XRD.utils.path_manager import generate_dataset_id

        params = {"sample": "SampleA", "setting": "Setting1"}
        dataset_id = generate_dataset_id(params)

        assert len(dataset_id) == 8
        assert all(c in "0123456789abcdef" for c in dataset_id)

    def test_deterministic_for_same_params(self) -> None:
        """Test that same params produce same ID."""
        from XRD.utils.path_manager import generate_dataset_id

        params = {"sample": "SampleA", "setting": "Setting1", "stage": "IN"}

        id1 = generate_dataset_id(params)
        id2 = generate_dataset_id(params)

        assert id1 == id2

    def test_different_for_different_params(self) -> None:
        """Test that different params produce different IDs."""
        from XRD.utils.path_manager import generate_dataset_id

        params1 = {"sample": "SampleA", "setting": "Setting1"}
        params2 = {"sample": "SampleB", "setting": "Setting1"}

        id1 = generate_dataset_id(params1)
        id2 = generate_dataset_id(params2)

        assert id1 != id2

    def test_order_independent(self) -> None:
        """Test that key order doesn't affect ID (sorted internally)."""
        from XRD.utils.path_manager import generate_dataset_id

        params1 = {"a": 1, "b": 2}
        params2 = {"b": 2, "a": 1}

        id1 = generate_dataset_id(params1)
        id2 = generate_dataset_id(params2)

        assert id1 == id2


# =============================================================================
# Test Parameter String Generation
# =============================================================================


class TestBuildPeakLabels:
    """Tests for _build_peak_labels helper."""

    def test_single_phase_bare_millers(self) -> None:
        """Single phase should return bare miller indices."""
        from XRD.utils.path_manager import _build_peak_labels

        result = _build_peak_labels(
            [
                ("Martensite", "211"),
                ("Martensite", "200"),
                ("Martensite", "110"),
            ]
        )
        assert result == ["211", "200", "110"]

    def test_multi_phase_unique_first_letter(self) -> None:
        """Different first letters should use single-char prefix."""
        from XRD.utils.path_manager import _build_peak_labels

        result = _build_peak_labels(
            [
                ("Austenite", "211"),
                ("Martensite", "200"),
                ("Martensite", "110"),
            ]
        )
        assert result == ["A211", "M200", "M110"]

    def test_multi_phase_shared_first_letter(self) -> None:
        """Shared first letter should extend prefix until unique."""
        from XRD.utils.path_manager import _build_peak_labels

        result = _build_peak_labels(
            [
                ("Bainite", "211"),
                ("BCC", "200"),
            ]
        )
        assert result == ["Ba211", "BC200"]

    def test_single_peak(self) -> None:
        """Single peak should return bare miller index."""
        from XRD.utils.path_manager import _build_peak_labels

        result = _build_peak_labels([("Austenite", "111")])
        assert result == ["111"]


class TestGenerateZarrParamsString:
    """Tests for Zarr parameter string generation."""

    def test_single_phase_format(self) -> None:
        """Single phase should produce bare miller indices."""
        from XRD.utils.path_manager import generate_zarr_params_string

        result = generate_zarr_params_string(
            sample="Sample1",
            setting="Setting1",
            stage="EX",
            peaks=[("Martensite", "211"), ("Martensite", "200"), ("Martensite", "110")],
            timestamp="143022",
        )

        assert result == "Sample1_Setting1_EX_211-200-110_143022"

    def test_multi_phase_format(self) -> None:
        """Multiple phases should produce prefixed miller indices."""
        from XRD.utils.path_manager import generate_zarr_params_string

        result = generate_zarr_params_string(
            sample="Sample3",
            setting="Setting2",
            stage="EX",
            peaks=[("Austenite", "211"), ("Martensite", "200")],
            timestamp="120000",
        )

        assert result == "Sample3_Setting2_EX_A211-M200_120000"

    def test_generates_timestamp_if_none(self) -> None:
        """Test that timestamp is generated if not provided."""
        from XRD.utils.path_manager import generate_zarr_params_string

        result = generate_zarr_params_string(
            sample="SampleA",
            setting="Setting1",
            stage="IN",
            peaks=[("Martensite", "211"), ("Martensite", "200")],
            timestamp=None,
        )

        # Should contain a 6-digit timestamp at the end
        parts = result.split("_")
        last_part = parts[-1]
        assert len(last_part) == 6
        assert last_part.isdigit()


class TestGenerateIntensityParamsString:
    """Tests for intensity parameter string generation."""

    def test_basic_format(self) -> None:
        """Test basic intensity params format."""
        from XRD.utils.path_manager import generate_intensity_params_string

        result = generate_intensity_params_string(
            sample="Sample1", setting="Setting1", stage="EX", timestamp="100000"
        )

        assert result == "Sample1_Setting1_EX_100000"

    def test_no_peaks_info(self) -> None:
        """Test that intensity params don't include peak info."""
        from XRD.utils.path_manager import generate_intensity_params_string

        result = generate_intensity_params_string(
            sample="Sample2", setting="Setting1", stage="EX", timestamp="120000"
        )

        assert "peaks" not in result
        assert "bkg" not in result
        assert "211" not in result


class TestGenerateAnalysisFilename:
    """Tests for analysis filename generation."""

    def test_basic_format(self) -> None:
        """Test basic analysis filename format."""
        from XRD.utils.path_manager import generate_analysis_filename

        result = generate_analysis_filename(
            peak_name="Martensite",
            peak_miller="211",
            graph_mode="Robust",
            color_mode="Viridis",
            frame_range=(0, 100),
            timestamp="143022",
            extension="tiff",
        )

        assert result.startswith("Martensite211-")
        assert "Robust" in result
        assert "Viridis" in result
        assert result.endswith(".tiff")
        assert "143022" in result

    def test_locked_limits_included(self) -> None:
        """Test that locked limits are included when non-zero."""
        from XRD.utils.path_manager import generate_analysis_filename

        result = generate_analysis_filename(
            peak_name="Austenite",
            peak_miller="200",
            graph_mode="Robust",
            color_mode="Plasma",
            locked_lims=(0.002, 0.005),
            frame_range=(0, 50),
            timestamp="120000",
        )

        assert "0.0l2t" in result  # 0.002 rounded to 1 decimal = 0.0
        assert "0.0u2t" in result

    def test_locked_limits_excluded_when_zero(self) -> None:
        """Test that locked limits are excluded when zero."""
        from XRD.utils.path_manager import generate_analysis_filename

        result = generate_analysis_filename(
            peak_name="Test",
            peak_miller="111",
            graph_mode="Normal",
            color_mode="Viridis",
            locked_lims=(0.0, 0.0),
            frame_range=(0, 100),
            timestamp="120000",
        )

        assert "l2t" not in result
        assert "u2t" not in result

    def test_dataset_id_included(self) -> None:
        """Test that dataset ID is included when provided."""
        from XRD.utils.path_manager import generate_analysis_filename

        result = generate_analysis_filename(
            peak_name="Test",
            peak_miller="111",
            graph_mode="Robust",
            color_mode="Viridis",
            frame_range=(0, 100),
            dataset_id="a1b2c3d4",
            timestamp="120000",
        )

        assert "DSa1b2c3d4" in result

    def test_all_frames_format(self) -> None:
        """Test frame range with -1 end produces 'allfr'."""
        from XRD.utils.path_manager import generate_analysis_filename

        result = generate_analysis_filename(
            peak_name="Test",
            peak_miller="111",
            graph_mode="Robust",
            color_mode="Viridis",
            frame_range=(0, -1),
            timestamp="120000",
        )

        assert "allfr" in result


# =============================================================================
# Test Path Generation Functions
# =============================================================================


class TestDataPathGeneration:
    """Tests for data path generation functions."""

    def test_get_data_path(self) -> None:
        """Test basic data path generation."""
        from XRD.utils.path_manager import get_data_path

        result = get_data_path("/home/user", "Oct2025", "SampleA", "IN")

        # Normalize for cross-platform
        expected = os.path.join("/home/user", "Data", "Oct2025", "SampleA", "IN")
        assert result == expected

    def test_get_images_path(self) -> None:
        """Test images path generation."""
        from XRD.utils.path_manager import get_images_path

        result = get_images_path("/home/user", "Oct2025", "SampleA", "EX")

        expected = os.path.join("/home/user", "Data", "Oct2025", "SampleA", "EX", "Images")
        assert result == expected

    def test_get_refs_path(self) -> None:
        """Test refs path generation."""
        from XRD.utils.path_manager import get_refs_path

        result = get_refs_path("/home/user", "Oct2025", "SampleA", "EX")

        expected = os.path.join("/home/user", "Data", "Oct2025", "SampleA", "EX", "Refs")
        assert result == expected


class TestProcessedPathGeneration:
    """Tests for processed data path generation."""

    def test_get_processed_base_path_with_datestamp(self) -> None:
        """Test processed base path with explicit datestamp."""
        from XRD.utils.path_manager import get_processed_base_path

        result = get_processed_base_path("/home/user", "SampleA", "2025-10-22")

        expected = os.path.join("/home/user", "Processed", "2025-10-22", "SampleA")
        assert result == expected

    def test_get_processed_base_path_generates_datestamp(self) -> None:
        """Test processed base path generates current datestamp if None."""
        from XRD.utils.path_manager import get_datestamp, get_processed_base_path

        result = get_processed_base_path("/home/user", "SampleA", None)
        current_date = get_datestamp()

        expected = os.path.join("/home/user", "Processed", current_date, "SampleA")
        assert result == expected

    def test_get_zarr_path(self) -> None:
        """Test Zarr path generation."""
        from XRD.utils.path_manager import get_zarr_path

        result = get_zarr_path("/home/user", "SampleA", "180deg-36bins-0sf-100efr", "2025-10-22")

        expected = os.path.join(
            "/home/user", "Processed", "2025-10-22", "SampleA", "Zarr", "180deg-36bins-0sf-100efr"
        )
        assert result == expected

    def test_get_intensity_path(self) -> None:
        """Test intensity path generation."""
        from XRD.utils.path_manager import get_intensity_path

        result = get_intensity_path("/home/user", "SampleA", "180deg-36bins-test", "2025-10-22")

        expected = os.path.join(
            "/home/user", "Processed", "2025-10-22", "SampleA", "Intensity", "180deg-36bins-test"
        )
        assert result == expected


class TestAnalysisPathGeneration:
    """Tests for analysis path generation."""

    def test_get_analysis_path_with_datestamp(self) -> None:
        """Test analysis path with explicit datestamp."""
        from XRD.utils.path_manager import get_analysis_path

        result = get_analysis_path("/home/user", "SampleA", "2025-10-22")

        expected = os.path.join("/home/user", "Analysis", "2025-10-22", "SampleA")
        assert result == expected

    def test_get_analysis_path_generates_datestamp(self) -> None:
        """Test analysis path generates current datestamp if None."""
        from XRD.utils.path_manager import get_analysis_path, get_datestamp

        result = get_analysis_path("/home/user", "SampleA", None)
        current_date = get_datestamp()

        expected = os.path.join("/home/user", "Analysis", current_date, "SampleA")
        assert result == expected

    def test_get_analysis_metadata_path(self) -> None:
        """Test analysis metadata path generation."""
        from XRD.utils.path_manager import get_analysis_metadata_path

        result = get_analysis_metadata_path("/home/user", "SampleA", "2025-10-22")

        expected = os.path.join(
            "/home/user", "Analysis", "2025-10-22", "SampleA", "analysis_metadata.json"
        )
        assert result == expected


class TestParamsPathGeneration:
    """Tests for params path generation."""

    def test_get_params_base_path(self) -> None:
        """Test params base path."""
        from XRD.utils.path_manager import get_params_base_path

        result = get_params_base_path("/home/user")

        expected = os.path.join("/home/user", "Params")
        assert result == expected

    def test_get_recipes_path(self) -> None:
        """Test recipes path."""
        from XRD.utils.path_manager import get_recipes_path

        result = get_recipes_path("/home/user")

        expected = os.path.join("/home/user", "Params", "recipes")
        assert result == expected

    def test_get_processed_recipes_path(self) -> None:
        """Test processed recipes path."""
        from XRD.utils.path_manager import get_processed_recipes_path

        result = get_processed_recipes_path("/home/user")

        expected = os.path.join("/home/user", "Params", "recipes", "processed")
        assert result == expected

    def test_get_analyzer_params_path(self) -> None:
        """Test analyzer params path."""
        from XRD.utils.path_manager import get_analyzer_params_path

        result = get_analyzer_params_path("/home/user")

        expected = os.path.join("/home/user", "Params", "analyzer")
        assert result == expected


# =============================================================================
# Test Directory Utilities
# =============================================================================


class TestDirectoryUtilities:
    """Tests for directory creation and management utilities."""

    def test_ensure_directory_exists_creates_dir(self, tmp_path: Path) -> None:
        """Test that ensure_directory_exists creates directory."""
        from XRD.utils.path_manager import ensure_directory_exists

        new_dir = tmp_path / "new" / "nested" / "dir"
        assert not new_dir.exists()

        result = ensure_directory_exists(str(new_dir))

        assert new_dir.exists()
        assert result == str(new_dir)

    def test_ensure_directory_exists_idempotent(self, tmp_path: Path) -> None:
        """Test that ensure_directory_exists is idempotent (safe to call twice)."""
        from XRD.utils.path_manager import ensure_directory_exists

        existing_dir = tmp_path / "existing"
        existing_dir.mkdir()

        # Should not raise
        result = ensure_directory_exists(str(existing_dir))

        assert existing_dir.exists()
        assert result == str(existing_dir)

    def test_create_standard_structure(self, tmp_path: Path) -> None:
        """Test that create_standard_structure creates all required directories."""
        from XRD.utils.path_manager import create_standard_structure

        home_dir = tmp_path / "workspace"
        home_dir.mkdir()

        create_standard_structure(str(home_dir))

        # Verify all directories exist
        assert (home_dir / "Data").exists()
        assert (home_dir / "Analysis").exists()
        assert (home_dir / "Processed").exists()
        assert (home_dir / "Params" / "recipes").exists()
        assert (home_dir / "Params" / "recipes" / "processed").exists()
        assert (home_dir / "Params" / "analyzer").exists()


# =============================================================================
# Test Metadata Management
# =============================================================================


class TestMetadataManagement:
    """Tests for analysis metadata management."""

    def test_update_analysis_metadata_creates_file(self, tmp_path: Path) -> None:
        """Test that update_analysis_metadata creates metadata file."""
        from XRD.utils.path_manager import update_analysis_metadata

        analysis_dir = tmp_path / "analysis"

        update_analysis_metadata(
            analysis_dir=str(analysis_dir),
            dataset_id="abc12345",
            zarr_path="/path/to/zarr",
            analysis_file="test_plot.tiff",
        )

        metadata_path = analysis_dir / "analysis_metadata.json"
        assert metadata_path.exists()

    def test_update_analysis_metadata_content(self, tmp_path: Path) -> None:
        """Test metadata file content."""
        from XRD.utils.path_manager import update_analysis_metadata

        analysis_dir = tmp_path / "analysis"

        update_analysis_metadata(
            analysis_dir=str(analysis_dir),
            dataset_id="abc12345",
            zarr_path="/path/to/zarr",
            analysis_file="test_plot.tiff",
        )

        metadata_path = analysis_dir / "analysis_metadata.json"
        with open(metadata_path) as f:
            metadata = json.load(f)

        assert "created" in metadata
        assert "datasets" in metadata
        assert "analyses" in metadata
        assert "abc12345" in metadata["datasets"]
        assert metadata["datasets"]["abc12345"]["zarr_path"] == "/path/to/zarr"

    def test_update_analysis_metadata_appends(self, tmp_path: Path) -> None:
        """Test that multiple updates append correctly."""
        from XRD.utils.path_manager import update_analysis_metadata

        analysis_dir = tmp_path / "analysis"

        # First update
        update_analysis_metadata(
            analysis_dir=str(analysis_dir),
            dataset_id="dataset1",
            zarr_path="/path/to/zarr1",
            analysis_file="plot1.tiff",
        )

        # Second update with different dataset
        update_analysis_metadata(
            analysis_dir=str(analysis_dir),
            dataset_id="dataset2",
            zarr_path="/path/to/zarr2",
            analysis_file="plot2.tiff",
        )

        metadata_path = analysis_dir / "analysis_metadata.json"
        with open(metadata_path) as f:
            metadata = json.load(f)

        assert len(metadata["datasets"]) == 2
        assert len(metadata["analyses"]) == 2
        assert "dataset1" in metadata["datasets"]
        assert "dataset2" in metadata["datasets"]


# =============================================================================
# Test Path Scanning
# =============================================================================


class TestPathScanning:
    """Tests for path scanning utilities."""

    def test_find_zarr_datasets_empty_dir(self, tmp_path: Path) -> None:
        """Test find_zarr_datasets with empty directory."""
        from XRD.utils.path_manager import find_zarr_datasets

        result = find_zarr_datasets(str(tmp_path))

        assert result == []

    def test_find_zarr_datasets_no_processed_dir(self, tmp_path: Path) -> None:
        """Test find_zarr_datasets when Processed doesn't exist."""
        from XRD.utils.path_manager import find_zarr_datasets

        home_dir = tmp_path / "workspace"
        home_dir.mkdir()

        result = find_zarr_datasets(str(home_dir))

        assert result == []

    def test_find_zarr_datasets_finds_valid_dataset(self, tmp_path: Path) -> None:
        """Test find_zarr_datasets finds valid Zarr datasets."""
        from XRD.utils.path_manager import find_zarr_datasets

        # Create structure: Processed/2025-10-22/A1/Zarr/params-string/metadata.json
        home_dir = tmp_path / "workspace"
        zarr_dir = home_dir / "Processed" / "2025-10-22" / "SampleA" / "Zarr" / "180deg-36bins"
        zarr_dir.mkdir(parents=True)

        # Create metadata.json to mark as valid
        metadata_path = zarr_dir / "metadata.json"
        metadata_path.write_text('{"n_peaks": 3}')

        result = find_zarr_datasets(str(home_dir))

        assert len(result) == 1
        assert result[0]["sample"] == "SampleA"
        assert result[0]["date"] == "2025-10-22"
        assert result[0]["params_string"] == "180deg-36bins"

    def test_find_zarr_datasets_filters_by_sample(self, tmp_path: Path) -> None:
        """Test find_zarr_datasets sample filter."""
        from XRD.utils.path_manager import find_zarr_datasets

        home_dir = tmp_path / "workspace"

        # Create two samples
        for sample in ["SampleA", "SampleC"]:
            zarr_dir = home_dir / "Processed" / "2025-10-22" / sample / "Zarr" / "params"
            zarr_dir.mkdir(parents=True)
            (zarr_dir / "metadata.json").write_text("{}")

        # Filter to A1 only
        result = find_zarr_datasets(str(home_dir), sample="SampleA")

        assert len(result) == 1
        assert result[0]["sample"] == "SampleA"

    def test_find_zarr_datasets_filters_by_date(self, tmp_path: Path) -> None:
        """Test find_zarr_datasets date filter."""
        from XRD.utils.path_manager import find_zarr_datasets

        home_dir = tmp_path / "workspace"

        # Create two dates
        for date in ["2025-10-22", "2025-10-23"]:
            zarr_dir = home_dir / "Processed" / date / "SampleA" / "Zarr" / "params"
            zarr_dir.mkdir(parents=True)
            (zarr_dir / "metadata.json").write_text("{}")

        # Filter to specific date
        result = find_zarr_datasets(str(home_dir), datestamp="2025-10-22")

        assert len(result) == 1
        assert result[0]["date"] == "2025-10-22"
