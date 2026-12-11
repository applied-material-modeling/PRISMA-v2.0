# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for XRD.processing.recipes module
=======================================

Tests for recipe validation, loading, and GSASParams conversion.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest


class TestValidateRecipe:
    """Tests for validate_recipe function."""

    def test_valid_recipe_passes(self, sample_recipe_data: dict[str, Any]) -> None:
        """Valid recipe should pass validation without errors."""
        from XRD.processing.recipes import validate_recipe

        # Should not raise
        validate_recipe(sample_recipe_data)

    def test_missing_required_field_raises(self, sample_recipe_data: dict[str, Any]) -> None:
        """Missing required field should raise ValueError."""
        from XRD.processing.recipes import validate_recipe

        del sample_recipe_data["sample"]

        with pytest.raises(ValueError, match="Missing required field 'sample'"):
            validate_recipe(sample_recipe_data)

    def test_missing_images_path_raises(self, sample_recipe_data: dict[str, Any]) -> None:
        """Missing images_path should raise ValueError."""
        from XRD.processing.recipes import validate_recipe

        del sample_recipe_data["images_path"]

        with pytest.raises(ValueError, match="images_path"):
            validate_recipe(sample_recipe_data)

    def test_empty_active_peaks_raises(self, sample_recipe_data: dict[str, Any]) -> None:
        """Empty active_peaks list should raise ValueError."""
        from XRD.processing.recipes import validate_recipe

        sample_recipe_data["active_peaks"] = []

        with pytest.raises(ValueError, match="at least one active peak"):
            validate_recipe(sample_recipe_data)

    def test_invalid_frame_range_raises(self, sample_recipe_data: dict[str, Any]) -> None:
        """frame_start > frame_end should raise ValueError."""
        from XRD.processing.recipes import validate_recipe

        sample_recipe_data["frame_start"] = 100
        sample_recipe_data["frame_end"] = 50

        with pytest.raises(ValueError, match="Invalid frame range"):
            validate_recipe(sample_recipe_data)

    def test_frame_end_minus_one_allowed(self, sample_recipe_data: dict[str, Any]) -> None:
        """frame_end = -1 (process all) should be allowed."""
        from XRD.processing.recipes import validate_recipe

        sample_recipe_data["frame_end"] = -1

        # Should not raise
        validate_recipe(sample_recipe_data)

    def test_invalid_azimuth_range_raises(self, sample_recipe_data: dict[str, Any]) -> None:
        """az_start >= az_end should raise ValueError."""
        from XRD.processing.recipes import validate_recipe

        sample_recipe_data["az_start"] = 90
        sample_recipe_data["az_end"] = -90

        with pytest.raises(ValueError, match="Invalid azimuth range"):
            validate_recipe(sample_recipe_data)

    def test_invalid_exposure_raises(self, sample_recipe_data: dict[str, Any]) -> None:
        """Non-numeric exposure should raise ValueError."""
        from XRD.processing.recipes import validate_recipe

        sample_recipe_data["exposure"] = "not_a_number"

        with pytest.raises(ValueError, match="Invalid exposure"):
            validate_recipe(sample_recipe_data)

    def test_invalid_wavelength_raises(self, sample_recipe_data: dict[str, Any]) -> None:
        """Invalid wavelength should raise ValueError."""
        from XRD.processing.recipes import validate_recipe

        sample_recipe_data["detector_params"]["wavelength"] = -1.0

        with pytest.raises(ValueError, match="Invalid wavelength"):
            validate_recipe(sample_recipe_data)


class TestLoadRecipeFromFile:
    """Tests for load_recipe_from_file function."""

    def test_load_valid_recipe(self, tmp_path: Path, sample_recipe_data: dict[str, Any]) -> None:
        """Loading a valid recipe file should return recipe dict."""
        from XRD.processing.recipes import load_recipe_from_file

        recipe_path = tmp_path / "test_recipe.json"
        recipe_path.write_text(json.dumps(sample_recipe_data))

        result = load_recipe_from_file(str(recipe_path))

        assert result["sample"] == "TestSample"
        assert result["setting"] == "Setting1"
        assert len(result["active_peaks"]) == 3

    def test_load_nonexistent_file_raises(self, tmp_path: Path) -> None:
        """Loading nonexistent file should raise FileNotFoundError."""
        from XRD.processing.recipes import load_recipe_from_file

        with pytest.raises(FileNotFoundError):
            load_recipe_from_file(str(tmp_path / "nonexistent.json"))

    def test_load_invalid_recipe_raises(self, tmp_path: Path) -> None:
        """Loading invalid recipe should raise ValueError."""
        from XRD.processing.recipes import load_recipe_from_file

        recipe_path = tmp_path / "invalid_recipe.json"
        recipe_path.write_text(json.dumps({"only": "partial_data"}))

        with pytest.raises(ValueError):
            load_recipe_from_file(str(recipe_path))


class TestValidateRecipePaths:
    """Tests for validate_recipe_paths function (fail-fast path validation)."""

    def test_valid_paths_pass(self, tmp_path: Path, sample_recipe_data: dict[str, Any]) -> None:
        """Valid paths should pass validation."""
        from XRD.processing.recipes import validate_recipe_paths

        # Create actual directories and files
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        control_file = tmp_path / "control.gpx"
        control_file.touch()
        mask_file = tmp_path / "mask.immask"
        mask_file.touch()

        sample_recipe_data["images_path"] = str(images_dir)
        sample_recipe_data["control_file"] = str(control_file)
        sample_recipe_data["mask_file"] = str(mask_file)
        sample_recipe_data["refs_path"] = None

        # Should not raise
        validate_recipe_paths(sample_recipe_data)

    def test_missing_images_path_raises(self, sample_recipe_data: dict[str, Any]) -> None:
        """Missing images_path should raise RecipeValidationError."""
        from XRD.core.exceptions import RecipeValidationError
        from XRD.processing.recipes import validate_recipe_paths

        sample_recipe_data["images_path"] = "/nonexistent/path/to/images"

        with pytest.raises(RecipeValidationError, match="images_path does not exist"):
            validate_recipe_paths(sample_recipe_data)

    def test_images_path_not_directory_raises(
        self, tmp_path: Path, sample_recipe_data: dict[str, Any]
    ) -> None:
        """images_path that is a file (not directory) should raise."""
        from XRD.core.exceptions import RecipeValidationError
        from XRD.processing.recipes import validate_recipe_paths

        # Create a file instead of directory
        images_file = tmp_path / "images_file.txt"
        images_file.touch()
        sample_recipe_data["images_path"] = str(images_file)

        with pytest.raises(RecipeValidationError, match="is not a directory"):
            validate_recipe_paths(sample_recipe_data)

    def test_missing_control_file_raises(
        self, tmp_path: Path, sample_recipe_data: dict[str, Any]
    ) -> None:
        """Missing control_file should raise RecipeValidationError."""
        from XRD.core.exceptions import RecipeValidationError
        from XRD.processing.recipes import validate_recipe_paths

        images_dir = tmp_path / "images"
        images_dir.mkdir()
        sample_recipe_data["images_path"] = str(images_dir)
        sample_recipe_data["control_file"] = "/nonexistent/control.gpx"

        with pytest.raises(RecipeValidationError, match="control_file does not exist"):
            validate_recipe_paths(sample_recipe_data)

    def test_missing_mask_file_raises(
        self, tmp_path: Path, sample_recipe_data: dict[str, Any]
    ) -> None:
        """Missing mask_file should raise RecipeValidationError."""
        from XRD.core.exceptions import RecipeValidationError
        from XRD.processing.recipes import validate_recipe_paths

        images_dir = tmp_path / "images"
        images_dir.mkdir()
        control_file = tmp_path / "control.gpx"
        control_file.touch()
        sample_recipe_data["images_path"] = str(images_dir)
        sample_recipe_data["control_file"] = str(control_file)
        sample_recipe_data["mask_file"] = "/nonexistent/mask.immask"

        with pytest.raises(RecipeValidationError, match="mask_file does not exist"):
            validate_recipe_paths(sample_recipe_data)

    def test_missing_refs_path_raises(
        self, tmp_path: Path, sample_recipe_data: dict[str, Any]
    ) -> None:
        """Missing refs_path (when specified) should raise RecipeValidationError."""
        from XRD.core.exceptions import RecipeValidationError
        from XRD.processing.recipes import validate_recipe_paths

        images_dir = tmp_path / "images"
        images_dir.mkdir()
        control_file = tmp_path / "control.gpx"
        control_file.touch()
        mask_file = tmp_path / "mask.immask"
        mask_file.touch()

        sample_recipe_data["images_path"] = str(images_dir)
        sample_recipe_data["control_file"] = str(control_file)
        sample_recipe_data["mask_file"] = str(mask_file)
        sample_recipe_data["refs_path"] = "/nonexistent/refs"

        with pytest.raises(RecipeValidationError, match="refs_path does not exist"):
            validate_recipe_paths(sample_recipe_data)

    def test_empty_refs_path_passes(
        self, tmp_path: Path, sample_recipe_data: dict[str, Any]
    ) -> None:
        """Empty string refs_path should pass (refs are optional)."""
        from XRD.processing.recipes import validate_recipe_paths

        images_dir = tmp_path / "images"
        images_dir.mkdir()
        control_file = tmp_path / "control.gpx"
        control_file.touch()
        mask_file = tmp_path / "mask.immask"
        mask_file.touch()

        sample_recipe_data["images_path"] = str(images_dir)
        sample_recipe_data["control_file"] = str(control_file)
        sample_recipe_data["mask_file"] = str(mask_file)
        sample_recipe_data["refs_path"] = ""

        # Should not raise
        validate_recipe_paths(sample_recipe_data)

    def test_error_includes_helpful_details(self, sample_recipe_data: dict[str, Any]) -> None:
        """Error should include path_type and hint in details."""
        from XRD.core.exceptions import RecipeValidationError
        from XRD.processing.recipes import validate_recipe_paths

        bad_path = "/nonexistent/path/to/images"
        sample_recipe_data["images_path"] = bad_path

        with pytest.raises(RecipeValidationError) as exc_info:
            validate_recipe_paths(sample_recipe_data, recipe_path="test_recipe.json")

        assert exc_info.value.details["path_type"] == "images_path"
        assert exc_info.value.details["path"] == bad_path
        assert "hint" in exc_info.value.details


class TestCreateGsasParamsFromRecipe:
    """Tests for create_gsas_params_from_recipe function."""

    def test_creates_gsas_params(self, sample_recipe_data: dict[str, Any]) -> None:
        """Should create valid GSASParams from recipe dict."""
        from XRD.processing.recipes import create_gsas_params_from_recipe

        # Use validate_paths=False since we're testing parameter conversion, not paths
        params = create_gsas_params_from_recipe(sample_recipe_data, validate_paths=False)

        assert params.sample == "TestSample"
        assert params.setting == "Setting1"
        assert len(params.active_peaks) == 3

    def test_converts_peaks_correctly(self, sample_recipe_data: dict[str, Any]) -> None:
        """Peak data should be converted to PeakParams objects."""
        from XRD.processing.recipes import create_gsas_params_from_recipe

        params = create_gsas_params_from_recipe(sample_recipe_data, validate_paths=False)

        peak = params.active_peaks[0]
        assert peak.name == "Martensite"
        assert peak.miller_index == "211"
        assert peak.position == 6.78
        assert peak.limits == (6.5, 7.1)

    def test_converts_stage_enum(self, sample_recipe_data: dict[str, Any]) -> None:
        """Stage string should be converted to Stages enum."""
        from XRD.core.gsas_processing import Stages
        from XRD.processing.recipes import create_gsas_params_from_recipe

        params = create_gsas_params_from_recipe(sample_recipe_data, validate_paths=False)

        assert params.stage == Stages.EX

    def test_extracts_detector_params(self, sample_recipe_data: dict[str, Any]) -> None:
        """Detector parameters should be extracted correctly."""
        from XRD.processing.recipes import create_gsas_params_from_recipe

        params = create_gsas_params_from_recipe(sample_recipe_data, validate_paths=False)

        assert params.pixel_size == (172.0, 172.0)
        assert params.wavelength == 0.115079
        assert params.detector_size == (1475, 1679)

    def test_handles_numeric_exposure(self, sample_recipe_data: dict[str, Any]) -> None:
        """Numeric exposure value should be handled correctly."""
        from XRD.processing.recipes import create_gsas_params_from_recipe

        sample_recipe_data["exposure"] = 0.5

        params = create_gsas_params_from_recipe(sample_recipe_data, validate_paths=False)

        assert params.exposure == 0.5

    def test_handles_string_exposure(self, sample_recipe_data: dict[str, Any]) -> None:
        """String exposure value should be converted to float."""
        from XRD.processing.recipes import create_gsas_params_from_recipe

        sample_recipe_data["exposure"] = "0.5"

        params = create_gsas_params_from_recipe(sample_recipe_data, validate_paths=False)

        assert params.exposure == 0.5

    def test_empty_refs_path(self, sample_recipe_data: dict[str, Any]) -> None:
        """Empty refs_path should be converted to None."""
        from XRD.processing.recipes import create_gsas_params_from_recipe

        sample_recipe_data["refs_path"] = ""

        params = create_gsas_params_from_recipe(sample_recipe_data, validate_paths=False)

        assert params.refs_path is None

    def test_validates_paths_by_default(self, sample_recipe_data: dict[str, Any]) -> None:
        """Path validation should be enabled by default."""
        from XRD.core.exceptions import RecipeValidationError
        from XRD.processing.recipes import create_gsas_params_from_recipe

        # Default should validate paths, which will fail for mock paths
        with pytest.raises(RecipeValidationError, match="does not exist"):
            create_gsas_params_from_recipe(sample_recipe_data)

    def test_with_valid_paths(self, tmp_path: Path, sample_recipe_data: dict[str, Any]) -> None:
        """Should work with validate_paths=True when paths exist."""
        from XRD.processing.recipes import create_gsas_params_from_recipe

        # Create actual directories and files
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        control_file = tmp_path / "control.gpx"
        control_file.touch()
        mask_file = tmp_path / "mask.immask"
        mask_file.touch()

        sample_recipe_data["images_path"] = str(images_dir)
        sample_recipe_data["control_file"] = str(control_file)
        sample_recipe_data["mask_file"] = str(mask_file)
        sample_recipe_data["refs_path"] = None

        # Should work with path validation enabled
        params = create_gsas_params_from_recipe(sample_recipe_data, validate_paths=True)

        assert params.sample == "TestSample"
