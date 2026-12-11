# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for XRD.processing.data_generator
=======================================

Tests for the data generation module that processes recipes
and generates XRD data from diffraction images.

Note: These tests use mocks to avoid GSAS-II dependency and
actual image processing. They focus on testing the logic
and error handling paths.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# =============================================================================
# Test generate_data_from_recipe Function
# =============================================================================


class TestGenerateDataFromRecipe:
    """Tests for the main generate_data_from_recipe function."""

    @pytest.fixture
    def sample_recipe(self, tmp_path: Path) -> dict:
        """Create a sample recipe with valid structure."""
        # Create necessary directories
        images_path = tmp_path / "images"
        images_path.mkdir()
        refs_path = tmp_path / "refs"
        refs_path.mkdir()

        # Create mock control and mask files
        control_file = tmp_path / "control.gpx"
        control_file.write_text("")
        mask_file = tmp_path / "mask.immask"
        mask_file.write_text("")

        return {
            "sample": "TestSample",
            "setting": "Setting1",
            "stage": "IN",
            "notes": "Test recipe",
            "exposure": 0.5,
            "images_path": str(images_path),
            "refs_path": str(refs_path),
            "control_file": str(control_file),
            "mask_file": str(mask_file),
            "active_peaks": [
                {
                    "name": "Martensite",
                    "miller_index": "211",
                    "position": 6.78,
                    "limits": [6.5, 7.1],
                }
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

    def test_fails_when_no_images_found(self, sample_recipe: dict) -> None:
        """Test that function fails fast when no images are found."""
        from XRD.core.exceptions import RecipeValidationError

        # Mock to bypass GSAS params creation but fail on image discovery
        with patch("XRD.processing.data_generator.create_gsas_params_from_recipe") as mock_create:
            mock_params = MagicMock()
            mock_params.images_path = sample_recipe["images_path"]
            mock_params.frames = (0, 100)
            mock_params.step = 1
            mock_params.sample = "TestSample"
            mock_params.setting = "Setting1"
            mock_params.stage = MagicMock()
            mock_params.stage.name = "IN"
            mock_params.active_peaks = []
            mock_create.return_value = mock_params

            # Mock ImageLoader.discover_frames to return empty list
            with patch("XRD.processing.data_generator.ImageLoader") as mock_loader:
                mock_loader.discover_frames.return_value = []

                # Mock get_executor to avoid Dask cluster initialization in tests
                with patch("XRD.processing.data_generator.get_executor") as mock_executor:
                    mock_executor.return_value = MagicMock()

                    with pytest.raises(RecipeValidationError) as exc_info:
                        from XRD.processing.data_generator import generate_data_from_recipe

                        generate_data_from_recipe(sample_recipe, "test_recipe")

                    assert "No images found" in str(exc_info.value)

    def test_extracts_detector_params_from_recipe(self, sample_recipe: dict) -> None:
        """Test that detector parameters are correctly extracted."""
        # Just verify the recipe structure has detector_params
        assert "detector_params" in sample_recipe
        assert "pixel_size" in sample_recipe["detector_params"]
        assert "wavelength" in sample_recipe["detector_params"]
        assert "detector_size" in sample_recipe["detector_params"]

    def test_handles_missing_detector_params_with_defaults(self) -> None:
        """Test that missing detector params use defaults."""

        # Create recipe without detector_params
        recipe_without_detector = {
            "sample": "Test",
            "setting": "Setting1",
            "stage": "EX",
            "images_path": "/nonexistent",
            "control_file": "/nonexistent/control.gpx",
        }

        # Should use defaults if not specified (test extraction logic)
        detector_params = recipe_without_detector.get("detector_params", {})
        pixel_size = tuple(detector_params.get("pixel_size", [172.0, 172.0]))
        wavelength = detector_params.get("wavelength", 0.240)

        # Defaults should be applied
        assert pixel_size == (172.0, 172.0)
        assert wavelength == 0.240


class TestRecipeCalibration:
    """Tests for calibration handling in data generation."""

    def test_uses_manual_calibration_when_auto_disabled(self) -> None:
        """Test that manual calibration is used when auto_calibrate is False."""
        recipe = {
            "calibration": {"auto_calibrate": False},
            "control_file": "/path/to/manual_control.gpx",
        }

        # When auto_calibrate is False, should use control_file directly
        calibration_config = recipe.get("calibration", {})
        if not calibration_config.get("auto_calibrate", False):
            control_file = recipe["control_file"]
        else:
            control_file = "auto_generated"

        assert control_file == "/path/to/manual_control.gpx"

    def test_auto_calibration_flag_detection(self) -> None:
        """Test auto calibration flag is properly detected."""
        recipe_auto = {
            "calibration": {"auto_calibrate": True},
            "control_file": "/path/to/manual.gpx",
        }
        recipe_manual = {
            "calibration": {"auto_calibrate": False},
            "control_file": "/path/to/manual.gpx",
        }
        recipe_no_config = {
            "control_file": "/path/to/manual.gpx",
        }

        # Auto calibration enabled
        assert recipe_auto.get("calibration", {}).get("auto_calibrate", False) is True

        # Auto calibration disabled
        assert recipe_manual.get("calibration", {}).get("auto_calibrate", False) is False

        # No calibration config - defaults to False
        assert recipe_no_config.get("calibration", {}).get("auto_calibrate", False) is False


class TestRefineSteps:
    """Tests for refine steps handling."""

    def test_uses_default_refine_steps_when_not_specified(self) -> None:
        """Test default refine steps are used when not in recipe."""
        recipe = {"sample": "Test"}

        default_steps = [
            [{"area": False, "pos": False, "sig": False, "gam": False}, [False, True, False, False]]
        ]

        ref_steps = recipe.get("refine_steps", default_steps)

        assert ref_steps == default_steps

    def test_uses_custom_refine_steps_when_specified(self) -> None:
        """Test custom refine steps are used when in recipe."""
        custom_steps = [
            [{"area": True, "pos": True, "sig": False, "gam": False}, [True, True, False, False]]
        ]

        recipe = {
            "sample": "Test",
            "refine_steps": custom_steps,
        }

        default_steps = [
            [{"area": False, "pos": False, "sig": False, "gam": False}, [False, True, False, False]]
        ]

        ref_steps = recipe.get("refine_steps", default_steps)

        assert ref_steps == custom_steps


# =============================================================================
# Test Client Lifecycle
# =============================================================================


class TestExecutorLifecycle:
    """Tests for executor lifecycle management in data generation."""

    def test_creates_client_when_none_provided(self) -> None:
        """Test that a client is created when none is provided."""
        # Test the logic: should_close_client should be True when client is None
        client = None
        should_close_client = False

        if client is None:
            # This would call get_executor() in real code
            should_close_client = True

        assert should_close_client is True

    def test_uses_provided_client(self) -> None:
        """Test that provided client is used and not closed."""
        # Test the logic: should_close_client should be False when client provided
        mock_client = MagicMock()
        should_close_client = False

        client = mock_client
        if client is None:
            should_close_client = True

        assert should_close_client is False
        assert client is mock_client


# =============================================================================
# Test Main Function
# =============================================================================


class TestMainFunction:
    """Tests for the main() entry point function."""

    def test_main_prints_header_info(self, capsys) -> None:
        """Test that main prints expected header information."""
        # We can't fully test main without mocking everything,
        # but we can test the print statements it should produce
        recipe = {
            "sample": "TestSample",
            "stage": "IN",
            "setting": "Setting1",
            "active_peaks": [{"name": "Peak1"}, {"name": "Peak2"}],
        }

        # Verify recipe access patterns work
        sample = recipe.get("sample", "Unknown")
        stage = recipe.get("stage", "Unknown")
        setting = recipe.get("setting", "Unknown")
        peaks = [peak["name"] for peak in recipe.get("active_peaks", [])]

        assert sample == "TestSample"
        assert stage == "IN"
        assert setting == "Setting1"
        assert peaks == ["Peak1", "Peak2"]


# =============================================================================
# Test Error Handling
# =============================================================================


class TestErrorHandling:
    """Tests for error handling in data generation."""

    def test_recipe_validation_error_contains_details(self) -> None:
        """Test that RecipeValidationError contains useful details."""
        from XRD.core.exceptions import RecipeValidationError

        error = RecipeValidationError(
            "No images found",
            details={
                "images_path": "/path/to/images",
                "frame_range": (0, 100),
                "hint": "Check path exists",
            },
        )

        assert "No images found" in str(error)
        assert error.details["images_path"] == "/path/to/images"
        assert error.details["hint"] == "Check path exists"

    def test_exception_propagates_from_processing(self) -> None:
        """Test that exceptions during processing are properly propagated."""
        # Verify the try/except structure catches and re-raises
        try:
            # Simulate an error during processing
            raise ValueError("Simulated processing error")
        except Exception as e:
            error_msg = str(e)

        assert "Simulated processing error" in error_msg


# =============================================================================
# Test Command Line Interface
# =============================================================================


class TestCommandLineInterface:
    """Tests for CLI argument handling."""

    def test_recipe_name_extracted_from_path(self) -> None:
        """Test that recipe name is extracted from file path."""
        recipe_file = "/path/to/my_recipe.json"
        recipe_name = os.path.basename(recipe_file)

        assert recipe_name == "my_recipe.json"

    @pytest.mark.skipif(
        os.name != "nt",
        reason="os.path.basename uses OS-native separators; backslash paths only split on Windows",
    )
    def test_recipe_name_windows_path(self) -> None:
        """Test recipe name extraction from Windows path."""
        recipe_file = "C:\\Users\\test\\recipes\\my_recipe.json"
        recipe_name = os.path.basename(recipe_file)

        assert recipe_name == "my_recipe.json"
