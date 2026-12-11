# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for RecipeValidator
========================
"""
from unittest.mock import patch

import pytest

from XRD.processing.recipe_validator import RecipeValidator


@pytest.fixture
def valid_recipe():
    return {
        "sample": "TestSample",
        "setting": "Speed",
        "stage": "EX",
        "control_file": "test.gpx",
        "mask_file": "test.immask",
        "images_path": "c:/images",
        "active_peaks": [
            {"name": "Peak1", "miller_index": "111", "position": 5.0, "limits": [4.8, 5.2]}
        ],
        "az_start": 0,
        "az_end": 360,
        "frame_start": 0,
        "frame_end": 100,
        "spacing": 5,
        "step": 1,
    }


def test_validate_structure_success(valid_recipe):
    validator = RecipeValidator(valid_recipe)
    validator.validate_structure()  # Should not raise


def test_missing_field(valid_recipe):
    del valid_recipe["sample"]
    validator = RecipeValidator(valid_recipe)
    with pytest.raises(ValueError, match="Missing required field 'sample'"):
        validator.validate_structure()


def test_missing_active_peaks(valid_recipe):
    valid_recipe["active_peaks"] = []
    validator = RecipeValidator(valid_recipe)
    with pytest.raises(ValueError, match="at least one active peak"):
        validator.validate_structure()


def test_invalid_frame_range(valid_recipe):
    valid_recipe["frame_start"] = 100
    valid_recipe["frame_end"] = 50
    validator = RecipeValidator(valid_recipe)
    with pytest.raises(ValueError, match="Invalid frame range"):
        validator.validate_logic()


def test_invalid_wavelength(valid_recipe):
    valid_recipe["detector_params"] = {"wavelength": -1.0}
    validator = RecipeValidator(valid_recipe)
    with pytest.raises(ValueError, match="Invalid wavelength"):
        validator.validate_logic()


@patch("os.path.exists")
@patch("os.path.isdir")
@patch("os.path.isfile")
def test_validate_paths_success(mock_isfile, mock_isdir, mock_exists, valid_recipe):
    mock_exists.return_value = True
    mock_isdir.return_value = True
    mock_isfile.return_value = True

    validator = RecipeValidator(valid_recipe)
    validator.validate_paths()  # Should not raise


@patch("os.path.exists")
def test_validate_paths_missing_images(mock_exists, valid_recipe):
    mock_exists.return_value = False
    validator = RecipeValidator(valid_recipe)

    # We expect RecipeValidationError (need to import it or check base class)
    # Since we didn't mock imported exception, let's just check it raises Exception
    with pytest.raises(Exception) as excinfo:
        validator.validate_paths()
    assert "images_path does not exist" in str(excinfo.value)
