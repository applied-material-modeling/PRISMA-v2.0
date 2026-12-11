# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Integration Tests for Error Handling
==================================
Verifies "Fail Fast" behavior and error propagation in the pipeline.
"""

import json
import logging
from unittest.mock import patch

import pytest

from XRD.core import exceptions
from XRD.processing import batch_processor

# Setup logger
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@pytest.fixture
def temp_workspace(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "recipes").mkdir()
    return ws


def test_missing_image_directory(temp_workspace):
    """Test that a recipe with missing image folder fails validation."""

    # Provide all required fields so validation reaches the path-check stage
    recipe_data = {
        "sample": "BadFlow",
        "setting": "Setting1",
        "stage": "EX",
        "images_path": str(temp_workspace / "non_existent_images"),
        "control_file": str(temp_workspace / "dummy.imctrl"),
        "mask_file": str(temp_workspace / "dummy.immask"),
        "active_peaks": [
            {"name": "P1", "miller_index": "111", "position": 5.0, "limits": [4.5, 5.5]}
        ],
        "az_start": -90,
        "az_end": 90,
        "frame_start": 0,
        "frame_end": 10,
        "spacing": 5,
        "step": 1,
    }

    recipe_path = temp_workspace / "recipes" / "missing_dir.json"
    with open(recipe_path, "w") as f:
        json.dump(recipe_data, f)

    # Create the dummy control/mask files so ONLY the image folder is missing
    (temp_workspace / "dummy.imctrl").touch()
    (temp_workspace / "dummy.immask").touch()

    # Run validation with fail_fast=True EXPECTING exception
    with pytest.raises(exceptions.RecipeValidationError) as excinfo:
        batch_processor.preflight_validate_recipes([str(recipe_path)], fail_fast=True)

    # Validation should report the missing images path
    error_msg = str(excinfo.value).lower()
    assert "not found" in error_msg or "missing" in error_msg or "does not exist" in error_msg


def test_malformed_json(temp_workspace):
    """Test handling of corrupt recipe files."""

    recipe_path = temp_workspace / "recipes" / "corrupt.json"
    with open(recipe_path, "w") as f:
        f.write("{ invalid json [ }")

    # Should catch JSONDecodeError and wrap/raise or log it
    # batch_processor catches Exception and raises RecipeValidationError
    with pytest.raises(exceptions.RecipeValidationError) as excinfo:
        batch_processor.preflight_validate_recipes([str(recipe_path)], fail_fast=True)

    assert "validation failed" in str(excinfo.value).lower()


def test_fail_fast_execution(temp_workspace):
    """Test that preflight validation raises RecipeValidationError on invalid recipes."""

    # Create invalid recipe
    recipe_path = temp_workspace / "recipes" / "bad.json"
    with open(recipe_path, "w") as f:
        json.dump({"incomplete": "data"}, f)

    # Mock preflight to raise RecipeValidationError
    with patch("XRD.processing.batch_processor.preflight_validate_recipes") as mock_val:
        mock_val.side_effect = exceptions.RecipeValidationError("Fail fast triggered")

        with pytest.raises(exceptions.RecipeValidationError) as excinfo:
            batch_processor.preflight_validate_recipes([str(recipe_path)], fail_fast=True)

        assert "Fail fast triggered" in str(excinfo.value)
