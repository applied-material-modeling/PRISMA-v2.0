# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
P0-5 · recipe validation catches bad configs with clear, named errors
=====================================================================
Targets XRD.processing.recipe_validator.RecipeValidator (structure + logic) and
the XRD.processing.recipes.validate_recipe wrapper. Fail-fast validation is the
first line of defense against corrupt/incomplete recipes reaching the pipeline.

Two FINDINGS are pinned here (current behavior, flagged as gaps):
- ``spacing == 0`` passes validation (only ``spacing > total_angle`` is checked),
  yet it divides by zero downstream in XRDDataset._azimuth_to_index / set_frame_data.
- ``frame_end`` values other than -1 are only rejected via the ``start > end``
  check, not as an invalid sentinel in their own right.
"""

from __future__ import annotations

import copy

import pytest

from XRD.core import exceptions
from XRD.processing.recipe_validator import RecipeValidator
from XRD.processing.recipes import validate_recipe


class TestRequiredFields:
    @pytest.mark.parametrize("field", RecipeValidator.REQUIRED_FIELDS)
    def test_missing_required_field_named_in_error(self, sample_recipe_data, field):
        recipe = copy.deepcopy(sample_recipe_data)
        del recipe[field]
        with pytest.raises(ValueError, match=field):
            RecipeValidator(recipe).validate_structure()

    def test_missing_images_path_rejected(self, sample_recipe_data):
        recipe = copy.deepcopy(sample_recipe_data)
        recipe.pop("images_path", None)
        recipe.pop("image_folder", None)
        with pytest.raises(ValueError, match="images_path"):
            RecipeValidator(recipe).validate_structure()

    def test_empty_active_peaks_rejected(self, sample_recipe_data):
        recipe = copy.deepcopy(sample_recipe_data)
        recipe["active_peaks"] = []
        with pytest.raises(ValueError, match="at least one active peak"):
            RecipeValidator(recipe).validate_structure()

    def test_valid_recipe_passes_structure(self, sample_recipe_data):
        RecipeValidator(sample_recipe_data).validate_structure()  # no raise


class TestFrameRange:
    def test_start_after_end_rejected(self, sample_recipe_data):
        recipe = copy.deepcopy(sample_recipe_data)
        recipe["frame_start"], recipe["frame_end"] = 50, 10
        with pytest.raises(ValueError, match="Invalid frame range"):
            RecipeValidator(recipe).validate_logic()

    def test_frame_end_sentinel_minus_one_allowed(self, sample_recipe_data):
        recipe = copy.deepcopy(sample_recipe_data)
        recipe["frame_start"], recipe["frame_end"] = 0, -1
        RecipeValidator(recipe).validate_logic()  # -1 = "process all" → valid

    def test_frame_end_minus_two_rejected_via_start_gt_end(self, sample_recipe_data):
        # FINDING: -2 is not a recognized sentinel; it's only caught because
        # start(0) > end(-2). Pinned to document the actual mechanism.
        recipe = copy.deepcopy(sample_recipe_data)
        recipe["frame_start"], recipe["frame_end"] = 0, -2
        with pytest.raises(ValueError, match="Invalid frame range"):
            RecipeValidator(recipe).validate_logic()


class TestAzimuthAndSpacing:
    def test_start_ge_end_rejected(self, sample_recipe_data):
        recipe = copy.deepcopy(sample_recipe_data)
        recipe["az_start"], recipe["az_end"] = 90, 90
        with pytest.raises(ValueError, match="Invalid azimuth range"):
            RecipeValidator(recipe).validate_logic()

    def test_spacing_exceeds_range_rejected(self, sample_recipe_data):
        recipe = copy.deepcopy(sample_recipe_data)
        recipe["az_start"], recipe["az_end"] = -90, 90  # total 180
        recipe["spacing"] = 200
        with pytest.raises(ValueError, match="exceeds azimuth range"):
            RecipeValidator(recipe).validate_logic()

    def test_spacing_equal_to_range_allowed(self, sample_recipe_data):
        recipe = copy.deepcopy(sample_recipe_data)
        recipe["az_start"], recipe["az_end"] = -90, 90
        recipe["spacing"] = 180  # single bin
        RecipeValidator(recipe).validate_logic()  # no raise

    def test_spacing_zero_currently_passes_validation(self, sample_recipe_data):
        # FINDING: spacing==0 is NOT rejected by the validator, but it causes a
        # ZeroDivisionError downstream in azimuth-index computation. Pinned so a
        # future fix (reject spacing<=0) will flip this test intentionally.
        recipe = copy.deepcopy(sample_recipe_data)
        recipe["spacing"] = 0
        RecipeValidator(recipe).validate_logic()  # no raise today


class TestExposureAndWavelength:
    def test_non_numeric_exposure_rejected(self, sample_recipe_data):
        recipe = copy.deepcopy(sample_recipe_data)
        recipe["exposure"] = "fast"
        with pytest.raises(ValueError, match="[Ee]xposure"):
            RecipeValidator(recipe).validate_logic()

    def test_numeric_and_string_numeric_exposure_ok(self, sample_recipe_data):
        for value in (0.19, "0.5", 1):
            recipe = copy.deepcopy(sample_recipe_data)
            recipe["exposure"] = value
            RecipeValidator(recipe).validate_logic()  # no raise

    @pytest.mark.parametrize("wl", [0.0, -1.0, 10.1, 50])
    def test_wavelength_out_of_bounds_rejected(self, sample_recipe_data, wl):
        recipe = copy.deepcopy(sample_recipe_data)
        recipe["detector_params"] = {"wavelength": wl}
        with pytest.raises(ValueError, match="wavelength"):
            RecipeValidator(recipe).validate_logic()

    @pytest.mark.parametrize("wl", [0.1173, 1.54, 10.0])
    def test_wavelength_in_bounds_ok(self, sample_recipe_data, wl):
        recipe = copy.deepcopy(sample_recipe_data)
        recipe["detector_params"] = {"wavelength": wl}
        RecipeValidator(recipe).validate_logic()  # no raise


class TestValidateRecipeWrapper:
    def test_wrapper_runs_structure_and_logic(self, sample_recipe_data):
        validate_recipe(sample_recipe_data)  # valid recipe → no raise

    def test_wrapper_rejects_missing_field(self, sample_recipe_data):
        recipe = copy.deepcopy(sample_recipe_data)
        del recipe["sample"]
        with pytest.raises(ValueError, match="sample"):
            validate_recipe(recipe)


class TestPathValidation:
    def test_missing_images_dir_raises_recipe_validation_error(self, sample_recipe_data):
        recipe = copy.deepcopy(sample_recipe_data)
        recipe["images_path"] = "/nonexistent/path/to/images"
        with pytest.raises(exceptions.RecipeValidationError, match="images_path"):
            RecipeValidator(recipe).validate_paths()
