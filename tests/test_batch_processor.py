# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for Batch Processor
=========================
Tests for XRD.processing.batch_processor — the main CLI pipeline.
"""

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from XRD.core.exceptions import RecipeValidationError

# =============================================================================
# preflight_validate_recipes
# =============================================================================


class TestPreflightValidateRecipes:
    """Test pre-flight recipe validation before expensive processing."""

    def test_valid_recipe_passes(self, temp_workspace, sample_recipe_data):
        """A well-formed recipe with existing paths passes validation."""
        from XRD.processing.batch_processor import preflight_validate_recipes

        # Create the paths that validation checks
        images_dir = temp_workspace / "raw-images"
        images_dir.mkdir(exist_ok=True)
        refs_dir = images_dir / "Refs"
        refs_dir.mkdir(exist_ok=True)

        # Update recipe to point to real paths
        sample_recipe_data["images_path"] = str(images_dir)
        sample_recipe_data["refs_path"] = str(refs_dir)

        # Create control and mask files
        control_file = images_dir / "integration_control.gpx"
        control_file.write_text("")
        mask_file = images_dir / "mask.immask"
        mask_file.write_text("")
        sample_recipe_data["control_file"] = str(control_file)
        sample_recipe_data["mask_file"] = str(mask_file)

        # Write recipe file
        recipe_path = temp_workspace / "test_recipe.json"
        recipe_path.write_text(json.dumps(sample_recipe_data))

        valid, errors = preflight_validate_recipes([str(recipe_path)], fail_fast=False)

        assert len(valid) == 1
        assert len(errors) == 0

    def test_missing_recipe_file_returns_error(self, tmp_path):
        """Non-existent recipe file produces an error."""
        from XRD.processing.batch_processor import preflight_validate_recipes

        fake_path = str(tmp_path / "nonexistent.json")

        valid, errors = preflight_validate_recipes([fake_path], fail_fast=False)

        assert len(valid) == 0
        assert len(errors) == 1
        assert "not found" in errors[0][1].lower() or "FileNotFound" in errors[0][1]

    def test_malformed_json_returns_error(self, tmp_path):
        """Invalid JSON produces an error."""
        from XRD.processing.batch_processor import preflight_validate_recipes

        bad_recipe = tmp_path / "bad.json"
        bad_recipe.write_text("{not valid json")

        valid, errors = preflight_validate_recipes([str(bad_recipe)], fail_fast=False)

        assert len(valid) == 0
        assert len(errors) == 1

    def test_fail_fast_raises_on_first_error(self, tmp_path):
        """With fail_fast=True, first error raises RecipeValidationError."""
        from XRD.processing.batch_processor import preflight_validate_recipes

        fake1 = str(tmp_path / "nope1.json")
        fake2 = str(tmp_path / "nope2.json")

        with pytest.raises((RecipeValidationError, FileNotFoundError)):
            preflight_validate_recipes([fake1, fake2], fail_fast=True)

    def test_fail_fast_false_collects_all_errors(self, tmp_path):
        """With fail_fast=False, all errors are collected."""
        from XRD.processing.batch_processor import preflight_validate_recipes

        fake1 = str(tmp_path / "nope1.json")
        fake2 = str(tmp_path / "nope2.json")

        valid, errors = preflight_validate_recipes([fake1, fake2], fail_fast=False)

        assert len(valid) == 0
        assert len(errors) == 2

    def test_mixed_valid_and_invalid(self, temp_workspace, sample_recipe_data):
        """Mix of valid and invalid recipes: valid pass, invalid collected."""
        from XRD.processing.batch_processor import preflight_validate_recipes

        # Create valid recipe with real paths
        images_dir = temp_workspace / "raw-images"
        images_dir.mkdir(exist_ok=True)
        refs_dir = images_dir / "Refs"
        refs_dir.mkdir(exist_ok=True)
        control = images_dir / "integration_control.gpx"
        control.write_text("")
        mask = images_dir / "mask.immask"
        mask.write_text("")

        sample_recipe_data["images_path"] = str(images_dir)
        sample_recipe_data["refs_path"] = str(refs_dir)
        sample_recipe_data["control_file"] = str(control)
        sample_recipe_data["mask_file"] = str(mask)

        valid_recipe = temp_workspace / "valid.json"
        valid_recipe.write_text(json.dumps(sample_recipe_data))

        fake_recipe = str(temp_workspace / "nonexistent.json")

        valid, errors = preflight_validate_recipes(
            [str(valid_recipe), fake_recipe], fail_fast=False
        )

        assert len(valid) == 1
        assert len(errors) == 1


# =============================================================================
# Benchmark file operations
# =============================================================================


class TestBenchmarkOperations:
    """Test benchmark CSV creation and writing."""

    def test_initialize_creates_csv_with_header(self, tmp_path):
        from XRD.processing.batch_processor import initialize_benchmark_file

        benchmark = initialize_benchmark_file(str(tmp_path), 4, 1, 4)

        assert os.path.exists(benchmark)
        content = Path(benchmark).read_text()
        assert "Recipe,Sample,Stage" in content
        assert "Workers: 4" in content

    def test_write_entry_appends_data(self, tmp_path):
        from XRD.processing.batch_processor import initialize_benchmark_file, write_benchmark_entry

        benchmark = initialize_benchmark_file(str(tmp_path), 2, 1, 2)

        metric = {
            "recipe_name": "test.json",
            "sample": "A1",
            "stage": "EX",
            "num_frames": 50,
            "num_peaks": 3,
            "num_azimuths": 36,
            "processing_time_sec": 12.5,
            "status": "SUCCESS",
        }
        write_benchmark_entry(benchmark, metric)

        content = Path(benchmark).read_text()
        assert "test.json" in content
        assert "A1" in content
        assert "SUCCESS" in content

    def test_finalize_adds_summary(self, tmp_path):
        from XRD.processing.batch_processor import (
            finalize_benchmark_file,
            initialize_benchmark_file,
            write_benchmark_entry,
        )

        benchmark = initialize_benchmark_file(str(tmp_path), 2, 1, 2)

        metrics = [
            {
                "recipe_name": "r1.json",
                "sample": "A",
                "stage": "EX",
                "num_frames": 50,
                "num_peaks": 3,
                "num_azimuths": 36,
                "processing_time_sec": 10.0,
                "status": "SUCCESS",
            },
            {
                "recipe_name": "r2.json",
                "sample": "B",
                "stage": "EX",
                "num_frames": 30,
                "num_peaks": 2,
                "num_azimuths": 36,
                "processing_time_sec": 8.0,
                "status": "SUCCESS",
            },
        ]
        for m in metrics:
            write_benchmark_entry(benchmark, m)

        finalize_benchmark_file(benchmark, metrics, total_time=20.0)

        content = Path(benchmark).read_text()
        assert "2 successful" in content
        assert "80" in content  # total frames: 50 + 30


# =============================================================================
# process_all_recipes — orchestration
# =============================================================================


class TestProcessAllRecipes:
    """Test batch processing orchestration."""

    def test_no_recipes_returns_empty(self, tmp_path):
        """Empty recipe directory produces no metrics."""
        from XRD.processing.batch_processor import process_all_recipes

        result = process_all_recipes(home_dir=str(tmp_path), recipe_files=[])
        assert result == []

    @patch("XRD.processing.batch_processor.data_generator")
    def test_successful_recipe_produces_metric(self, mock_gen, tmp_path, sample_recipe_data):
        """A successfully processed recipe appears in metrics with SUCCESS status."""
        from XRD.processing.batch_processor import process_all_recipes

        # Create workspace structure
        recipes_dir = tmp_path / "Params" / "recipes"
        recipes_dir.mkdir(parents=True)
        processed_dir = recipes_dir / "processed"
        processed_dir.mkdir()

        # Write recipe
        recipe_file = recipes_dir / "test.json"
        recipe_file.write_text(json.dumps(sample_recipe_data))

        # Mock the data generator to return a dataset
        mock_dataset = MagicMock()
        mock_dataset.data.shape = (3, 50, 36, 6)
        mock_dataset.params.save_path.return_value = str(tmp_path / "output.zarr")
        mock_gen.generate_data_from_recipe.return_value = mock_dataset

        # Create the expected output path so verification passes
        (tmp_path / "output.zarr").mkdir()

        result = process_all_recipes(
            home_dir=str(tmp_path),
            recipe_files=[str(recipe_file)],
            move_recipes=False,
        )

        assert len(result) == 1
        assert result[0]["status"] == "SUCCESS"
        assert result[0]["num_frames"] == 50
        assert result[0]["num_peaks"] == 3

    @patch("XRD.processing.batch_processor.data_generator")
    def test_failed_recipe_produces_error_metric(self, mock_gen, tmp_path, sample_recipe_data):
        """A recipe that returns None produces a FAILED metric."""
        from XRD.processing.batch_processor import process_all_recipes

        recipes_dir = tmp_path / "Params" / "recipes"
        recipes_dir.mkdir(parents=True)
        processed_dir = recipes_dir / "processed"
        processed_dir.mkdir()

        recipe_file = recipes_dir / "fail.json"
        recipe_file.write_text(json.dumps(sample_recipe_data))

        mock_gen.generate_data_from_recipe.return_value = None

        result = process_all_recipes(
            home_dir=str(tmp_path),
            recipe_files=[str(recipe_file)],
            move_recipes=False,
        )

        assert len(result) == 1
        assert result[0]["status"] == "FAILED"

    @patch("XRD.processing.batch_processor.data_generator")
    def test_exception_produces_error_metric(self, mock_gen, tmp_path, sample_recipe_data):
        """A recipe that throws produces an ERROR metric and continues."""
        from XRD.processing.batch_processor import process_all_recipes

        recipes_dir = tmp_path / "Params" / "recipes"
        recipes_dir.mkdir(parents=True)
        processed_dir = recipes_dir / "processed"
        processed_dir.mkdir()

        recipe_file = recipes_dir / "crash.json"
        recipe_file.write_text(json.dumps(sample_recipe_data))

        mock_gen.generate_data_from_recipe.side_effect = RuntimeError("GSAS died")

        result = process_all_recipes(
            home_dir=str(tmp_path),
            recipe_files=[str(recipe_file)],
            move_recipes=False,
        )

        assert len(result) == 1
        assert result[0]["status"] == "ERROR"
