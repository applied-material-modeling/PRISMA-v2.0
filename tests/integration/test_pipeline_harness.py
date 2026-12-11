# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Integration Test Harness for PRISMA Pipeline
===========================================
Tests the batch processing pipeline flow with mocked scientific components.
Verifies:
1. Orchestration logic (process_all_recipes)
2. File handling and movement
3. Benchmark recording
4. Error propagation
"""

import json
import logging
import os
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

# Ensure we're in testing mode
os.environ["PRISMA_TESTING"] = "1"

# Mocks are handled in conftest.py

from XRD.processing import batch_processor

# Setup logger for tests
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# temp_workspace fixture is now provided by conftest.py
# If we need customization, we would modify it there or fixture override logic,
# but for now we trust the conftest.py version which looks robust.


@pytest.fixture
def sample_recipe(temp_workspace):
    """Create a valid sample recipe file."""
    recipe_data = {
        "sample": "TestSample",
        "setting": "Standard",
        "stage": "EX",
        "image_folder": str(temp_workspace / "images"),
        "control_file": str(temp_workspace / "control.imctrl"),
        "mask_file": str(temp_workspace / "mask.immask"),
        "exposure": "001",
        "az_start": 0,
        "az_end": 180,
        "frame_start": 0,
        "frame_end": 10,
        "spacing": 5,
        "step": 1,
        "active_peaks": [
            {"name": "Peak1", "miller_index": "110", "position": 5.0, "limits": [4.8, 5.2]}
        ],
    }

    recipe_path = temp_workspace / "Params" / "recipes" / "test_recipe.json"
    with open(recipe_path, "w") as f:
        json.dump(recipe_data, f)

    # Create dummy files referenced in recipe
    # Note: images path is outside Params, usually in Data/ or at root
    # Recipe uses 'image_folder' pointing to temp_workspace / "images"
    (temp_workspace / "images").mkdir(exist_ok=True)
    (temp_workspace / "control.imctrl").touch()
    (temp_workspace / "mask.immask").touch()

    return str(recipe_path)


@pytest.fixture
def mock_data_generator():
    """Mock the heavy scientific calculation module."""
    with patch("XRD.processing.batch_processor.data_generator") as mock:
        # Configure mock to return a dummy dataset
        mock_dataset = MagicMock()
        mock_dataset.data.shape = (1, 10, 36, 4)  # Peaks, Frames, Azimuths, Channels
        # Fix: active_peaks must be a list for len() check in log
        mock_dataset.params.active_peaks = [1]
        mock_dataset.params.get.return_value = "TestVal"  # For get('sample', 'Unknown') calls

        # Mock save path
        mock_dataset.params.save_path.return_value = "dummy/path.zarr"

        mock.generate_data_from_recipe.return_value = mock_dataset
        yield mock


def test_process_all_recipes_success(temp_workspace, sample_recipe, mock_data_generator):
    """Test successful processing of a single recipe."""

    # Run batch processor
    metrics = batch_processor.process_all_recipes(
        home_dir=str(temp_workspace), move_recipes=True, recipe_files=[sample_recipe]
    )

    # Verify results
    assert len(metrics) == 1
    assert metrics[0]["status"] == "SUCCESS"
    assert metrics[0]["recipe_name"] == "test_recipe.json"

    # Verify data generator was called
    mock_data_generator.generate_data_from_recipe.assert_called_once()

    # Verify recipe was moved to processed/
    processed_path = temp_workspace / "Params" / "recipes" / "processed" / "test_recipe.json"
    assert processed_path.exists()
    assert not os.path.exists(sample_recipe)


def test_process_all_recipes_no_move(temp_workspace, sample_recipe, mock_data_generator):
    """Test processing with move_recipes=False."""

    batch_processor.process_all_recipes(
        home_dir=str(temp_workspace), move_recipes=False, recipe_files=[sample_recipe]
    )

    # Verify recipe was NOT moved
    assert os.path.exists(sample_recipe)
    processed_path = temp_workspace / "Params" / "recipes" / "processed" / "test_recipe.json"
    assert not processed_path.exists()


def test_process_all_recipes_failure(temp_workspace, sample_recipe, mock_data_generator):
    """Test handling of processing failure."""

    # Configure mock to fail
    mock_data_generator.generate_data_from_recipe.return_value = None

    metrics = batch_processor.process_all_recipes(
        home_dir=str(temp_workspace), recipe_files=[sample_recipe]
    )

    assert len(metrics) == 1
    assert metrics[0]["status"] == "FAILED"

    # Failed recipes should NOT be moved (implied logic check)
    # Note: Current implementation does NOT move failed recipes, which is good
    assert os.path.exists(sample_recipe)


def test_benchmark_creation(temp_workspace, sample_recipe, mock_data_generator):
    """Verify benchmark file is created and populated."""

    # Initialize a benchmark file (as main() would do)
    benchmark_file = batch_processor.initialize_benchmark_file(
        str(temp_workspace), num_workers=1, num_nodes=1, workers_per_node=1
    )

    batch_processor.process_all_recipes(
        home_dir=str(temp_workspace),
        recipe_files=[sample_recipe],
        benchmark_file=benchmark_file,
    )

    # Check benchmark directory
    benchmark_dir = temp_workspace / "Params" / "benchmarks"
    files = list(benchmark_dir.glob("*.csv"))
    assert len(files) == 1

    # Read CSV
    df = pd.read_csv(files[0], comment="#")
    assert len(df) == 1
    assert df.iloc[0]["Recipe"] == "test_recipe.json"
    assert df.iloc[0]["Status"] == "SUCCESS"


def test_preflight_validation_integration(temp_workspace):
    """Test that preflight validation logic correctly identifies missing files."""

    # Create invalid recipe (missing required 'setting' field)
    bad_recipe = {
        "sample": "BadSample",
        "image_folder": "/non/existent/path",
        "control_file": "/non/existent/control",
        "mask_file": "/non/existent/mask",
        "az_start": 0,
        "az_end": 180,
        "frame_start": 0,
        "frame_end": 10,
        "spacing": 5,
        "step": 1,
        "active_peaks": [],
    }

    recipe_path = temp_workspace / "Params" / "recipes" / "bad_recipe.json"
    with open(recipe_path, "w") as f:
        json.dump(bad_recipe, f)

    # Test preflight validation directly
    valid, errors = batch_processor.preflight_validate_recipes([str(recipe_path)], fail_fast=False)

    assert len(valid) == 0
    assert len(errors) == 1
    # Validation catches the missing required field before reaching path checks
    error_str = str(errors[0]).lower()
    assert "missing" in error_str or "not found" in error_str or "invalid" in error_str
