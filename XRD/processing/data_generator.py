#!/usr/bin/env python3
# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
XRD Data Generation Module
==========================
Pure data processing pipeline extracted from the visualization system.
Focuses only on generating Zarr data files from diffraction images using GSAS-II.

This module is designed for:
- Headless operation on supercomputers
- Batch processing workflows
- Data generation without visualization overhead

Main Features:
- GSAS-II peak fitting with background peak interference filtering
- Unified 4D data structure storage in Zarr format
- Parallel processing with Dask
- No GUI or visualization dependencies

Author(s): William Gonzalez
Date: October 2025
Version: 1.2.0
"""

import json
import os
import sys
from typing import Any

from XRD.core.exceptions import RecipeValidationError

# Import the unified processing module
from XRD.core.gsas_processing import (
    XRDDataset,
    load_or_process_data,
)
from XRD.core.image_loader import ImageLoader
from XRD.core.logging_config import get_logger
from XRD.hpc.cluster import get_executor
from XRD.processing.recipes import create_gsas_params_from_recipe, load_recipe_from_file

# Module logger
logger = get_logger(__name__)


def generate_data_from_recipe(
    recipe: dict,
    recipe_name: str | None = None,
    executor: Any = None,
    dispatch_mode: str = "auto",
) -> XRDDataset:
    """
    Generate XRD data from recipe configuration.

    Args:
        recipe: Recipe dictionary from JSON file
        recipe_name: Optional recipe name for unique Zarr path generation
        executor: Optional executor (MPIExecutor or SerialExecutor). If None, creates one.
        dispatch_mode: "auto", "frame", or "azimuthal" (CLI override for dispatch strategy)

    Returns:
        XRDDataset object containing processed data
    """
    # Initialize executor for parallel processing - auto-detects HPC/local mode
    # Only create a new executor if one wasn't provided (for standalone use)
    should_close_executor = False
    if executor is None:
        executor = get_executor()
        should_close_executor = True

    try:
        # Extract detector parameters (REQUIRED)
        detector_params = recipe.get("detector_params", {})
        pixel_size = tuple(detector_params.get("pixel_size", [172.0, 172.0]))
        wavelength = detector_params.get("wavelength", 0.240)
        detector_size = tuple(detector_params.get("detector_size", [1475, 1679]))

        logger.debug("Detector Configuration:")
        logger.debug("   Pixel size: %s μm", pixel_size)
        logger.debug("   Wavelength: %s Å", wavelength)
        logger.debug("   Detector size: %s pixels", detector_size)

        # Handle calibration (auto or manual)
        calibration_config = recipe.get("calibration", {})
        if calibration_config.get("auto_calibrate", False):
            # Import calibration module only if needed
            from XRD.utils.calibration import get_or_create_calibration

            control_file = get_or_create_calibration(
                recipe, recipe["setting"], pixel_size, wavelength, detector_size
            )
            logger.info("Using auto-generated calibration: %s", os.path.basename(control_file))

            # Update recipe with the calibration file for GSASParams creation
            recipe["control_file"] = control_file
        else:
            control_file = recipe["control_file"]
            logger.info("Using manual calibration: %s", os.path.basename(control_file))

        # Convert recipe to processing parameters
        # Note: create_gsas_params_from_recipe validates paths exist by default
        params = create_gsas_params_from_recipe(recipe)
        # ref_steps was previously extracted from recipe but never used in refinement
        # (refinement sequences are hardcoded in gsas_processing.py). Removed.

        # =====================================================================
        # FAIL-FAST: Validate images exist BEFORE expensive processing
        # =====================================================================
        # This catches empty directories or missing files early, preventing
        # wasted Dask cluster time processing nothing.
        logger.info(f"Validating image discovery for {params.images_path}...")
        discovered_frames = ImageLoader.discover_frames(
            params.images_path,
            start_frame=params.frames[0],
            # -1 is discover_frames' "all frames" sentinel (same as None internally)
            end_frame=params.frames[1],
            step=params.step,
        )

        if not discovered_frames:
            error_msg = (
                f"No images found in {params.images_path}. "
                f"Expected .tif, .edf, or .ge* files. "
                f"Frame range: {params.frames[0]} to {params.frames[1]}"
            )
            logger.error(error_msg)
            raise RecipeValidationError(
                error_msg,
                details={
                    "images_path": params.images_path,
                    "frame_range": params.frames,
                    "step": params.step,
                    "hint": "Verify images exist and match expected format/naming",
                },
            )

        logger.info(f"Found {len(discovered_frames)} frames for processing")

        logger.info("Processing recipe:")
        logger.info("   Sample: %s", params.sample)
        logger.info("   Setting: %s", params.setting)
        logger.info("   Stage: %s", params.stage.name)
        logger.info("   Peaks: %s", [peak.name for peak in params.active_peaks])

        # Note: Peak metadata is now stored in params.active_peaks and params.available_peaks
        # Created by create_gsas_params_from_recipe() - no need to pass separately

        # Create required submitted_values.json for compatibility
        submitted_values = {"force_reprocess": True, "analyze option": "Accurate"}

        with open("submitted_values.json", "w") as f:
            json.dump(submitted_values, f, indent=2)

        # Process data (always force reprocess for new recipes)
        dataset = load_or_process_data(
            params, recipe_name, executor=executor, dispatch_mode=dispatch_mode
        )

        if dataset is None:
            logger.warning("Processing completed but no XRDDataset was produced.")
            return None

        logger.info("Completed data generation")
        assert dataset.data is not None  # data is set after processing
        logger.info("   Data shape: %s", dataset.data.shape)
        save_path = params.save_path(getattr(dataset, "processing_timestamp", None))
        logger.info("   Saved to: ...%s", os.path.basename(save_path))

        return dataset

    except Exception as e:
        logger.error("Error in data generation: %s", str(e))
        raise
    finally:
        # Only close executor if we created it (not provided by caller)
        if should_close_executor:
            executor.close()


def main(recipe: dict, recipe_name: str | None = None) -> None:
    """
    Main execution function for data generation from recipe.

    Args:
        recipe: Recipe dictionary from JSON file
        recipe_name: Optional recipe name for unique path generation
    """
    logger.info("XRD DATA GENERATOR v3.0")
    logger.info("Generating XRD data from recipe...")
    logger.info("Sample: %s", recipe.get("sample", "Unknown"))
    logger.info("Stage: %s", recipe.get("stage", "Unknown"))
    logger.info("Setting: %s", recipe.get("setting", "Unknown"))
    logger.info("Peaks: %s", [peak["name"] for peak in recipe.get("active_peaks", [])])

    # Generate data
    dataset = generate_data_from_recipe(recipe, recipe_name)

    # Report results
    if dataset:
        logger.info("GENERATION SUMMARY:")
        logger.info("   Sample: %s", dataset.params.sample)
        logger.info("   Stage: %s", dataset.params.stage.name)
        logger.info("   Peaks: %s active", len(dataset.params.active_peaks))
        assert dataset.data is not None  # data is set after successful processing
        logger.info("   Shape: %s", dataset.data.shape)
        logger.info("   Zarr file: %s", dataset.params.save_path(recipe_name))
    else:
        logger.error("Dataset generation failed")
        logger.error("   Check input parameters and file paths")


# ================== COMMAND LINE INTERFACE ==================

if __name__ == "__main__":
    """Command line entry point for data generation."""
    if len(sys.argv) < 2:
        print("Error: No recipe file specified.")
        print("Usage: python data_generator.py <recipe.json>")
        sys.exit(1)

    # Load recipe from file
    recipe_file = sys.argv[1]
    try:
        recipe = load_recipe_from_file(recipe_file)
        print(f"Loaded recipe from: {recipe_file}")
    except Exception as e:
        print(f"Error loading recipe file {recipe_file}: {e}")
        sys.exit(1)

    # Run data generation
    try:
        # Extract recipe name from file path
        recipe_name = os.path.basename(recipe_file)
        main(recipe, recipe_name)
        print("\nData generation completed successfully!")
    except Exception as e:
        print(f"\nData generation failed: {e}")
        sys.exit(1)
