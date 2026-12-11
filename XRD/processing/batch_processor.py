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
Batch Recipe Processor for XRD Data Generation
===============================================
This script processes all recipe JSON files in the recipes/ directory sequentially.
Each recipe generates a single XRD dataset with specified peak configurations.

Usage:
    python batch_processor.py                    # Process all recipes
    python batch_processor.py --create-examples  # Create example recipes
    python batch_processor.py recipe_name.json   # Process single recipe

The script looks for JSON files in the recipes/ directory and generates Zarr data.
Use data_analyzer.py to visualize and analyze the generated data.

Author(s): William Gonzalez
Date: October 2025
Version: 1.2.0
"""

import argparse
import glob
import json
import os
import shutil
import sys
import time
from datetime import datetime
from typing import Any

from XRD.core.exceptions import RecipeValidationError
from XRD.core.gsas.project import _GSAS_UNAVAILABLE_MSG, is_gsas_available
from XRD.core.logging_config import get_logger

# Import the data generation module
from XRD.processing import data_generator
from XRD.processing.recipes import load_recipe_from_file, validate_recipe_paths

# Module logger
logger = get_logger(__name__)


def preflight_validate_recipes(recipe_files: list, fail_fast: bool = True) -> tuple[list, list]:
    """
    Pre-flight validation: validate all recipe paths BEFORE starting expensive operations.

    This function loads each recipe and validates that all paths (images, control file,
    mask file, refs) exist on disk. This catches configuration errors early, before
    spending time/resources starting Dask clusters.

    Args:
        recipe_files: List of recipe file paths to validate
        fail_fast: If True, stop on first error. If False, collect all errors.

    Returns:
        Tuple of (valid_recipes, errors) where:
        - valid_recipes: List of recipe paths that passed validation
        - errors: List of (recipe_path, error_message) tuples for failed validations

    Raises:
        RecipeValidationError: If fail_fast=True and any recipe fails validation
    """
    valid_recipes = []
    errors = []

    for recipe_file in recipe_files:
        recipe_name = os.path.basename(recipe_file)
        try:
            # Load recipe (validates schema)
            recipe_data = load_recipe_from_file(recipe_file)

            # Validate paths exist on disk (fail-fast check)
            validate_recipe_paths(recipe_data, recipe_file)

            valid_recipes.append(recipe_file)
            logger.debug(f"Pre-flight OK: {recipe_name}")

        except FileNotFoundError:
            error_msg = f"Recipe file not found: {recipe_file}"
            errors.append((recipe_file, error_msg))
            logger.error(f"Pre-flight FAIL: {recipe_name} - {error_msg}")
            print(f"PRISMA_ERROR:{recipe_name}:FileNotFound:{error_msg}", flush=True)  # IPC

            if fail_fast:
                raise RecipeValidationError(
                    f"Pre-flight validation failed: {error_msg}",
                    details={"recipe": recipe_file, "error_type": "FileNotFound"},
                ) from None

        except RecipeValidationError as e:
            error_msg = str(e)
            errors.append((recipe_file, error_msg))
            logger.error(f"Pre-flight FAIL: {recipe_name} - {error_msg}")
            print(f"PRISMA_ERROR:{recipe_name}:PathValidation:{error_msg}", flush=True)  # IPC

            if fail_fast:
                raise

        except ValueError as e:
            error_msg = f"Invalid recipe format: {e}"
            errors.append((recipe_file, error_msg))
            logger.error(f"Pre-flight FAIL: {recipe_name} - {error_msg}")
            print(f"PRISMA_ERROR:{recipe_name}:InvalidFormat:{error_msg}", flush=True)  # IPC

            if fail_fast:
                raise RecipeValidationError(
                    f"Pre-flight validation failed: {error_msg}",
                    details={"recipe": recipe_file, "error_type": "InvalidFormat"},
                ) from e

        except Exception as e:
            error_msg = f"Unexpected error: {e}"
            errors.append((recipe_file, error_msg))
            logger.error(f"Pre-flight FAIL: {recipe_name} - {error_msg}")
            print(f"PRISMA_ERROR:{recipe_name}:UnexpectedError:{error_msg}", flush=True)  # IPC

            if fail_fast:
                raise RecipeValidationError(
                    f"Pre-flight validation failed: {error_msg}",
                    details={"recipe": recipe_file, "error_type": "Unexpected"},
                ) from e

    return valid_recipes, errors


def process_all_recipes(
    home_dir: str | None = None,
    executor: Any = None,
    benchmark_file: str | None = None,
    move_recipes: bool = True,
    recipe_files: list | None = None,
    dispatch_mode: str = "auto",
    sequence: bool = False,
    output_mode: str = "zarr",
) -> list:
    """
    Process all recipe files in the recipes directory, or a specific list of recipes.

    Args:
        home_dir: Optional home directory. If None, uses current directory.
        executor: Optional executor (MPIExecutor or SerialExecutor) to reuse across recipes
        benchmark_file: Optional path to benchmark CSV file for incremental writing
        move_recipes: If True, move recipes to processed/ after success (default: True)
        recipe_files: Optional list of specific recipe file paths to process. If None, discovers all recipes.
        dispatch_mode: "auto", "frame", or "azimuthal"

    Returns:
        List of dictionaries containing benchmark metrics for each recipe
    """
    from XRD.utils.path_manager import get_processed_recipes_path, get_recipes_path

    # Default to current directory if not specified
    if home_dir is None:
        home_dir = os.getcwd()

    recipe_dir = get_recipes_path(home_dir)
    processed_dir = get_processed_recipes_path(home_dir)

    # Create processed directory if it doesn't exist
    os.makedirs(processed_dir, exist_ok=True)

    # Use provided recipe list, or discover all JSON files in the recipe directory
    if recipe_files is None:
        recipe_files = glob.glob(os.path.join(recipe_dir, "*.json"))

    if not recipe_files:
        logger.warning(f"No recipe files found in {recipe_dir}/")
        logger.info("   Use recipe_builder.py to create recipes")
        logger.info("   Or use --create-examples to generate sample recipes")
        return []

    logger.info(f"Found {len(recipe_files)} recipe files")
    logger.info("=" * 60)

    success_count = 0
    error_count = 0
    partial_count = 0
    benchmark_metrics = []  # Collect benchmark data for each recipe
    total_recipes = len(recipe_files)

    for idx, recipe_file in enumerate(recipe_files, start=1):
        recipe_name = os.path.basename(recipe_file)
        logger.info(f"\nProcessing: {recipe_name}")
        print(f"PRISMA_PROGRESS:{recipe_name}:Starting:{idx}:{total_recipes}", flush=True)  # IPC

        try:
            # Load recipe
            recipe_data = load_recipe_from_file(recipe_file)

            logger.info(f"   Sample: {recipe_data.get('sample', 'Unknown')}")
            logger.info(f"   Setting: {recipe_data.get('setting', 'Unknown')}")
            logger.info(f"   Stage: {recipe_data.get('stage', 'Unknown')}")
            logger.info(f"   Peaks: {len(recipe_data.get('active_peaks', []))}")

            # Progress marker: Running
            print(f"PRISMA_PROGRESS:{recipe_name}:Running:{idx}:{total_recipes}", flush=True)  # IPC

            # Process the recipe (pass executor to reuse across recipes)
            start_time = time.time()
            if sequence:
                recipe_data["isolate_peaks"] = True

            if output_mode == "intensity":
                # === INTENSITY MODE: Call integrate_images() directly ===
                from XRD.core.gsas_processing import (
                    integrate_images,
                    integrate_reference_images,
                )
                from XRD.core.image_loader import ImageLoader
                from XRD.processing.recipes import create_gsas_params_from_recipe
                from XRD.visualization.plotting import plot_intensity_patterns

                params = create_gsas_params_from_recipe(recipe_data)
                sample_frames = ImageLoader.discover_frames(
                    directory=params.image_file(),
                    start_frame=params.frames[0],
                    end_frame=params.frames[1],
                    step=params.step,
                )
                powder_data = integrate_images(params, executor, dispatch_mode=dispatch_mode)
                # Integrate reference images (refs_path) with matching binning, if defined
                reference_powder = integrate_reference_images(
                    params, executor, dispatch_mode=dispatch_mode
                )
                processing_time = time.time() - start_time

                if powder_data:
                    # A run that dropped frames (e.g. workers OOM'd) is PARTIAL, not
                    # a success: the output is incomplete. Still save what we have,
                    # but classify it as partial so the log lands in failed/ and the
                    # user is warned rather than silently getting a truncated dataset.
                    n_requested = len(sample_frames)
                    n_done = len(powder_data)
                    dropped = max(0, n_requested - n_done)
                    partial = dropped > 0
                    if partial:
                        logger.warning(
                            "   Integration INCOMPLETE: %d of %d frames failed "
                            "(out of memory or read error) — output is PARTIAL (%d frames).",
                            dropped,
                            n_requested,
                            n_done,
                        )
                    else:
                        logger.info(
                            f"   Intensity export success! {n_done} frames in {processing_time:.1f}s"
                        )
                    output_dir = plot_intensity_patterns(
                        powder_data,
                        params,
                        sample_frames,
                        generate_plots=False,
                        reference_powder_data_list=reference_powder,
                    )
                    if output_dir:
                        # IPC: report where results landed so the GUI can link to them.
                        print(f"PRISMA_OUTPUT:{recipe_name}:{output_dir}", flush=True)

                    metric = {
                        "recipe_name": recipe_name,
                        "sample": recipe_data.get("sample", "Unknown"),
                        "stage": recipe_data.get("stage", "Unknown"),
                        "num_frames": n_done,
                        "num_peaks": 0,
                        "num_azimuths": len(powder_data[0]) if powder_data else 0,
                        "processing_time_sec": round(processing_time, 1),
                        "status": "PARTIAL" if partial else "SUCCESS",
                    }
                    benchmark_metrics.append(metric)
                    if benchmark_file:
                        write_benchmark_entry(benchmark_file, metric)

                    if move_recipes and not partial:
                        processed_file = os.path.join(processed_dir, recipe_name)
                        shutil.move(recipe_file, processed_file)
                        logger.info("   Moved recipe to processed/")
                    elif partial:
                        logger.info("   Recipe kept in place (partial run — re-run to complete)")
                    else:
                        logger.info("   Recipe kept in place (--no-move active)")

                    if partial:
                        # IPC error + Failed status → routed to logs/failed/ by the run service.
                        print(
                            f"PRISMA_ERROR:{recipe_name}:PartialIntegration:"
                            f"{dropped} of {n_requested} frames failed; output incomplete",
                            flush=True,
                        )
                        print(
                            f"PRISMA_PROGRESS:{recipe_name}:Failed:{idx}:{total_recipes}",
                            flush=True,
                        )  # IPC
                        partial_count += 1
                    else:
                        print(
                            f"PRISMA_PROGRESS:{recipe_name}:Done:{idx}:{total_recipes}", flush=True
                        )  # IPC
                        success_count += 1
                else:
                    logger.error("   Intensity export failed — no data produced")
                    metric = {
                        "recipe_name": recipe_name,
                        "sample": recipe_data.get("sample", "Unknown"),
                        "stage": recipe_data.get("stage", "Unknown"),
                        "num_frames": 0,
                        "num_peaks": 0,
                        "num_azimuths": 0,
                        "processing_time_sec": round(processing_time, 1),
                        "status": "FAILED",
                    }
                    benchmark_metrics.append(metric)
                    if benchmark_file:
                        write_benchmark_entry(benchmark_file, metric)
                    print(
                        f"PRISMA_PROGRESS:{recipe_name}:Failed:{idx}:{total_recipes}", flush=True
                    )  # IPC
                    error_count += 1
            else:
                # === FITTING MODE (zarr or full) ===
                if output_mode == "full":
                    recipe_data["save_full_powder"] = True
                dataset = data_generator.generate_data_from_recipe(
                    recipe_data, recipe_name, executor, dispatch_mode=dispatch_mode
                )
                processing_time = time.time() - start_time

                if dataset:
                    assert dataset.data is not None  # set after successful processing
                    logger.info(f"   Success! Generated dataset in {processing_time:.1f}s")
                    logger.info(f"   Shape: {dataset.data.shape}")

                    # Collect benchmark metrics
                    num_frames = dataset.data.shape[1]  # frames dimension
                    num_peaks = dataset.data.shape[0]  # peaks dimension
                    num_azimuths = dataset.data.shape[2]  # azimuths dimension

                    metric = {
                        "recipe_name": recipe_name,
                        "sample": recipe_data.get("sample", "Unknown"),
                        "stage": recipe_data.get("stage", "Unknown"),
                        "num_frames": num_frames,
                        "num_peaks": num_peaks,
                        "num_azimuths": num_azimuths,
                        "processing_time_sec": round(processing_time, 1),
                        "status": "SUCCESS",
                    }
                    benchmark_metrics.append(metric)

                    # Write to benchmark file immediately (incremental, prevents data loss)
                    if benchmark_file:
                        write_benchmark_entry(benchmark_file, metric)

                    # Verify save path exists (use same timestamp used during save)
                    timestamp = getattr(dataset, "processing_timestamp", None)
                    save_path = dataset.params.save_path(timestamp)
                    if os.path.exists(save_path):
                        logger.info(f"   Zarr file verified: {os.path.basename(save_path)}")
                        # IPC: report where results landed so the GUI can link to them.
                        print(f"PRISMA_OUTPUT:{recipe_name}:{save_path}", flush=True)
                    else:
                        logger.warning("   Zarr file not found at expected location!")
                        logger.warning(f"      Expected: {save_path}")

                    # Move processed file to processed directory (if enabled)
                    if move_recipes:
                        processed_file = os.path.join(processed_dir, recipe_name)
                        shutil.move(recipe_file, processed_file)
                        logger.info("   Moved recipe to processed/")
                    else:
                        logger.info("   Recipe kept in place (--no-move active)")

                    # Progress marker: Success
                    print(
                        f"PRISMA_PROGRESS:{recipe_name}:Done:{idx}:{total_recipes}", flush=True
                    )  # IPC protocol

                    success_count += 1
                else:
                    logger.error("   Dataset generation failed")
                    # Progress marker: Failed
                    print(
                        f"PRISMA_PROGRESS:{recipe_name}:Failed:{idx}:{total_recipes}", flush=True
                    )  # IPC protocol

                    # Record failed recipe in benchmarks
                    metric = {
                        "recipe_name": recipe_name,
                        "sample": recipe_data.get("sample", "Unknown"),
                        "stage": recipe_data.get("stage", "Unknown"),
                        "num_frames": 0,
                        "num_peaks": 0,
                        "num_azimuths": 0,
                        "processing_time_sec": round(processing_time, 1),
                        "status": "FAILED",
                    }
                    benchmark_metrics.append(metric)

                    # Write to benchmark file immediately
                    if benchmark_file:
                        write_benchmark_entry(benchmark_file, metric)

                    error_count += 1

        except Exception as e:
            logger.error(f"   Error: {e!s}")

            # Progress marker: Error
            print(f"PRISMA_PROGRESS:{recipe_name}:Error:{idx}:{total_recipes}", flush=True)  # IPC

            # Record exception in benchmarks
            metric = {
                "recipe_name": recipe_name,
                "sample": "ERROR",
                "stage": "ERROR",
                "num_frames": 0,
                "num_peaks": 0,
                "num_azimuths": 0,
                "processing_time_sec": 0.0,
                "status": "ERROR",
            }
            benchmark_metrics.append(metric)

            # Write to benchmark file immediately
            if benchmark_file:
                write_benchmark_entry(benchmark_file, metric)

            error_count += 1
            continue

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("BATCH PROCESSING SUMMARY")
    logger.info(f"   Successful: {success_count}")
    if partial_count:
        logger.info(f"   Partial (incomplete — dropped frames): {partial_count}")
    logger.info(f"   Failed: {error_count}")
    logger.info(f"   Total: {len(recipe_files)}")

    return benchmark_metrics


def create_example_recipes() -> None:
    """
    Create example recipe files for batch processing.
    """
    recipe_dir = "recipes"
    os.makedirs(recipe_dir, exist_ok=True)

    examples = [
        {
            "name": "A1_Standard_CONT_211",
            "recipe": {
                "sample": "A1",
                "setting": "Standard",
                "stage": "IN",
                "image_folder": "/path/to/images",
                "control_file": "/path/to/control.imctrl",
                "mask_file": "/path/to/mask.immask",
                "exposure": "019",
                "step": 1,
                "spacing": 5,
                "frame_start": 0,
                "frame_end": 100,
                "az_start": -110,
                "az_end": 110,
                "active_peaks": [
                    {
                        "name": "Martensite 211",
                        "miller_index": "211",
                        "position": 8.46,
                        "limits": [8.2, 8.8],
                    }
                ],
                "notes": "Example A1 single peak",
            },
        },
        {
            "name": "B2_Speed_CONT_MultiPeak",
            "recipe": {
                "sample": "B2",
                "setting": "Speed",
                "stage": "IN",
                "image_folder": "/path/to/images",
                "control_file": "/path/to/control.imctrl",
                "mask_file": "/path/to/mask.immask",
                "exposure": "009",
                "step": 1,
                "spacing": 10,
                "frame_start": 500,
                "frame_end": 600,
                "az_start": -90,
                "az_end": 90,
                "active_peaks": [
                    {
                        "name": "Martensite 211",
                        "miller_index": "211",
                        "position": 8.46,
                        "limits": [8.2, 8.8],
                    },
                    {
                        "name": "Austenite 110",
                        "miller_index": "110",
                        "position": 7.32,
                        "limits": [7.1, 7.5],
                    },
                ],
                "notes": "Example B2 multi-peak analysis",
            },
        },
    ]

    logger.info("Creating example recipes...")

    for example in examples:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{example['name']}_{timestamp}.json"
        filepath = os.path.join(recipe_dir, filename)

        with open(filepath, "w") as f:
            json.dump(example["recipe"], f, indent=4)

        logger.info(f"   Created: {filename}")

    logger.info(f"\nExample recipes saved to {recipe_dir}/")
    logger.info("   Edit these files with your actual paths and parameters")
    logger.info("   Or use recipe_builder.py to create new recipes")
    logger.info("   Then run: python batch_processor.py")


def process_recipe_sequenced(
    recipe_data: dict, recipe_name: str, executor: Any, dispatch_mode: str = "auto"
) -> Any:
    """
    Process a multi-peak recipe in sequential single-peak mode.

    Splits the recipe into N single-peak sub-recipes, processes each through
    generate_data_from_recipe(), then combines results into one multi-peak dataset.

    Args:
        recipe_data: Original multi-peak recipe dict
        recipe_name: Recipe filename for logging/paths
        executor: Shared executor (reused across all sub-runs)
        dispatch_mode: Dispatch mode for processing

    Returns:
        Combined multi-peak XRDDataset, or None on failure
    """
    from XRD.processing.recipes import create_gsas_params_from_recipe
    from XRD.processing.sequence_utils import combine_datasets, split_recipe_by_peaks

    sub_recipes = split_recipe_by_peaks(recipe_data)
    n_peaks = len(sub_recipes)

    if n_peaks <= 1:
        return data_generator.generate_data_from_recipe(
            recipe_data, recipe_name, executor, dispatch_mode=dispatch_mode
        )

    logger.info(f"SEQUENCE MODE: Splitting {recipe_name} into {n_peaks} single-peak sub-runs")

    # Create combined params from the original recipe (for final save path)
    combined_params = create_gsas_params_from_recipe(recipe_data)

    # Process each single-peak sub-recipe
    sub_datasets = []
    for i, sub_recipe in enumerate(sub_recipes):
        peak_info = sub_recipe["active_peaks"][0]
        peak_label = f"{peak_info['name']} {peak_info['miller_index']}"
        logger.info(f"  Sub-run {i+1}/{n_peaks}: {peak_label}")

        sub_name = f"{recipe_name}_peak{i}_{peak_info['miller_index']}"

        try:
            sub_dataset = data_generator.generate_data_from_recipe(
                sub_recipe, sub_name, executor, dispatch_mode=dispatch_mode
            )
            if sub_dataset is None:
                logger.error(f"  Sub-run {i+1} returned None for {peak_label}")
                return None
            assert sub_dataset.data is not None  # set after successful processing
            sub_datasets.append(sub_dataset)
            logger.info(f"  Sub-run {i+1} complete: shape={sub_dataset.data.shape}")
        except Exception as e:
            logger.error(f"  Sub-run {i+1} failed for {peak_label}: {e}")
            raise

    # Combine all single-peak results
    logger.info(f"Combining {n_peaks} sub-runs into multi-peak dataset...")
    combined = combine_datasets(sub_datasets, combined_params)

    # Save combined dataset to the multi-peak save path
    combined_save_path = combined_params.save_path(getattr(combined, "processing_timestamp", None))
    combined.processing_timestamp = getattr(combined, "processing_timestamp", None)
    logger.info(f"Saving combined dataset to {combined_save_path}...")
    combined.save(combined_save_path)

    # Cleanup intermediate single-peak Zarr files
    for i, sub_ds in enumerate(sub_datasets):
        try:
            intermediate_path = sub_ds.params.save_path(
                getattr(sub_ds, "processing_timestamp", None)
            )
            if os.path.exists(intermediate_path):
                shutil.rmtree(intermediate_path)
                logger.info(f"  Cleaned up intermediate: {os.path.basename(intermediate_path)}")
        except Exception as e:
            logger.warning(f"  Failed to clean up intermediate file {i}: {e}")

    return combined


def process_single_recipe(
    recipe_name: str,
    home_dir: str | None = None,
    dispatch_mode: str = "auto",
    sequence: bool = False,
    output_mode: str = "zarr",
    memory_fraction: float | None = None,
    force_batch_size: int | None = None,
) -> bool:
    """
    Process a single recipe file.

    Args:
        recipe_name: Name of the recipe file to process
        home_dir: Optional home directory
        dispatch_mode: "auto", "frame", or "azimuthal"
    """
    from XRD.utils.path_manager import get_recipes_path

    if home_dir is None:
        home_dir = os.getcwd()

    recipe_dir = get_recipes_path(home_dir)
    recipe_path = os.path.join(recipe_dir, recipe_name)

    # Also try current directory as fallback
    if not os.path.exists(recipe_path):
        recipe_path = os.path.join("recipes", recipe_name)

    if not os.path.exists(recipe_path):
        logger.error(f"Recipe file not found: {recipe_name}")
        logger.error(f"   Searched in: {get_recipes_path(home_dir)}")
        logger.error("   And: recipes/")
        return False

    logger.info(f"Processing single recipe: {recipe_name}")
    logger.info("=" * 60)

    try:
        # Load and process recipe
        recipe_data = load_recipe_from_file(recipe_path)

        logger.info(f"   Sample: {recipe_data.get('sample', 'Unknown')}")
        logger.info(f"   Setting: {recipe_data.get('setting', 'Unknown')}")
        logger.info(f"   Stage: {recipe_data.get('stage', 'Unknown')}")
        logger.info(f"   Peaks: {len(recipe_data.get('active_peaks', []))}")

        start_time = time.time()
        if sequence:
            recipe_data["isolate_peaks"] = True

        if output_mode == "intensity":
            # === INTENSITY MODE: Call integrate_images() directly ===
            from XRD.core.gsas_processing import integrate_images
            from XRD.core.image_loader import ImageLoader
            from XRD.hpc.cluster import get_executor
            from XRD.processing.recipes import create_gsas_params_from_recipe
            from XRD.visualization.plotting import plot_intensity_patterns

            params = create_gsas_params_from_recipe(recipe_data)
            sample_frames = ImageLoader.discover_frames(
                directory=params.image_file(),
                start_frame=params.frames[0],
                end_frame=params.frames[1],
                step=params.step,
            )
            executor = get_executor(
                memory_fraction=memory_fraction, force_batch_size=force_batch_size
            )
            try:
                powder_data = integrate_images(params, executor, dispatch_mode=dispatch_mode)
                processing_time = time.time() - start_time

                if powder_data:
                    n_requested = len(sample_frames)
                    n_done = len(powder_data)
                    dropped = max(0, n_requested - n_done)
                    plot_intensity_patterns(
                        powder_data, params, sample_frames, generate_plots=False
                    )
                    if dropped > 0:
                        # Partial run: output saved but incomplete → report failure.
                        logger.warning(
                            "\nIntegration INCOMPLETE: %d of %d frames failed "
                            "(out of memory or read error) — output is PARTIAL (%d frames). "
                            "Re-run to complete.",
                            dropped,
                            n_requested,
                            n_done,
                        )
                        print(
                            f"PRISMA_ERROR:{recipe_name}:PartialIntegration:"
                            f"{dropped} of {n_requested} frames failed; output incomplete",
                            flush=True,
                        )
                        return False
                    logger.info(
                        f"\nIntensity export success! {n_done} frames in {processing_time:.1f}s"
                    )
                    return True
                else:
                    logger.error("\nIntensity export failed — no data produced")
                    return False
            finally:
                executor.close()
        else:
            # === FITTING MODE (zarr or full) ===
            if output_mode == "full":
                recipe_data["save_full_powder"] = True
            dataset = data_generator.generate_data_from_recipe(
                recipe_data, recipe_name, dispatch_mode=dispatch_mode
            )
            processing_time = time.time() - start_time

            if dataset:
                assert dataset.data is not None  # set after successful processing
                logger.info(f"\nSuccess! Generated dataset in {processing_time:.1f}s")
                logger.info(f"   Shape: {dataset.data.shape}")
                save_path = dataset.params.save_path()
                logger.info(f"   Zarr file: {save_path}")

                # Verify the save was successful
                if os.path.exists(save_path):
                    logger.info("   Dataset successfully saved and verified")
                else:
                    logger.warning("   Dataset save verification failed!")
                    logger.warning(f"      Path does not exist: {save_path}")

                return True
            else:
                logger.error("\nDataset generation failed")
                return False

    except Exception as e:
        logger.error(f"\nError: {e!s}")
        import traceback

        traceback.print_exc()
        return False


def initialize_benchmark_file(
    home_dir: str, num_workers: int, num_nodes: int, workers_per_node: int
) -> str:
    """
    Initialize benchmark CSV file with headers.

    Args:
        home_dir: Base directory for output
        num_workers: Number of workers
        num_nodes: Number of MPI nodes
        workers_per_node: Workers per node configuration

    Returns:
        Path to the benchmark file
    """
    # Create benchmarks directory
    benchmark_dir = os.path.join(home_dir, "Params", "benchmarks")
    os.makedirs(benchmark_dir, exist_ok=True)

    # Generate timestamped filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    benchmark_file = os.path.join(benchmark_dir, f"batch_benchmark_{timestamp}.csv")

    # Write header
    with open(benchmark_file, "w") as f:
        f.write(f"# Batch Benchmark - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# Workers: {num_workers}, Nodes: {num_nodes}, Workers/Node: {workers_per_node}\n")
        f.write("#\n")
        f.write("Recipe,Sample,Stage,Frames,Peaks,Azimuths,Time_sec,Status\n")

    return benchmark_file


def write_benchmark_entry(benchmark_file: str, metric: dict) -> None:
    """
    Append a single benchmark entry to the CSV file.

    Args:
        benchmark_file: Path to the benchmark CSV file
        metric: Dictionary containing benchmark metrics for one recipe
    """
    with open(benchmark_file, "a") as f:
        f.write(
            f"{metric['recipe_name']},{metric['sample']},{metric['stage']},"
            f"{metric['num_frames']},{metric['num_peaks']},{metric['num_azimuths']},"
            f"{metric['processing_time_sec']},{metric['status']}\n"
        )


def finalize_benchmark_file(
    benchmark_file: str, benchmark_metrics: list, total_time: float
) -> None:
    """
    Append summary statistics to the benchmark file.

    Args:
        benchmark_file: Path to the benchmark CSV file
        benchmark_metrics: List of all benchmark metrics
        total_time: Total batch processing time in seconds
    """
    total_frames = 0
    total_successful_time = 0
    for metric in benchmark_metrics:
        if metric["status"] == "SUCCESS":
            total_frames += metric["num_frames"]
            total_successful_time += metric["processing_time_sec"]

    with open(benchmark_file, "a") as f:
        f.write("#\n")
        f.write(f"# Batch completed in {total_time:.1f} seconds ({total_time/60:.1f} minutes)\n")
        f.write(
            f"# Summary: {len([m for m in benchmark_metrics if m['status'] == 'SUCCESS'])} successful recipes\n"
        )
        f.write(f"# Total frames processed: {total_frames}\n")
        f.write(
            f"# Average time per recipe: {total_successful_time / max(1, len(benchmark_metrics)):.1f} seconds\n"
        )
        if total_frames > 0:
            f.write(
                f"# Average time per frame: {total_successful_time / total_frames:.2f} seconds\n"
            )


def get_cluster_info(executor: Any = None) -> tuple[int, int, int]:
    """
    Get information about the parallel execution environment (MPI or local).

    Args:
        executor: Optional local executor. When not running under MPI, its
            ``get_worker_count()`` is used to report (num_workers, 1, num_workers).

    Returns:
        Tuple of (num_workers, num_nodes, workers_per_node)
    """
    from XRD.hpc.cluster import is_mpi_environment

    num_workers = 1
    num_nodes = 1
    workers_per_node = 1

    if is_mpi_environment():
        # MPI mode: get info from MPI communicator
        try:
            from mpi4py import MPI

            comm = MPI.COMM_WORLD
            size = comm.Get_size()
            num_workers = size - 1  # rank 0 is main, rest are workers

            # Get workers per node from PBS environment
            workers_per_node = int(os.environ.get("WORKERS_PER_NODE", num_workers))
            num_nodes = max(1, num_workers // workers_per_node) if workers_per_node > 0 else 1
        except ImportError:
            pass
    elif executor is not None:
        # Local mode: report the executor's worker count (single node).
        num_workers = executor.get_worker_count()
        num_nodes = 1
        workers_per_node = num_workers

    return num_workers, num_nodes, workers_per_node


def main() -> None:
    """
    Main function to handle command line arguments and execute batch processing.
    """
    # Setup argument parser
    parser = argparse.ArgumentParser(
        description="XRD Batch Recipe Processor - Process XRD diffraction data from recipe files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                                    # Process all recipes in recipes/
  %(prog)s --recipe-list recipes.json         # Process recipes from JSON list
  %(prog)s recipe.json                        # Process single recipe
  %(prog)s --home /path/to/data               # Set workspace directory
  %(prog)s --workers 16                       # Use 16 local worker processes
  %(prog)s --no-move                          # Don't move recipes after processing
  %(prog)s --create-examples                  # Create example recipe files
        """,
    )

    parser.add_argument("recipe", nargs="?", help="Single recipe JSON file to process (optional)")
    parser.add_argument(
        "--recipe-list",
        type=str,
        metavar="FILE",
        help="JSON file containing list of recipe paths to process",
    )
    parser.add_argument(
        "--home",
        type=str,
        metavar="DIR",
        default=os.getcwd(),
        help="Workspace home directory (default: current directory)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        metavar="N",
        help="Number of local worker processes; >1 enables multiprocessing (default: serial)",
    )
    parser.add_argument(
        "--max-memory-fraction",
        type=float,
        metavar="F",
        default=None,
        help="Fraction of AVAILABLE RAM to target for local integration batching "
        "(default: 0.7). Lower it if the machine is shared or other apps need RAM.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        metavar="N",
        default=None,
        help="Force N frames per local integration work item (default: auto-sized "
        "from available RAM). Overrides --max-memory-fraction for batch sizing.",
    )
    parser.add_argument(
        "--no-move", action="store_true", help="Do not move recipes to processed/ after completion"
    )
    parser.add_argument(
        "--create-examples", action="store_true", help="Create example recipe files and exit"
    )
    parser.add_argument(
        "--dispatch",
        choices=["auto", "frame", "azimuthal"],
        default="auto",
        help="Dispatch mode: auto (default), frame, or azimuthal",
    )
    parser.add_argument(
        "--sequence",
        action="store_true",
        help="Isolate each peak into its own refinement group (smaller Jacobian). "
        "In frame mode with excess workers, automatically splits peak×frame "
        "work units across workers for maximum utilization.",
    )
    parser.add_argument(
        "--output",
        choices=["zarr", "intensity", "full"],
        default="zarr",
        help="Output mode: zarr (default, peak fitting), "
        "intensity (skip fitting, 1D integration only), "
        "full (peak fitting + full-resolution powder patterns)",
    )

    args = parser.parse_args()

    # Handle --create-examples
    if args.create_examples:
        create_example_recipes()
        return

    # Handle single recipe processing
    if args.recipe:
        success = process_single_recipe(
            args.recipe,
            args.home,
            dispatch_mode=args.dispatch,
            sequence=args.sequence,
            output_mode=args.output,
            memory_fraction=args.max_memory_fraction,
            force_batch_size=args.batch_size,
        )
        if success:
            logger.info("\nRecipe processing completed successfully!")
            logger.info("Use data_analyzer.py to visualize the generated data")
            sys.exit(0)
        else:
            logger.error("\nRecipe processing failed")
            sys.exit(1)

    # Load recipe list if provided
    recipe_files = None
    if args.recipe_list:
        try:
            with open(args.recipe_list) as f:
                recipe_data = json.load(f)
                recipe_files = recipe_data.get("recipes", [])
            logger.info(f"Loaded {len(recipe_files)} recipes from {args.recipe_list}")
        except Exception as e:
            logger.error(f"ERROR: Failed to load recipe list from {args.recipe_list}")
            logger.error(f"   {e!s}")
            sys.exit(1)

    # Default: process all/specified recipes
    logger.info("XRD BATCH RECIPE PROCESSOR v3.0")
    logger.info("=" * 60)
    logger.info(f"Home directory: {args.home}")
    logger.info(f"Dispatch mode: {args.dispatch}")
    logger.info(f"Output mode: {args.output}")
    logger.info("Processing recipes for data generation...")
    logger.info("")

    # Import cluster management and path utilities
    from XRD.hpc.cluster import get_executor
    from XRD.utils.path_manager import get_recipes_path

    # Discover recipes if not provided via --recipe-list
    if recipe_files is None:
        recipe_dir = get_recipes_path(args.home)
        recipe_files = glob.glob(os.path.join(recipe_dir, "*.json"))

    # Early exit if no recipes found
    if not recipe_files:
        recipe_dir = get_recipes_path(args.home)
        logger.error(f"No recipe files found in {recipe_dir}/")
        logger.info("   Use recipe_builder.py to create recipes")
        logger.info("   Or use --create-examples to generate sample recipes")
        print(
            f"PRISMA_ERROR:BatchProcessor:NoRecipes:No recipe files found in {recipe_dir}/",
            flush=True,
        )  # IPC protocol
        sys.exit(1)

    logger.info(f"Found {len(recipe_files)} recipe file(s)")
    logger.info("")

    # =========================================================================
    # PRE-FLIGHT VALIDATION (CRITICAL - runs BEFORE expensive Dask cluster)
    # =========================================================================
    # Validate all recipe paths exist BEFORE starting the Dask cluster.
    # This prevents wasting HPC node-hours on misconfigured recipes.
    logger.info("Running pre-flight validation...")
    logger.info("   (Validating all recipe paths before starting cluster)")

    try:
        valid_recipes, _validation_errors = preflight_validate_recipes(recipe_files, fail_fast=True)
        logger.info(f"Pre-flight validation passed: {len(valid_recipes)} recipe(s) OK")
        logger.info("")
    except RecipeValidationError as e:
        logger.error("=" * 60)
        logger.error("PRE-FLIGHT VALIDATION FAILED")
        logger.error("=" * 60)
        logger.error(f"   {e}")
        logger.error("")
        logger.error("Fix the recipe configuration before running batch processing.")
        logger.error("This check prevents wasting HPC resources on invalid recipes.")
        sys.exit(1)

    # =========================================================================
    # GSAS-II PRE-FLIGHT (fail fast BEFORE spawning workers)
    # =========================================================================
    # Every worker needs GSAS-II to integrate/fit. If it isn't importable here,
    # it won't be in the spawned workers either — and a worker that discovers this
    # dies via a hard exit that used to unwind the whole run silently. Detect it
    # once, up front, and emit a clear IPC error the GUI surfaces.
    if not is_gsas_available():
        logger.error("=" * 60)
        logger.error("GSAS-II UNAVAILABLE")
        logger.error("=" * 60)
        logger.error("   %s", _GSAS_UNAVAILABLE_MSG)
        print(  # IPC protocol — surfaced in the GUI + saved to the crash log
            f"PRISMA_ERROR:BatchProcessor:GSASUnavailable:{_GSAS_UNAVAILABLE_MSG}",
            flush=True,
        )
        sys.exit(1)

    # Create executor ONCE before processing (critical for HPC/MPI mode)
    # Only reaches here if pre-flight validation passed
    logger.info("Initializing parallel executor...")
    executor = get_executor(
        n_workers=args.workers,
        memory_fraction=args.max_memory_fraction,
        force_batch_size=args.batch_size,
    )

    # Gather worker/core information before processing
    num_workers, num_nodes, workers_per_node = get_cluster_info(executor)
    logger.info(f"Cluster initialized: {num_workers} workers, {num_nodes} nodes")
    logger.info("")

    # Initialize benchmark file with headers
    benchmark_file = initialize_benchmark_file(args.home, num_workers, num_nodes, workers_per_node)
    logger.info(f"Benchmark file: {benchmark_file}")
    logger.info("")

    # Warning if recipes will not be moved
    if args.no_move:
        logger.warning("--no-move flag is active")
        logger.warning("   Recipes will NOT be moved to processed/ after completion")
        logger.warning("   This may cause reprocessing if the batch is run again")
        logger.warning("   Consider manually removing or archiving processed recipes")
        logger.info("")

    try:
        # Start batch processing (executor reused across all recipes)
        # Use valid_recipes from pre-flight validation (already validated, skip redundant discovery)
        start_time = time.time()
        benchmark_metrics = process_all_recipes(
            home_dir=args.home,
            executor=executor,
            benchmark_file=benchmark_file,
            move_recipes=not args.no_move,
            recipe_files=valid_recipes,  # Use pre-validated recipes
            dispatch_mode=args.dispatch,
            sequence=args.sequence,
            output_mode=args.output,
        )
        total_time = time.time() - start_time

        logger.info(f"\nBatch processing completed in {total_time:.1f} seconds")

        # Finalize benchmark file with summary statistics
        if benchmark_metrics:
            finalize_benchmark_file(benchmark_file, benchmark_metrics, total_time)
            logger.info("\nBenchmark results saved to:")
            logger.info(f"   {benchmark_file}")

        logger.info("Use data_analyzer.py to visualize generated data")

        # Exit code reflects per-recipe outcomes: non-zero if ANY recipe failed,
        # so the launcher classifies the run as FAILED (and writes a crash log)
        # instead of reporting a hollow success. A recipe that produced no data —
        # or only PARTIAL data (dropped frames) — is a failure, not a silent success.
        failed = [m for m in benchmark_metrics if m.get("status") in ("FAILED", "ERROR", "PARTIAL")]
        if failed:
            logger.error(
                "%d of %d recipe(s) failed or were incomplete — exiting non-zero.",
                len(failed),
                len(benchmark_metrics),
            )
            sys.exit(1)
        sys.exit(0)

    except Exception as e:
        logger.error("\nERROR: Batch processing failed")
        logger.error(f"   {e!s}")
        sys.exit(1)
    finally:
        # Always close the executor, even if processing fails
        logger.info("\nClosing parallel executor...")
        executor.close()


if __name__ == "__main__":
    main()
