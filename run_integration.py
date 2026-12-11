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
PRISMA Integration-Only Launcher
==================================
Run pure 2D→1D integration without peak fitting.
Produces intensity plots / zarr data from diffraction images.

Usage:
    python run_integration.py recipe.json              # Single recipe
    python run_integration.py --all                    # All recipes in recipes/
    python run_integration.py recipe.json --plots      # Include matplotlib plots

Author(s): William Gonzalez
Date: March 2026
"""

import argparse
import glob
import os
import sys

from XRD.core.image_loader import ImageLoader
from XRD.core.logging_config import get_logger
from XRD.core.pipeline import integrate_images, integrate_reference_images
from XRD.hpc.cluster import get_executor
from XRD.processing.recipes import create_gsas_params_from_recipe, load_recipe_from_file
from XRD.visualization.plotting import plot_intensity_patterns

logger = get_logger(__name__)


def integrate_recipe(recipe_path: str, generate_plots: bool = False, dispatch_mode: str = "auto"):
    """Integrate a single recipe and save results.

    Args:
        recipe_path: Path to recipe JSON file
        generate_plots: If True, generate matplotlib plots alongside zarr
        dispatch_mode: "auto", "frame", or "azimuthal"

    Returns:
        True on success, False on failure
    """
    recipe_data = load_recipe_from_file(recipe_path)
    params = create_gsas_params_from_recipe(recipe_data)

    sample_frames = ImageLoader.discover_frames(
        directory=params.image_file(),
        start_frame=params.frames[0],
        end_frame=params.frames[1],
        step=params.step,
    )

    if not sample_frames:
        logger.error(f"No images found in {params.image_file()}")
        return False

    executor = get_executor()
    try:
        powder_data = integrate_images(params, executor, dispatch_mode=dispatch_mode)
        # Integrate reference images (refs_path) with matching binning, if defined
        reference_powder = integrate_reference_images(params, executor, dispatch_mode=dispatch_mode)
    finally:
        executor.close()

    if not powder_data:
        logger.error("Integration produced no data")
        return False

    logger.info(f"Integration complete: {len(powder_data)} frames")
    plot_intensity_patterns(
        powder_data,
        params,
        sample_frames,
        generate_plots=generate_plots,
        reference_powder_data_list=reference_powder,
    )
    return True


def main():
    parser = argparse.ArgumentParser(
        description="PRISMA Integration-Only: 2D→1D without peak fitting"
    )
    parser.add_argument("recipe", nargs="?", help="Path to recipe JSON file")
    parser.add_argument(
        "--all", action="store_true", help="Process all recipes in recipes/ directory"
    )
    parser.add_argument(
        "--plots", action="store_true", help="Generate matplotlib plots (default: zarr only)"
    )
    parser.add_argument(
        "--dispatch",
        default="auto",
        choices=["auto", "frame", "azimuthal"],
        help="Dispatch mode (default: auto)",
    )
    parser.add_argument("--home", default=None, help="Home directory (default: current directory)")

    args = parser.parse_args()

    if not args.recipe and not args.all:
        parser.error("Provide a recipe file or use --all")

    if args.all:
        from XRD.utils.path_manager import get_recipes_path

        home_dir = args.home or os.getcwd()
        recipe_dir = get_recipes_path(home_dir)
        recipe_files = glob.glob(os.path.join(recipe_dir, "*.json"))
        if not recipe_files:
            print(f"No recipe files found in {recipe_dir}/")
            sys.exit(1)
        print(f"Found {len(recipe_files)} recipes")
        success = 0
        for rf in recipe_files:
            print(f"\nProcessing: {os.path.basename(rf)}")
            if integrate_recipe(rf, generate_plots=args.plots, dispatch_mode=args.dispatch):
                success += 1
        print(f"\nDone: {success}/{len(recipe_files)} succeeded")
    else:
        if not os.path.exists(args.recipe):
            print(f"Recipe file not found: {args.recipe}")
            sys.exit(1)
        ok = integrate_recipe(args.recipe, generate_plots=args.plots, dispatch_mode=args.dispatch)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
