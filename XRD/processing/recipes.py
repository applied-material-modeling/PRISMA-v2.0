# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
XRD Recipe Management Module
============================
Functions for loading and parsing recipe JSON files for XRD data processing.
Converts recipe dictionaries to GSASParams objects for processing.

This module consolidates recipe handling to avoid circular dependencies
between data_generator and gsas_processing modules.

Author(s): William Gonzalez
Date: October 2025
Version: 1.2.0
"""

import json
import os

from XRD.core.data_structures import GSASParams, PeakParams, Stages

# Import data structures from core module
# Import data structures from core module
from XRD.core.logging_config import get_logger
from XRD.processing.recipe_validator import RecipeValidator

logger = get_logger(__name__)


def validate_recipe(recipe: dict, recipe_path: str = "") -> None:
    """
    Validate recipe using RecipeValidator (Wrapper for backward compatibility).
    """
    validator = RecipeValidator(recipe, recipe_path)
    validator.validate_structure()
    validator.validate_logic()


def validate_recipe_paths(recipe: dict, recipe_path: str = "") -> None:
    """
    Validate recipe paths using RecipeValidator (Wrapper for backward compatibility).
    """
    validator = RecipeValidator(recipe, recipe_path)
    validator.validate_paths()


def load_recipe_from_file(recipe_path: str) -> dict:
    """
    Load recipe JSON from file with validation.

    Args:
        recipe_path: Path to recipe JSON file

    Returns:
        dict: Recipe dictionary with all processing parameters

    Raises:
        ValueError: If recipe validation fails
        FileNotFoundError: If recipe file doesn't exist
    """
    if not os.path.exists(recipe_path):
        raise FileNotFoundError(f"Recipe file not found: {recipe_path}")

    with open(recipe_path) as f:
        recipe: dict = json.load(f)

    # Validate before returning
    validate_recipe(recipe, recipe_path)

    return recipe


def create_gsas_params_from_recipe(recipe: dict, validate_paths: bool = True) -> GSASParams:
    """
    Convert recipe dictionary to GSASParams object.

    This function handles all the conversions and validation needed to create
    a complete GSASParams object from a recipe JSON file. It handles:
    - Peak parameter conversion
    - Stage enum conversion
    - Path resolution
    - Detector parameter extraction
    - Backward compatibility with legacy recipe formats

    Args:
        recipe: Dictionary loaded from recipe JSON file
        validate_paths: If True, validate that all paths exist on disk before
            creating GSASParams. Set to False for testing or dry-run scenarios.
            Default is True (fail-fast validation).

    Returns:
        GSASParams: Fully configured parameters object ready for processing

    Raises:
        ValueError: If required fields are missing or invalid
        RecipeValidationError: If validate_paths=True and any path does not exist
    """
    # Fail-fast: validate paths exist before expensive operations
    if validate_paths:
        validate_recipe_paths(recipe)
    # Convert active peaks (required analysis peaks)
    active_peaks = [PeakParams.from_dict(peak) for peak in recipe.get("active_peaks", [])]

    # Layer 1 (recipe-load) auto peak detection: if the recipe opts in via
    # "auto_peaks": true and supplies a 1D pattern ("auto_peaks_pattern"), detect the
    # peaks now. If no pattern is given here, detection is deferred to the in-run layer
    # (XRD.core.pipeline.load_or_process_data) once integration produces a pattern.
    if not active_peaks:
        from XRD.core.auto_peaks_integration import fill_active_peaks_from_recipe

        detected = fill_active_peaks_from_recipe(recipe)
        if detected:
            active_peaks = detected

    # A recipe without automatic detection must supply at least one peak. (With
    # auto_peaks on, an empty list is fine here: the in-run layer fills it from the
    # integrated pattern before fitting.)
    if not active_peaks and not recipe.get("auto_peaks"):
        raise ValueError(
            "Recipe has no active_peaks and auto_peaks is not enabled. Provide at "
            'least one peak, or set "auto_peaks": true for automatic detection.'
        )

    # Convert available peaks (background/interference peaks)
    available_peaks = []
    if "AVAILABLE_PEAKS" in recipe and recipe["AVAILABLE_PEAKS"]:
        for i, peak_data in enumerate(recipe["AVAILABLE_PEAKS"]):
            if isinstance(peak_data, dict):
                # Full metadata provided
                available_peaks.append(PeakParams.from_dict(peak_data))
            else:
                # Just a position - auto-generate metadata
                available_peaks.append(
                    PeakParams(
                        name=f"Unknown {i + 1}",
                        miller_index="000",
                        position=float(peak_data),
                        limits=(peak_data - 0.2, peak_data + 0.2),
                    )
                )

    # Handle exposure - accept string or numeric, convert to float for internal use
    setting = recipe["setting"]
    exposure_raw = recipe.get("exposure", 0.19)  # Default to 0.19 seconds

    # Convert to float (handles both string "0.19" and numeric 0.19)
    try:
        exposure_float = float(exposure_raw)
    except (ValueError, TypeError):
        raise ValueError(f"Invalid exposure value '{exposure_raw}' - must be numeric") from None

    # Generate string format for setting name (e.g., 0.19 → "019", 1.0 → "100")
    # Used for Speed/SpeedTall setting names
    exposure_millisec = int(exposure_float * 100)  # Convert to centiseconds
    exposure_str = f"{exposure_millisec:03d}"  # Zero-pad to 3 digits

    # Modify setting name for Speed modes if exposure != 1 second
    if setting in ["SpeedTall", "Speed"] and exposure_float != 1.0:
        setting = f"{setting}{exposure_str}"

    # Store as float for time-resolved analysis
    exposure = exposure_float

    # Convert stage string to enum (handle case variations, free-text, and legacy names)
    stage_name = recipe["stage"].upper()
    stage_map = {
        "IN": Stages.IN,
        "EX": Stages.EX,
        # Legacy aliases (recipes from <=1.1.0)
        "CONT": Stages.IN,  # continuous → in-situ
        "BEF": Stages.EX,  # before → ex-situ
        "AFT": Stages.EX,  # after → ex-situ
        "DELT": Stages.EX,  # delta datasets were ex-situ-derived
    }
    if stage_name in stage_map:
        stage = stage_map[stage_name]
    else:
        # Free-text fallback
        stage_lower = recipe["stage"].lower()
        if "in" in stage_lower and "situ" in stage_lower:
            stage = Stages.IN
        elif "ex" in stage_lower and "situ" in stage_lower:
            stage = Stages.EX
        else:
            stage = Stages.IN  # default to in-situ

    # Extract detector parameters (REQUIRED for calibration and d-spacing)
    detector_params = recipe.get("detector_params", {})
    pixel_size = tuple(detector_params.get("pixel_size", [172.0, 172.0]))
    wavelength = detector_params.get("wavelength", 0.240)
    detector_size = tuple(detector_params.get("detector_size", [1475, 1679]))

    # Get home directory (for outputs)
    home_dir = recipe.get("home_dir", os.getcwd())

    # Get explicit input paths
    # Try new format first, then fall back to old format for backward compatibility
    images_path = recipe.get("images_path")
    if not images_path:
        # Legacy fallback: try to construct from old image_folder
        if "image_folder" in recipe:
            images_path = recipe["image_folder"]
            logger.warning(
                "Using legacy 'image_folder' field. Please update recipe to use 'images_path'."
            )
        else:
            raise ValueError("Recipe must specify 'images_path' for input images directory")

    # References are optional (None if not available)
    refs_path = recipe.get("refs_path", None)
    if refs_path == "":  # Empty string means no refs
        refs_path = None

    return GSASParams(
        home_dir=home_dir,
        images_path=images_path,
        refs_path=refs_path,
        control_file=recipe["control_file"],
        mask_file=recipe.get("mask_file", ""),
        intplot_export=recipe.get("intplot_export", False),
        save_full_powder=recipe.get("save_full_powder", False),
        sample=recipe["sample"],
        setting=setting,
        stage=stage,
        notes=recipe.get("notes", ""),
        exposure=exposure,
        active_peaks=active_peaks,
        available_peaks=available_peaks,
        azimuths=(recipe["az_start"], recipe["az_end"]),
        frames=(recipe["frame_start"], recipe["frame_end"]),
        spacing=recipe["spacing"],
        step=recipe["step"],
        pixel_size=pixel_size,
        wavelength=wavelength,
        detector_size=detector_size,
        isolate_peaks=recipe.get("isolate_peaks", False),
        auto_peaks=bool(recipe.get("auto_peaks", False)),
        auto_peaks_options=recipe.get("auto_peaks_options"),
        mask_threshold_min=recipe.get("mask_threshold_min", None),
        mask_threshold_max=recipe.get("mask_threshold_max", None),
        mask_sigma=recipe.get("mask_sigma", None),
        y_axis_label=recipe.get("y_axis_label", None),
        rolling_window=int(recipe.get("rolling_window", 0)),
        rolling_mode=recipe.get("rolling_mode", "mean"),
        snr_threshold=float(recipe.get("snr_threshold", 3.0)),
        suppress_rejected_peaks=bool(recipe.get("suppress_rejected_peaks", True)),
        local_rwp_max=(
            float(recipe["local_rwp_max"]) if recipe.get("local_rwp_max") is not None else None
        ),
    )
