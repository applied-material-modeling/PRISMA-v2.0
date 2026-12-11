# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Recipe Validator
===============

Provides validation logic for XRD analysis recipes.
This module is pure Python and does not depend on GSAS-II or large libraries.
It is designed to "fail fast" by catching configuration errors before processing begins.
"""

import os
from typing import Any, ClassVar

from XRD.core import exceptions


class RecipeValidator:
    """
    Validates recipe dictionaries for structure, data integrity, and path existence.
    """

    REQUIRED_FIELDS: ClassVar[list[str]] = [
        "sample",
        "setting",
        "stage",
        "control_file",
        "active_peaks",
        "az_start",
        "az_end",
        "frame_start",
        "frame_end",
        "spacing",
        "step",
    ]

    def __init__(self, recipe: dict[str, Any], source_path: str = ""):
        """
        Initialize validator with a recipe.

        Args:
            recipe: The recipe dictionary to validate
            source_path: Path to the recipe file (for error messaging)
        """
        self.recipe = recipe
        self.source_path = source_path
        self.context = f" in {source_path}" if source_path else ""

    def validate(self, check_paths: bool = True) -> None:
        """
        Run all validation checks.

        Args:
            check_paths: Whether to verify files exist on disk (default: True)

        Raises:
            ValueError: For schema or logical errors
            RecipeValidationError: For missing files (if check_paths=True)
        """
        self.validate_structure()
        self.validate_logic()
        if check_paths:
            self.validate_paths()

    def validate_structure(self) -> None:
        """Check for required fields and types."""
        # Check required top-level fields. "active_peaks" may be omitted when automatic
        # detection is enabled (auto_peaks) -- the pipeline supplies the peaks itself.
        auto_peaks = bool(self.recipe.get("auto_peaks"))
        for field in self.REQUIRED_FIELDS:
            if field == "active_peaks" and auto_peaks:
                continue
            if field not in self.recipe:
                raise ValueError(f"Missing required field '{field}'{self.context}")

        # Validate images source
        if "images_path" not in self.recipe and "image_folder" not in self.recipe:
            raise ValueError(f"Recipe must specify 'images_path'{self.context}")

        # Validate active peaks. They may be empty ONLY when automatic detection is
        # enabled (auto_peaks), in which case the pipeline fills them from the measured
        # pattern at recipe-load or in-run (see XRD.core.auto_peaks_integration).
        if not self.recipe.get("active_peaks") and not auto_peaks:
            raise ValueError(
                f"Recipe must have at least one active peak{self.context} "
                f"(or set \"auto_peaks\": true for automatic detection)"
            )

    def validate_logic(self) -> None:
        """Check for logical consistency in parameter values."""
        # Frame range
        start, end = self.recipe["frame_start"], self.recipe["frame_end"]
        if start > end and end != -1:
            raise ValueError(f"Invalid frame range: start ({start}) > end ({end}){self.context}")

        # Azimuth range
        az_start, az_end = self.recipe["az_start"], self.recipe["az_end"]
        if az_start >= az_end:
            raise ValueError(
                f"Invalid azimuth range: start ({az_start}) >= end ({az_end}){self.context}"
            )

        # Spacing vs azimuth range
        spacing = self.recipe.get("spacing", 5)
        total_angle = az_end - az_start
        if spacing > total_angle:
            raise ValueError(
                f"Spacing ({spacing}°) exceeds azimuth range ({total_angle}°). "
                f"For a single bin, set spacing={total_angle}{self.context}"
            )

        # Exposure value
        exposure = self.recipe.get("exposure")
        if exposure is not None:
            try:
                float(exposure)
            except (ValueError, TypeError):
                raise ValueError(
                    f"Invalid exposure value '{exposure}' - must be numeric{self.context}"
                ) from None

        # Detector params
        if "detector_params" in self.recipe:
            dp = self.recipe["detector_params"]
            if "wavelength" in dp:
                wl = dp["wavelength"]
                if not isinstance(wl, int | float) or wl <= 0 or wl > 10:
                    raise ValueError(f"Invalid wavelength {wl} (expected 0-10 Å){self.context}")

    def validate_paths(self) -> None:
        """
        Verify that referenced files and directories actually exist.

        Raises:
            RecipeValidationError: If any path checks cause failure.
        """
        # 1. Images Directory
        images_path = self.recipe.get("images_path") or self.recipe.get("image_folder")
        self._check_dir_exists(
            images_path,
            "images_path",
            hint="Verify the images directory path matches your data location",
        )

        # 2. Control File (.gpx)
        self._check_file_exists(
            self.recipe.get("control_file"),
            "control_file",
            hint="Control file (.gpx) is required for GSAS-II integration",
        )

        # 3. Mask File (.immask) — optional if threshold masking is configured
        mask_file = self.recipe.get("mask_file")
        has_threshold_masking = (
            self.recipe.get("mask_threshold_min") is not None
            or self.recipe.get("mask_threshold_max") is not None
            or self.recipe.get("mask_sigma") is not None
        )
        if mask_file and not has_threshold_masking:
            self._check_file_exists(
                mask_file,
                "mask_file",
                hint="Mask file (.immask) or threshold masking (mask_threshold_min/max) required",
            )

        # 4. Reference Directory (Optional)
        refs_path = self.recipe.get("refs_path")
        if refs_path and refs_path != "":
            self._check_dir_exists(
                refs_path,
                "refs_path",
                hint="References directory is optional. Remove it or fix the path.",
            )

    def _check_file_exists(self, path: str | None, path_type: str, hint: str = "") -> None:
        """Helper to validate file existence."""
        if not path:
            return  # Skip if None (some fields might be optional in contexts not handled here)

        if not os.path.exists(path):
            raise exceptions.RecipeValidationError(
                f"{path_type} does not exist: {path}",
                details={
                    "recipe": self.source_path,
                    "path_type": path_type,
                    "path": path,
                    "hint": hint,
                },
            )
        if not os.path.isfile(path):
            raise exceptions.RecipeValidationError(
                f"{path_type} is not a file: {path}",
                details={"path": path, "type": "expected_file"},
            )

    def _check_dir_exists(self, path: str | None, path_type: str, hint: str = "") -> None:
        """Helper to validate directory existence."""
        if not path:
            return

        if not os.path.exists(path):
            raise exceptions.RecipeValidationError(
                f"{path_type} does not exist: {path}",
                details={
                    "recipe": self.source_path,
                    "path_type": path_type,
                    "path": path,
                    "hint": hint,
                },
            )
        if not os.path.isdir(path):
            raise exceptions.RecipeValidationError(
                f"{path_type} is not a directory: {path}",
                details={"path": path, "type": "expected_directory"},
            )
