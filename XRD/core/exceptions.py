# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
PRISMA Custom Exceptions
========================

Hierarchical exception classes for structured error handling throughout PRISMA.
All exceptions inherit from PRISMAError for consistent catching and handling.

Usage:
    from XRD.core.exceptions import RecipeValidationError, GSASProcessingError

    try:
        validate_recipe(recipe_data)
    except RecipeValidationError as e:
        logger.error(f"Invalid recipe: {e}")
        raise

Exception Hierarchy:
    PRISMAError (base)
    ├── ConfigurationError
    │   └── WorkspaceError
    ├── RecipeError
    │   ├── RecipeValidationError
    │   └── RecipeNotFoundError
    ├── ProcessingError
    │   ├── GSASProcessingError
    │   ├── ImageLoadError
    │   └── PeakFittingError
    ├── DatasetError
    │   ├── DatasetNotFoundError
    │   ├── DatasetCorruptedError
    │   └── ZarrStorageError
    └── GUIError
        └── VisualizationError

Author: William Gonzalez
Date: January 2026
Version: 1.2.0
"""

from __future__ import annotations

from typing import Any


class PRISMAError(Exception):
    """
    Base exception for all PRISMA errors.

    All custom exceptions inherit from this class, allowing code to catch
    all PRISMA-specific errors with a single except clause.

    Attributes:
        message: Human-readable error description.
        details: Optional dictionary with additional context.

    Example:
        try:
            process_recipe(recipe)
        except PRISMAError as e:
            logger.exception(f"PRISMA error: {e}")
            show_error_dialog(str(e))
    """

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        self.message = message
        self.details = details or {}
        super().__init__(self.message)

    def __str__(self) -> str:
        if self.details:
            detail_str = ", ".join(f"{k}={v!r}" for k, v in self.details.items())
            return f"{self.message} ({detail_str})"
        return self.message

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.message!r}, details={self.details!r})"


# =============================================================================
# Configuration Errors
# =============================================================================


class ConfigurationError(PRISMAError):
    """
    Invalid or missing configuration.

    Raised when PRISMA configuration is invalid, missing required fields,
    or cannot be loaded from disk.

    Example:
        if not config.get("gsas_path"):
            raise ConfigurationError(
                "GSAS-II path not configured",
                details={"config_file": str(config_path)}
            )
    """

    pass


class WorkspaceError(ConfigurationError):
    """
    Workspace-related configuration errors.

    Raised when the workspace directory is invalid, inaccessible,
    or missing required subdirectories.

    Example:
        if not workspace_path.exists():
            raise WorkspaceError(
                "Workspace directory does not exist",
                details={"path": str(workspace_path)}
            )
    """

    pass


# =============================================================================
# Recipe Errors
# =============================================================================


class RecipeError(PRISMAError):
    """
    Base class for recipe-related errors.

    Covers all errors related to recipe creation, loading, validation,
    and execution.
    """

    pass


class RecipeValidationError(RecipeError):
    """
    Recipe validation failed.

    Raised when a recipe file contains invalid data, missing required fields,
    or values outside acceptable ranges.

    Example:
        if recipe.get("frames", (0, 0))[1] <= recipe.get("frames", (0, 0))[0]:
            raise RecipeValidationError(
                "End frame must be greater than start frame",
                details={
                    "recipe": recipe_name,
                    "frames": recipe.get("frames"),
                }
            )
    """

    pass


class RecipeNotFoundError(RecipeError):
    """
    Recipe file not found.

    Raised when attempting to load a recipe that doesn't exist
    at the specified path.

    Example:
        if not recipe_path.exists():
            raise RecipeNotFoundError(
                f"Recipe file not found: {recipe_path.name}",
                details={"path": str(recipe_path)}
            )
    """

    pass


# =============================================================================
# Processing Errors
# =============================================================================


class ProcessingError(PRISMAError):
    """
    Base class for data processing errors.

    Covers all errors during image processing, peak fitting,
    and data generation pipelines.
    """

    pass


class GSASProcessingError(ProcessingError):
    """
    GSAS-II processing failed.

    Raised when GSAS-II refinement, integration, or script execution fails.
    Often wraps underlying G2script errors with additional context.

    Example:
        try:
            gpx.Refine()
        except Exception as e:
            raise GSASProcessingError(
                f"GSAS-II refinement failed for frame {frame_idx}",
                details={
                    "frame": frame_idx,
                    "image": image_path,
                    "original_error": str(e),
                }
            ) from e
    """

    pass


class ImageLoadError(ProcessingError):
    """
    Image file loading failed.

    Raised when an image file cannot be read, is corrupted,
    or has an unsupported format.

    Example:
        try:
            data = fabio.open(image_path).data
        except Exception as e:
            raise ImageLoadError(
                f"Failed to load image: {image_path.name}",
                details={
                    "path": str(image_path),
                    "format": image_path.suffix,
                    "original_error": str(e),
                }
            ) from e
    """

    pass


class PeakFittingError(ProcessingError):
    """
    Peak fitting or refinement failed.

    Raised when peak fitting does not converge, produces invalid results,
    or encounters numerical issues.

    Example:
        if fitted_position < 0 or fitted_position > 180:
            raise PeakFittingError(
                f"Peak fitting produced invalid position: {fitted_position}",
                details={
                    "peak": peak_name,
                    "expected_position": expected_pos,
                    "fitted_position": fitted_position,
                }
            )
    """

    pass


# =============================================================================
# Dataset Errors
# =============================================================================


class DatasetError(PRISMAError):
    """
    Base class for XRDDataset-related errors.

    Covers all errors related to dataset creation, loading, saving,
    and data access operations.
    """

    pass


class DatasetNotFoundError(DatasetError):
    """
    Dataset directory or files not found.

    Raised when attempting to load a dataset that doesn't exist
    or is missing required files (data.zarr, metadata.json).

    Example:
        if not zarr_path.exists():
            raise DatasetNotFoundError(
                f"Dataset not found: {zarr_path.name}",
                details={"path": str(zarr_path)}
            )
    """

    pass


class DatasetCorruptedError(DatasetError):
    """
    Dataset data is corrupted or inconsistent.

    Raised when dataset files exist but contain invalid data,
    have mismatched dimensions, or fail integrity checks.

    Example:
        if data.shape != expected_shape:
            raise DatasetCorruptedError(
                "Dataset dimensions do not match metadata",
                details={
                    "expected_shape": expected_shape,
                    "actual_shape": data.shape,
                    "path": str(dataset_path),
                }
            )
    """

    pass


class ZarrStorageError(DatasetError):
    """
    Zarr storage operation failed.

    Raised when Zarr read/write operations fail due to I/O errors,
    codec issues, or storage backend problems.

    Example:
        try:
            zarr.save(path, data)
        except Exception as e:
            raise ZarrStorageError(
                f"Failed to save dataset to Zarr: {path}",
                details={
                    "path": str(path),
                    "operation": "save",
                    "original_error": str(e),
                }
            ) from e
    """

    pass


# =============================================================================
# GUI Errors
# =============================================================================


class GUIError(PRISMAError):
    """
    Base class for GUI-related errors.

    Covers all errors in the PyQt5 GUI layer that should be
    displayed to users or logged for debugging.
    """

    pass


class VisualizationError(GUIError):
    """
    Visualization generation failed.

    Raised when plot/heatmap generation fails due to invalid data,
    matplotlib errors, or export issues.

    Example:
        try:
            fig = create_heatmap(data, params)
        except Exception as e:
            raise VisualizationError(
                "Failed to generate heatmap",
                details={
                    "peak": peak_name,
                    "measurement": measurement,
                    "original_error": str(e),
                }
            ) from e
    """

    pass


# =============================================================================
# Convenience Functions
# =============================================================================


def wrap_exception(
    exception: Exception,
    wrapper_class: type[PRISMAError],
    message: str,
    **details: Any,
) -> PRISMAError:
    """
    Wrap a generic exception in a PRISMA exception with context.

    Preserves the original exception chain while adding PRISMA-specific
    error classification and context details.

    Args:
        exception: The original exception to wrap.
        wrapper_class: The PRISMA exception class to use.
        message: Human-readable error message.
        **details: Additional context to include in the error.

    Returns:
        A new PRISMA exception wrapping the original.

    Example:
        try:
            result = external_library.process(data)
        except ExternalError as e:
            raise wrap_exception(
                e,
                ProcessingError,
                "External processing failed",
                data_shape=data.shape,
            ) from e
    """
    details["original_error"] = str(exception)
    details["original_type"] = type(exception).__name__
    return wrapper_class(message, details=details)
