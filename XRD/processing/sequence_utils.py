# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Sequence Processing Utilities
==============================
Utilities for splitting multi-peak recipes into single-peak sub-recipes
and recombining the results into a single multi-peak dataset.

Author(s): William Gonzalez
Date: March 2026
"""

import copy
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from XRD.core.data_structures import GSASParams, XRDDataset

from XRD.core.logging_config import get_logger

logger = get_logger(__name__)


def split_recipe_by_peaks(recipe: dict) -> list[dict]:
    """
    Split a multi-peak recipe into N single-peak sub-recipes.

    Each sub-recipe is a deep copy of the original with ``active_peaks``
    containing only one element.  ``AVAILABLE_PEAKS`` (background /
    interference peaks) is preserved in every sub-recipe.

    Args:
        recipe: Original recipe dict with potentially multiple active_peaks.

    Returns:
        List of recipe dicts, each with exactly one active_peak.
        If the recipe already has <=1 peak, returns ``[recipe]`` (no copy).
    """
    active_peaks = recipe.get("active_peaks", [])
    if len(active_peaks) <= 1:
        return [recipe]

    sub_recipes = []
    for i in range(len(active_peaks)):
        sub = copy.deepcopy(recipe)
        sub["active_peaks"] = [sub["active_peaks"][i]]
        sub_recipes.append(sub)

    return sub_recipes


def combine_datasets(
    datasets: list["XRDDataset"],
    combined_params: "GSASParams",
) -> "XRDDataset":
    """
    Combine N single-peak XRDDatasets into one multi-peak dataset.

    All datasets must share identical frame / azimuth / measurement
    dimensions.  The combined dataset uses the :class:`GSASParams` from
    the original multi-peak recipe.

    Args:
        datasets: List of single-peak XRDDataset objects (each n_peaks=1).
        combined_params: GSASParams with all active_peaks (original recipe).

    Returns:
        Combined XRDDataset with ``n_peaks == len(datasets)``.

    Raises:
        ValueError: If datasets list is empty or dimensions are incompatible.
    """
    from XRD.core.data_structures import XRDDataset

    if not datasets:
        raise ValueError("No datasets to combine")
    if len(datasets) == 1:
        return datasets[0]

    # --- validate compatible dimensions ---
    ref = datasets[0]
    for i, ds in enumerate(datasets[1:], 1):
        if ds.n_frames != ref.n_frames:
            raise ValueError(f"Dataset {i} has {ds.n_frames} frames, expected {ref.n_frames}")
        if ds.n_azimuths != ref.n_azimuths:
            raise ValueError(f"Dataset {i} has {ds.n_azimuths} azimuths, expected {ref.n_azimuths}")
        if ds.measurement_cols != ref.measurement_cols:
            raise ValueError(f"Dataset {i} measurement columns differ from dataset 0")

    n_peaks = len(datasets)

    # --- create combined dataset in construction mode ---
    combined = XRDDataset(
        n_peaks=n_peaks,
        n_frames=ref.n_frames,
        n_azimuths=ref.n_azimuths,
        measurement_cols=ref.measurement_cols,
        params=combined_params,
    )

    # --- copy per-peak data ---
    for i, ds in enumerate(datasets):
        if ds._construction_mode:
            combined._numpy_data[i] = ds._numpy_data[0]
            combined._numpy_frame_numbers[i] = ds._numpy_frame_numbers[0]
            combined._numpy_azimuth_angles[i] = ds._numpy_azimuth_angles[0]
        else:
            # Dataset already finalized → compute back to numpy
            assert ds.data is not None
            assert ds.frame_numbers is not None
            assert ds.azimuth_angles is not None
            combined._numpy_data[i] = ds.data[0].compute()
            combined._numpy_frame_numbers[i] = ds.frame_numbers[0].compute()
            combined._numpy_azimuth_angles[i] = ds.azimuth_angles[0].compute()

    # --- miller indices ---
    miller_indices = combined_params.get_miller_indices()
    combined.peak_miller_indices[: len(miller_indices)] = miller_indices

    # --- combine reference values ---
    if all(hasattr(ds, "reference_values") and ds.reference_values for ds in datasets):
        combined_ref = {}
        assert datasets[0].reference_values is not None
        for col in datasets[0].reference_values:
            arrays = []
            for ds in datasets:
                assert ds.reference_values is not None
                arr = ds.reference_values[col]
                # Ensure 2-D so we can stack along axis 0
                if arr.ndim == 1:
                    arr = arr[np.newaxis, :]
                arrays.append(arr[0] if arr.shape[0] == 1 else arr)
            combined_ref[col] = np.stack(arrays, axis=0)
        combined.reference_values = combined_ref
        combined.reference_d = combined_ref.get("d")
    else:
        combined.reference_values = None
        combined.reference_d = None

    # --- powder pattern data (peak-independent, take from first) ---
    for attr in ("two_theta", "intensity_avg", "intensity_full"):
        val = getattr(datasets[0], attr, None)
        setattr(combined, attr, val)

    # --- union failed frames ---
    all_failed = set()
    for ds in datasets:
        if hasattr(ds, "failed_frames") and ds.failed_frames:
            all_failed.update(ds.failed_frames)
    combined.failed_frames = sorted(all_failed)

    # --- finalize (numpy → dask) ---
    combined.finalize()

    assert combined.data is not None  # set by finalize()
    logger.info(f"Combined {n_peaks} single-peak datasets into shape {combined.data.shape}")
    return combined
