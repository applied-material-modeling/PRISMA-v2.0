# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
I/O Operations for PRISMA
=========================
Handles Zarr serialization and deserialization for XRD datasets.
Separated from data_structures.py to adhere to Single Responsibility Principle.

Author(s): William Gonzalez
Date: October 2025
"""

import json
import os
import shutil
from enum import Enum
from typing import Any

import numpy as np


class PrismaJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles Enum and numpy types."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, Enum):
            return obj.name
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


import dask.array as da
import zarr

# Zarr v3 codec import (v2 uses numcodecs instead). This is a capability probe:
# the import succeeding is what tells us v3 codecs are available.
ZARR_V3 = zarr.__version__.startswith("3")
if ZARR_V3:
    try:
        from zarr.codecs import BloscCname, BloscCodec, BloscShuffle  # noqa: F401
    except ImportError:
        ZARR_V3 = False

# Type Checking only to avoid runtime circular imports
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from XRD.core.data_structures import GSASParams, XRDDataset

from XRD.core.logging_config import get_logger

logger = get_logger(__name__)


def save_dataset(dataset: "XRDDataset", path: str) -> None:
    """
    Save XRDDataset to Zarr format.

    Args:
        dataset: The XRDDataset instance to save
        path: Directory path to save to
    """
    os.makedirs(path, exist_ok=True)

    # Ensure data is finalized
    if dataset.data is None:
        dataset.finalize()

    # After finalize(), the dask-backed arrays are guaranteed populated.
    assert dataset.data is not None
    assert dataset.frame_numbers is not None
    assert dataset.azimuth_angles is not None

    logger.info(f"Saving to {path}...")

    # Materialize dask → numpy (no-op if already numpy)
    # Required because dataset.data is a deeply nested lazy dask graph after
    # finalize() + calculate_delta() chains, which fails silently with to_zarr()
    # on MPI/HPC where no Dask scheduler is active.
    data_np = dataset.data.compute() if hasattr(dataset.data, "compute") else dataset.data
    frames_np = (
        dataset.frame_numbers.compute()
        if hasattr(dataset.frame_numbers, "compute")
        else dataset.frame_numbers
    )
    azimuths_np = (
        dataset.azimuth_angles.compute()
        if hasattr(dataset.azimuth_angles, "compute")
        else dataset.azimuth_angles
    )

    # Remove stale stores (prevents zarr v3 ContainsArrayError on re-runs)
    zarr_stores = [
        "data.zarr",
        "frame_numbers.zarr",
        "azimuth_angles.zarr",
        "reference_data.zarr",
        "two_theta.zarr",
        "intensity_avg.zarr",
        "intensity_full.zarr",
    ]
    for name in zarr_stores:
        store_path = os.path.join(path, name)
        if os.path.exists(store_path):
            shutil.rmtree(store_path)

    # Synchronous write — no task graph, no scheduler dependency
    zarr.save(os.path.join(path, "data.zarr"), data_np)
    zarr.save(os.path.join(path, "frame_numbers.zarr"), frames_np)
    zarr.save(os.path.join(path, "azimuth_angles.zarr"), azimuths_np)

    # Verify write succeeded by reading back and checking shape AND content.
    # NaN is the missing-data sentinel (see data_structures.py construction);
    # count finite values, not nonzero, to detect "no fits succeeded" datasets.
    data_store = os.path.join(path, "data.zarr")
    finite_count = int(np.sum(np.isfinite(data_np)))
    try:
        verify = cast("zarr.Array", zarr.open(data_store, mode="r"))
        if verify.shape != data_np.shape:
            raise RuntimeError(
                f"Zarr write verification failed: expected shape {data_np.shape}, "
                f"got {verify.shape}"
            )
    except Exception as e:
        raise RuntimeError(f"Zarr write verification failed for {data_store}: {e}") from e

    if finite_count == 0:
        logger.error(
            f"SAVE WARNING: Dataset has NO finite values! Shape={data_np.shape}. "
            f"Every fit failed or no fits ran."
        )
    else:
        logger.info(
            f"Verified: {data_np.shape}, {data_np.nbytes / 1e6:.1f} MB, "
            f"{finite_count} finite values"
        )

    # Save reference values as zarr array (instead of JSON)
    has_reference_data = False
    reference_cols = []
    if hasattr(dataset, "reference_values") and dataset.reference_values:
        reference_cols = sorted(dataset.reference_values.keys())
        ref_data = np.stack([dataset.reference_values[col] for col in reference_cols], axis=-1)
        zarr.save(os.path.join(path, "reference_data.zarr"), cast(Any, ref_data))
        has_reference_data = True
        logger.info(f"Saved reference_data.zarr: shape={ref_data.shape}, cols={reference_cols}")

    # Save per-frame raw reference values (if available)
    has_reference_raw = False
    reference_raw_cols: list[str] = []
    if hasattr(dataset, "reference_raw") and dataset.reference_raw is not None:
        zarr.save(os.path.join(path, "reference_raw.zarr"), cast(Any, dataset.reference_raw))
        reference_raw_cols = getattr(dataset, "reference_raw_cols", [])
        has_reference_raw = True
        logger.info(f"Saved reference_raw.zarr: shape={dataset.reference_raw.shape}")

    # Save powder pattern data (if available)
    has_intensity_avg = False
    has_intensity_full = False
    n_two_theta_bins = 0
    if hasattr(dataset, "two_theta") and dataset.two_theta is not None:
        zarr.save(os.path.join(path, "two_theta.zarr"), cast(Any, dataset.two_theta))
        n_two_theta_bins = len(dataset.two_theta)

    if hasattr(dataset, "intensity_avg") and dataset.intensity_avg is not None:
        avg_np = (
            dataset.intensity_avg.compute()
            if hasattr(dataset.intensity_avg, "compute")
            else dataset.intensity_avg
        )
        zarr.save(os.path.join(path, "intensity_avg.zarr"), avg_np)
        has_intensity_avg = True
        logger.info(f"Saved intensity_avg.zarr: shape={avg_np.shape}")

    if hasattr(dataset, "intensity_full") and dataset.intensity_full is not None:
        full_np = (
            dataset.intensity_full.compute()
            if hasattr(dataset.intensity_full, "compute")
            else dataset.intensity_full
        )
        zarr.save(os.path.join(path, "intensity_full.zarr"), full_np)
        has_intensity_full = True
        logger.info(f"Saved intensity_full.zarr: shape={full_np.shape}")

    # Save metadata (lightweight — no large arrays)
    metadata = {
        "n_peaks": dataset.n_peaks,
        "n_frames": dataset.n_frames,
        "n_azimuths": dataset.n_azimuths,
        "measurement_cols": dataset.measurement_cols,
        "col_idx": dataset.col_idx,
        "peak_miller_indices": dataset.peak_miller_indices.tolist()
        if isinstance(dataset.peak_miller_indices, np.ndarray)
        else list(dataset.peak_miller_indices),
        "has_reference_data": has_reference_data,
        "reference_cols": reference_cols,
        "has_reference_raw": has_reference_raw,
        "reference_raw_cols": reference_raw_cols,
        "has_intensity_avg": has_intensity_avg,
        "has_intensity_full": has_intensity_full,
        "n_two_theta_bins": n_two_theta_bins,
        "params": {
            "sample": dataset.params.sample,
            "setting": getattr(dataset.params, "setting", "Unknown"),
            "stage": dataset.params.stage.name,
            "spacing": dataset.params.spacing,
            "azimuths": dataset.params.azimuths,
            "frames": dataset.params.frames,
            "exposure": getattr(dataset.params, "exposure", "019"),
            "y_axis_label": getattr(dataset.params, "y_axis_label", None),
            "notes": getattr(dataset.params, "notes", ""),
            "rolling_window": getattr(dataset.params, "rolling_window", 0),
            "rolling_mode": getattr(dataset.params, "rolling_mode", "mean"),
            "snr_threshold": getattr(dataset.params, "snr_threshold", 3.0),
            "suppress_rejected_peaks": getattr(dataset.params, "suppress_rejected_peaks", True),
            "local_rwp_max": getattr(dataset.params, "local_rwp_max", None),
            "active_peaks": [
                {
                    "name": peak.name,
                    "miller_index": peak.miller_index,
                    "position": peak.position,
                    "limits": peak.limits,
                }
                for peak in dataset.params.active_peaks
            ]
            if hasattr(dataset.params, "active_peaks")
            else [],
        },
        "created": dataset.created_timestamp if hasattr(dataset, "created_timestamp") else None,
        "failed_frames": dataset.failed_frames if hasattr(dataset, "failed_frames") else [],
    }

    with open(os.path.join(path, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2, cls=PrismaJSONEncoder)

    logger.info("Saved successfully!")


def load_dataset(path: str, params: "GSASParams", dataset_cls: "type[XRDDataset]") -> "XRDDataset":
    """
    Load XRDDataset from Zarr format.

    Args:
        path: Path to dataset directory
        params: GSASParams to associate with loaded data
        dataset_cls: class to instantiate (XRDDataset)

    Returns:
        New XRDDataset instance
    """
    # Load metadata
    with open(f"{path}/metadata.json") as f:
        metadata = json.load(f)

    # Create instance
    created_ts = metadata.get("created", None)
    instance = dataset_cls(
        metadata["n_peaks"],
        metadata["n_frames"],
        metadata["n_azimuths"],
        metadata["measurement_cols"],
        params,
        created_timestamp=created_ts,
    )

    # Skip construction mode, load directly as dask
    instance._construction_mode = False

    # Load data arrays
    instance.data = da.from_zarr(f"{path}/data.zarr")
    instance.frame_numbers = da.from_zarr(f"{path}/frame_numbers.zarr")
    instance.azimuth_angles = da.from_zarr(f"{path}/azimuth_angles.zarr")

    # The constructor allocated full-size _numpy_* backing arrays for the
    # construction path, but a loaded dataset is already finalized (construction
    # mode off above, data served from zarr) and never reads them — release them
    # so each open does not carry a dead full-size copy of the cube.
    instance._numpy_data = None
    instance._numpy_frame_numbers = None
    instance._numpy_azimuth_angles = None

    # Load metadata
    instance.col_idx = metadata["col_idx"]
    instance.peak_miller_indices = np.array(metadata["peak_miller_indices"])

    # Load reference values (three-tier fallback)
    ref_zarr_path = os.path.join(path, "reference_data.zarr")
    if os.path.exists(ref_zarr_path):
        # New format: zarr array + column names in metadata
        ref_data = cast(np.ndarray, cast("zarr.Array", zarr.open(ref_zarr_path, mode="r"))[:])
        ref_cols = metadata.get("reference_cols", [])
        if ref_cols and ref_data.ndim >= 2:
            # Last axis is always the measurement columns
            instance.reference_values = {col: ref_data[..., i] for i, col in enumerate(ref_cols)}
            instance.reference_d = instance.reference_values.get("d")
            logger.info(f"Loaded reference_data.zarr: {ref_data.shape}, cols={ref_cols}")
        else:
            logger.warning(
                f"reference_data.zarr exists but has unexpected format "
                f"(shape={ref_data.shape}, cols={ref_cols})"
            )
            instance.reference_d = None
            instance.reference_values = None
    elif "reference_values" in metadata and metadata["reference_values"] is not None:
        # Old format: JSON dict of arrays in metadata
        instance.reference_values = {
            key: np.array(values) for key, values in metadata["reference_values"].items()
        }
        instance.reference_d = instance.reference_values.get("d")
    elif "reference_d" in metadata and metadata["reference_d"] is not None:
        # Oldest format: only reference_d in metadata
        instance.reference_d = np.array(metadata["reference_d"])
        instance.reference_values = None
    else:
        instance.reference_d = None
        instance.reference_values = None

    # Load per-frame raw reference values (graceful — missing file is fine)
    raw_zarr_path = os.path.join(path, "reference_raw.zarr")
    if os.path.exists(raw_zarr_path):
        instance.reference_raw = cast(
            np.ndarray, cast("zarr.Array", zarr.open(raw_zarr_path, mode="r"))[:]
        )
        instance.reference_raw_cols = metadata.get("reference_raw_cols", [])
        logger.info(f"Loaded reference_raw.zarr: {instance.reference_raw.shape}")
    else:
        instance.reference_raw = None
        instance.reference_raw_cols = []

    # Load powder pattern data (graceful — missing files are fine)
    two_theta_path = os.path.join(path, "two_theta.zarr")
    avg_path = os.path.join(path, "intensity_avg.zarr")
    full_path = os.path.join(path, "intensity_full.zarr")

    if os.path.exists(two_theta_path):
        instance.two_theta = cast(
            np.ndarray, cast("zarr.Array", zarr.open(two_theta_path, mode="r"))[:]
        )
    else:
        instance.two_theta = None

    if os.path.exists(avg_path):
        instance.intensity_avg = da.from_zarr(avg_path)
    else:
        instance.intensity_avg = None

    if os.path.exists(full_path):
        instance.intensity_full = da.from_zarr(full_path)
    else:
        instance.intensity_full = None

    return instance
