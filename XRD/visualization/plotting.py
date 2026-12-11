# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Plotting Logic
==============
Visualization and plotting functions for XRD data.
Decoupled from core processing logic.
"""

import json
import logging
import os
import time
from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np


class PrismaJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles Enum and numpy types."""

    def default(self, obj):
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
import matplotlib.pyplot as plt
import numcodecs
import zarr
from dask import compute, delayed

# Zarr v3 codec import (v2 uses numcodecs instead)
_ZARR_V3 = zarr.__version__.startswith("3")
if _ZARR_V3:
    try:
        from zarr.codecs import BloscCodec
    except ImportError:
        _ZARR_V3 = False

# Configure logging
logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from XRD.core.data_structures import GSASParams


def _verify_zarr_store(store_path: str, expected_array: np.ndarray) -> int:
    """Reopen a just-written zarr array and confirm it fully persisted.

    Guards against silent short writes (e.g. a ``dask.to_zarr`` cut off under
    memory pressure) that would otherwise look successful downstream and leave a
    truncated dataset on disk (missing chunks read back as the fill value 0).

    Compares the on-disk shape and total signal (nan-safe sum, read back in a
    chunked/bounded-memory pass) against the in-memory source. This correctly
    handles legitimately all-zero data (both sums are 0) while still catching a
    truncation, where the missing frames read as 0 and lower the on-disk sum.
    Raises ``RuntimeError`` on mismatch. Returns the persisted frame count.
    """
    z = zarr.open(store_path, mode="r")
    if tuple(z.shape) != tuple(expected_array.shape):
        raise RuntimeError(
            f"zarr write shape mismatch at {store_path}: got {tuple(z.shape)}, "
            f"expected {tuple(expected_array.shape)}"
        )
    disk_sum = float(da.from_zarr(store_path).sum().compute())
    expected_sum = float(np.nansum(expected_array))
    if not np.isclose(disk_sum, expected_sum, rtol=1e-5, atol=1.0):
        raise RuntimeError(
            f"zarr write INCOMPLETE/corrupt at {store_path}: on-disk signal {disk_sum:.6g} "
            f"!= expected {expected_sum:.6g}. The write was likely interrupted (out of memory "
            f"or disk error); the dataset on disk is truncated."
        )
    return int(z.shape[0])


def save_intensity_data_to_zarr(
    powder_data_list: list[list[dict]],
    params: "GSASParams",
    sample_frames: list,
    output_dir: str,
    reference_powder_data_list: list[list[dict]] | None = None,
) -> None:
    """
    Save intensity plot data to Zarr format before plotting.

    Structure: (n_frames, n_azimuths, n_two_theta_points)
    Similar to XRDDataset format but for raw intensity patterns.

    When ``reference_powder_data_list`` is provided (from
    ``integrate_reference_images``), the integrated reference pattern is stored
    alongside the sample data in separate sub-stores — mirroring how a fitted
    XRDDataset keeps ``reference_data.zarr``/``reference_raw.zarr`` next to
    ``data.zarr``:

    - ``reference_intensity.zarr``      (n_azimuths, n_two_theta) — median over ref frames
    - ``reference_intensity_raw.zarr``  (n_ref_frames, n_azimuths, n_two_theta) — per-frame

    The reference uses the same 2θ grid as the sample by construction; if the
    axes do not match it is skipped with a warning rather than written
    inconsistently.

    Args:
        powder_data_list: List of powder data (one list per frame, each containing dicts per azimuth)
        params: GSAS processing parameters
        sample_frames: Frame information for labeling
        output_dir: Directory where plots will be saved
        reference_powder_data_list: Optional reference powder data (frames × azimuths),
            same structure as ``powder_data_list``. ``None`` → no reference stored.
    """
    logger.info("=" * 70)
    logger.info("SAVING INTENSITY DATA TO ZARR")
    logger.info("=" * 70)

    if not powder_data_list:
        logger.warning("No powder data to save — skipping zarr export")
        return

    # Determine dimensions
    n_frames = len(powder_data_list)
    n_azimuths = len(powder_data_list[0]) if powder_data_list else 0
    n_two_theta_points = (
        len(powder_data_list[0][0]["two_theta"]) if powder_data_list and powder_data_list[0] else 0
    )

    logger.info("Data dimensions:")
    logger.info(f"  Frames: {n_frames}")
    logger.info(f"  Azimuths per frame: {n_azimuths}")
    logger.info(f"  2θ points per pattern: {n_two_theta_points}")

    # Create zarr subdirectory in output_dir
    zarr_dir = os.path.join(output_dir, "intensity_data.zarr")
    os.makedirs(zarr_dir, exist_ok=True)

    # Initialize arrays
    intensity_data = np.zeros((n_frames, n_azimuths, n_two_theta_points), dtype=np.float32)
    azimuth_angles = np.zeros(n_azimuths, dtype=np.float32)
    frame_numbers = np.zeros(n_frames, dtype=np.int32)
    two_theta_array = None  # Will be extracted from first frame (should be identical for all)

    # Populate arrays
    logger.info("Collecting data from powder patterns...")
    for frame_idx, powder_data_frame in enumerate(powder_data_list):
        if frame_idx < len(sample_frames):
            frame_numbers[frame_idx] = sample_frames[frame_idx].frame_index
        else:
            frame_numbers[frame_idx] = frame_idx  # Fallback

        for az_idx, az_data in enumerate(powder_data_frame):
            # Store intensity data
            intensity_data[frame_idx, az_idx, :] = az_data["intensity"]

            # Store azimuth angle (same for all frames)
            if frame_idx == 0:
                azimuth_angles[az_idx] = az_data["azimuth"]

            # Store 2θ array (should be identical for all frames/azimuths)
            if two_theta_array is None:
                two_theta_array = az_data["two_theta"].astype(np.float32)

    # Configure Zarr compression (same as XRDDataset)
    zarr_version = getattr(zarr, "__version__", "3.0.0")

    if zarr_version.startswith("3"):
        logger.debug(f"Using Zarr v3 ({zarr_version}) with optimized BloscCodec...")
        # dask's to_zarr routes through zarr.create_array in v3, which takes
        # `compressors=` (not the array-level `codecs=[serializer, ...]` kwarg —
        # that is only accepted by zarr.save/save_array). The default BytesCodec
        # serializer is applied automatically.
        codec = BloscCodec(cname="zstd", clevel=3, shuffle="shuffle", typesize=4)
        zarr_kwargs = {"compressors": codec}
    else:
        logger.debug(f"Using Zarr v2 ({zarr_version}) with compressor fallback...")
        fallback_codec = numcodecs.Blosc(cname="zstd", clevel=3, shuffle=numcodecs.Blosc.SHUFFLE)
        zarr_kwargs = {"compressor": fallback_codec}

    # Convert to dask arrays for efficient zarr saving
    logger.debug("Converting to Dask arrays for efficient storage...")
    intensity_dask = da.from_array(
        intensity_data, chunks=(min(10, n_frames), n_azimuths, n_two_theta_points)
    )
    azimuth_dask = da.from_array(azimuth_angles, chunks=n_azimuths)
    frame_dask = da.from_array(frame_numbers, chunks=n_frames)
    two_theta_dask = da.from_array(two_theta_array, chunks=n_two_theta_points)

    # Save to zarr
    logger.info("Writing data to Zarr files...")
    intensity_dask.to_zarr(f"{zarr_dir}/intensity.zarr", overwrite=True, **zarr_kwargs)
    azimuth_dask.to_zarr(f"{zarr_dir}/azimuth_angles.zarr", overwrite=True, **zarr_kwargs)
    frame_dask.to_zarr(f"{zarr_dir}/frame_numbers.zarr", overwrite=True, **zarr_kwargs)
    two_theta_dask.to_zarr(f"{zarr_dir}/two_theta.zarr", overwrite=True, **zarr_kwargs)

    # Verify the (large) intensity store actually landed on disk in full — a silent
    # short write would otherwise be reported as success and leave a truncated dataset.
    persisted_frames = _verify_zarr_store(
        f"{zarr_dir}/intensity.zarr", expected_array=intensity_data
    )

    # Save reference intensity (if provided) in separate sub-stores — mirrors the
    # fitted XRDDataset's reference_data.zarr/reference_raw.zarr convention.
    has_reference = False
    n_ref_frames = 0
    if reference_powder_data_list:
        n_ref_frames = len(reference_powder_data_list)
        ref_n_azimuths = len(reference_powder_data_list[0]) if reference_powder_data_list[0] else 0
        ref_two_theta = (
            reference_powder_data_list[0][0]["two_theta"]
            if ref_n_azimuths and n_ref_frames
            else None
        )
        ref_n_two_theta = len(ref_two_theta) if ref_two_theta is not None else 0

        if ref_n_azimuths != n_azimuths or ref_n_two_theta != n_two_theta_points:
            logger.warning(
                f"Reference axes mismatch (azimuths {ref_n_azimuths} vs {n_azimuths}, "
                f"2θ points {ref_n_two_theta} vs {n_two_theta_points}) — skipping reference store"
            )
        elif two_theta_array is not None and not np.allclose(
            ref_two_theta, two_theta_array, atol=1e-4
        ):
            logger.warning(
                "Reference 2θ grid differs from sample 2θ grid — skipping reference store"
            )
        else:
            # Per-frame raw reference: (n_ref_frames, n_azimuths, n_two_theta_points)
            ref_raw = np.zeros((n_ref_frames, n_azimuths, n_two_theta_points), dtype=np.float32)
            for ref_frame_idx, ref_frame in enumerate(reference_powder_data_list):
                for az_idx, az_data in enumerate(ref_frame):
                    ref_raw[ref_frame_idx, az_idx, :] = az_data["intensity"]

            # Aggregated reference pattern: median across ref frames (matches the
            # fitted pipeline's reference aggregation and is robust to outliers).
            ref_agg = np.median(ref_raw, axis=0).astype(np.float32)  # (n_azimuths, n_two_theta)

            ref_agg_dask = da.from_array(ref_agg, chunks=(n_azimuths, n_two_theta_points))
            ref_raw_dask = da.from_array(
                ref_raw, chunks=(min(10, n_ref_frames), n_azimuths, n_two_theta_points)
            )
            ref_agg_dask.to_zarr(
                f"{zarr_dir}/reference_intensity.zarr", overwrite=True, **zarr_kwargs
            )
            ref_raw_dask.to_zarr(
                f"{zarr_dir}/reference_intensity_raw.zarr", overwrite=True, **zarr_kwargs
            )
            has_reference = True
            logger.info(
                f"Saved reference_intensity.zarr {ref_agg.shape} + "
                f"reference_intensity_raw.zarr {ref_raw.shape} ({n_ref_frames} ref frames)"
            )

    # Save metadata
    metadata = {
        "n_frames": int(n_frames),
        "n_azimuths": int(n_azimuths),
        "n_two_theta_points": int(n_two_theta_points),
        "data_shape": [int(n_frames), int(n_azimuths), int(n_two_theta_points)],
        "two_theta_range": [float(two_theta_array[0]), float(two_theta_array[-1])]
        if two_theta_array is not None
        else [],
        "frame_range": [int(frame_numbers[0]), int(frame_numbers[-1])]
        if len(frame_numbers) > 0
        else [],
        "azimuth_range": [float(azimuth_angles[0]), float(azimuth_angles[-1])]
        if len(azimuth_angles) > 0
        else [],
        "params": {
            "sample": params.sample,
            "setting": getattr(params, "setting", "Unknown"),
            "stage": params.stage.name if hasattr(params.stage, "name") else str(params.stage),
            "spacing": params.spacing,
            "active_peaks": [
                {
                    "name": peak.name,
                    "miller_index": peak.miller_index,
                    "position": peak.position,
                    "limits": peak.limits,
                }
                for peak in params.active_peaks
            ]
            if hasattr(params, "active_peaks")
            else [],
        },
        "created": datetime.now().isoformat(),
        "description": "Raw intensity patterns from powder diffraction data before fitting",
        "has_reference": bool(has_reference),
        "n_ref_frames": int(n_ref_frames) if has_reference else 0,
        "reference_aggregation": "median" if has_reference else None,
        "reference_note": (
            "Integrated reference powder patterns (same 2θ binning as sample); "
            "reference_intensity.zarr = median across ref frames, "
            "reference_intensity_raw.zarr = per-frame."
        )
        if has_reference
        else None,
    }

    with open(f"{zarr_dir}/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, cls=PrismaJSONEncoder)

    # Calculate file sizes
    try:
        total_size = sum(
            os.path.getsize(os.path.join(zarr_dir, f))
            for f in os.listdir(zarr_dir)
            if os.path.isfile(os.path.join(zarr_dir, f))
        ) / (1024**2)

        uncompressed_size = intensity_data.nbytes / (1024**2)
        compression_ratio = (
            (1 - total_size / uncompressed_size) * 100 if uncompressed_size > 0 else 0
        )

        logger.info("=" * 70)
        logger.info("INTENSITY DATA SAVED SUCCESSFULLY")
        logger.info("=" * 70)
        logger.info(f"Output directory: {zarr_dir}")
        logger.info(
            f"Data shape: {intensity_data.shape} (frames × azimuths × 2θ points); "
            f"{persisted_frames} frames verified on disk"
        )
        logger.info(f"Uncompressed size: {uncompressed_size:.1f} MB")
        logger.info(f"Compressed size: {total_size:.1f} MB")
        logger.info(f"Compression ratio: {compression_ratio:.1f}%")
        logger.info("=" * 70)
    except Exception as e:
        logger.warning(f"Could not calculate file sizes: {e}")


def _create_single_plot(
    two_theta: np.ndarray,
    intensity: np.ndarray,
    frame_number: int,
    azimuth: float,
    sample: str,
    setting: str,
    stage: str,
    output_dir: str,
    global_min_2theta: float,
    global_max_2theta: float,
    global_min_intensity: float,
    global_max_intensity: float,
) -> bool:
    """
    Worker function to create a single intensity plot (non-delayed, uses threaded scheduler).
    """

    # Create plot with FIXED limits for ML consistency (NO TITLE to prevent overfitting)
    # Use matplotlib.figure.Figure for non-GUI, headless plotting
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(1, 1, 1)

    ax.plot(two_theta, intensity, "k-", linewidth=0.8, alpha=0.8)
    ax.set_xlabel("2θ (degrees)", fontweight="bold")
    ax.set_ylabel("Intensity (counts)", fontweight="bold")
    # NO TITLE - prevents ML model from learning text patterns instead of diffraction features
    ax.grid(True, alpha=0.3, linestyle="--")

    # Apply fixed limits - CRITICAL for ML processing
    ax.set_xlim(global_min_2theta, global_max_2theta)
    ax.set_ylim(global_min_intensity, global_max_intensity)

    fig.tight_layout()

    # Save as TIFF with robust filename containing all metadata
    # Organize by frame (each frame folder contains all azimuths)
    frame_folder = os.path.join(output_dir, f"Frame{frame_number:04d}")
    filename = f"{sample}_{setting}_{stage}_Frame{frame_number:04d}_Az{int(azimuth):+04d}.tiff"
    output_path = os.path.join(frame_folder, filename)

    # Save with LZW compression for faster I/O (5x smaller files)
    try:
        fig.savefig(
            output_path,
            format="tiff",
            dpi=600,
            bbox_inches="tight",
            pil_kwargs={"compression": "tiff_lzw"},
        )
    except Exception:
        # Fallback if compression not supported or path issue
        fig.savefig(output_path, format="tiff", dpi=600, bbox_inches="tight")

    plt.close(fig)

    return True


def plot_intensity_patterns(
    powder_data_list: list[list[dict]],
    params: "GSASParams",
    sample_frames: list,
    generate_plots: bool = True,
    reference_powder_data_list: list[list[dict]] | None = None,
) -> str:
    """
    Batch-plot powder pattern intensity data using parallel Dask execution.

    Returns:
        The output directory where ``intensity_data.zarr`` (and any plots) were
        written, so callers can report/link to the results.

    Args:
        powder_data_list: List of powder data (one list per frame, each containing dicts per azimuth)
        params: GSAS processing parameters
        sample_frames: Frame information for labeling
        generate_plots: If True, generate TIFF plots; if False, only save zarr data
        reference_powder_data_list: Optional reference powder data (frames × azimuths)
            from ``integrate_reference_images``; persisted alongside the sample
            intensity in ``intensity_data.zarr``. ``None`` → no reference stored.
    """

    # Set matplotlib rcParams for consistent output
    plt.rcParams["figure.dpi"] = 600
    plt.rcParams["savefig.dpi"] = 600
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.labelsize"] = 12
    plt.rcParams["axes.titlesize"] = 14

    # Create output directory using new structure
    from XRD.utils.path_manager import get_timestamp

    timestamp = get_timestamp()

    # For intensity plots, we use dataset-level path (not per-peak)
    if hasattr(params, "intensity_plot_path"):
        output_dir = params.intensity_plot_path(timestamp)
    else:
        # Fallback if method not available (during testing or weird state)
        output_dir = os.path.join(params.home_dir, "IntensityPlots", timestamp)

    os.makedirs(output_dir, exist_ok=True)

    logger.info(f"Saving intensity plots to: {output_dir}")
    logger.info("Pre-computing global axis limits for ML consistency...")

    # Pre-compute global limits across ALL data for consistent ML input
    global_min_2theta = float("inf")
    global_max_2theta = float("-inf")
    global_min_intensity = float("inf")
    global_max_intensity = float("-inf")

    for powder_data_frame in powder_data_list:
        for az_data in powder_data_frame:
            two_theta = az_data["two_theta"]
            intensity = az_data["intensity"]

            global_min_2theta = min(global_min_2theta, np.min(two_theta))
            global_max_2theta = max(global_max_2theta, np.max(two_theta))
            global_min_intensity = min(global_min_intensity, np.min(intensity))
            global_max_intensity = max(global_max_intensity, np.max(intensity))

    # Add 5% padding to intensity for visual clarity
    intensity_range = global_max_intensity - global_min_intensity
    global_min_intensity -= 0.05 * intensity_range
    global_max_intensity += 0.05 * intensity_range

    # Report limits for verification
    logger.info(f"Global 2θ range: [{global_min_2theta:.3f}, {global_max_2theta:.3f}] degrees")
    logger.info(
        f"Global intensity range: [{global_min_intensity:.1f}, {global_max_intensity:.1f}] counts"
    )

    # Save intensity data to Zarr before plotting
    # (Calls the function in this module)
    save_intensity_data_to_zarr(
        powder_data_list,
        params,
        sample_frames,
        output_dir,
        reference_powder_data_list=reference_powder_data_list,
    )

    # If only saving zarr data, skip plot generation
    if not generate_plots:
        logger.info("=" * 70)
        logger.info("INTENSITY DATA EXPORT COMPLETE (ZARR ONLY)")
        logger.info("=" * 70)
        logger.info("Plots skipped - only Zarr data generated")
        logger.info(f"Output directory: {output_dir}")
        logger.info("=" * 70)
        return output_dir

    # Pre-create all frame subfolders to avoid race conditions
    logger.info("Creating frame subfolders...")
    unique_frames = set()
    for frame_info in sample_frames:
        unique_frames.add(frame_info.frame_index)

    for frame_num in sorted(unique_frames):
        frame_folder = os.path.join(output_dir, f"Frame{frame_num:04d}")
        os.makedirs(frame_folder, exist_ok=True)

    logger.info(f"Created {len(unique_frames)} frame folders")

    # Extract simple types from params (avoid serializing complex objects)
    sample = params.sample
    setting = getattr(params, "setting", "Unknown")
    stage = getattr(params, "stage", "Unknown")

    # Build all delayed plot tasks
    all_tasks = []
    task_count = 0
    for frame_idx, powder_data_frame in enumerate(powder_data_list):
        if frame_idx < len(sample_frames):
            frame_number = sample_frames[frame_idx].frame_index
        else:
            frame_number = frame_idx

        for az_data in powder_data_frame:
            # Extract data from dict before passing to delayed function
            two_theta = az_data["two_theta"]
            intensity = az_data["intensity"]
            azimuth = az_data["azimuth"]

            # Wrap function call with delayed() to create Dask task
            task = delayed(_create_single_plot)(
                two_theta,
                intensity,
                frame_number,
                azimuth,
                sample,
                setting,
                str(stage),
                output_dir,
                global_min_2theta,
                global_max_2theta,
                global_min_intensity,
                global_max_intensity,
            )
            all_tasks.append(task)
            task_count += 1

    logger.info(f"Created {task_count} delayed tasks")

    # Execute all tasks in parallel using THREADED scheduler
    logger.info(f"Generating {len(all_tasks)} intensity plots in parallel (threaded scheduler)...")
    start_time = time.time()

    # Use threaded scheduler with optimal number of workers
    num_workers = min(os.cpu_count() or 4, 8)  # Cap at 8 for I/O-bound tasks
    logger.info(f"Using {num_workers} worker threads...")

    compute(*all_tasks, scheduler="threads", num_workers=num_workers)

    elapsed_time = time.time() - start_time
    plots_per_second = len(all_tasks) / elapsed_time if elapsed_time > 0 else 0

    logger.info("=" * 70)
    logger.info("INTENSITY PLOT EXPORT COMPLETE")
    logger.info("=" * 70)
    logger.info(f"Total plots created: {len(all_tasks)}")
    logger.info(f"Processing time: {elapsed_time:.1f} seconds ({elapsed_time/60:.1f} minutes)")
    logger.info(f"Performance: {plots_per_second:.1f} plots/second")
    logger.info(f"Output directory: {output_dir}")
    logger.info("=" * 70)

    return output_dir


# =============================================================================
# HEATMAP VISUALIZATION FUNCTIONS
# =============================================================================
# These functions are called by data_visualization.py.
# Currently stubbed - full implementation pending.


def prepare_heatmap_data(dataset, peak_index: int, measurement: str, in_situ: bool, values: dict):
    """
    Prepare data for heatmap visualization.

    Args:
        dataset: XRDDataset object
        peak_index: Index of the peak to visualize
        measurement: Measurement type (e.g., 'strain', 'd-spacing')
        in_situ: Whether this is in-situ data
        values: User settings dictionary

    Returns:
        pandas DataFrame with heatmap data
    """
    import pandas as pd

    try:
        # Get measurement data for the specified peak
        if hasattr(dataset, "get_measurement"):
            data = dataset.get_measurement(measurement)
            if hasattr(data, "compute"):
                data = data.compute()

            # Create DataFrame with azimuth columns and frame rows
            if data.ndim >= 3:
                peak_data = data[peak_index]
                # Assume shape is (n_frames, n_azimuths)
                if hasattr(dataset, "azimuth_angles"):
                    azimuths = dataset.azimuth_angles[peak_index].flatten()
                    if hasattr(azimuths, "compute"):
                        azimuths = azimuths.compute()
                else:
                    azimuths = np.arange(peak_data.shape[1])

                df = pd.DataFrame(peak_data, columns=azimuths)
                return df
            else:
                return pd.DataFrame()
        else:
            return pd.DataFrame()
    except Exception as e:
        logger.warning(f"Error preparing heatmap data: {e}")
        return pd.DataFrame()


def draw_heatmap(heatmap_data, graph_params, values: dict):
    """
    Draw heatmap visualization.

    Args:
        heatmap_data: DataFrame with heatmap data
        graph_params: GraphParams object with visualization settings
        values: User settings dictionary
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    if heatmap_data.empty:
        logger.warning("Cannot draw heatmap: empty data")
        return

    try:
        fig, ax = plt.subplots(figsize=(12, 8))

        # Create heatmap using seaborn
        color_map = values.get("Color", "icefire")
        sns.heatmap(heatmap_data, ax=ax, cmap=color_map)

        ax.set_xlabel("Azimuth (degrees)")
        ax.set_ylabel("Frame")
        ax.set_title(
            f"{graph_params.sample} - Peak {graph_params.peak_miller} - {graph_params.label}"
        )

        # Save if output folder specified
        save_folder = values.get("save_plot_folder", "")
        if save_folder and os.path.isdir(save_folder):
            filename = f"{graph_params.sample}_{graph_params.stage.name}_{graph_params.peak_miller}_{graph_params.label}.png"
            filepath = os.path.join(save_folder, filename)
            fig.savefig(filepath, dpi=150, bbox_inches="tight")
            logger.info(f"Saved heatmap: {filepath}")

        plt.close(fig)

    except Exception as e:
        logger.error(f"Error drawing heatmap: {e}")


def create_heatmap_plot(data, **kwargs):
    """
    Create a heatmap plot (legacy interface).

    Args:
        data: 2D array or DataFrame for heatmap
        **kwargs: Additional plotting parameters
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(data, ax=ax, **kwargs)
    return fig, ax


def configure_plot_appearance(ax, **kwargs):
    """
    Configure plot appearance settings.

    Args:
        ax: Matplotlib axes object
        **kwargs: Appearance settings (labels, titles, etc.)
    """
    if "xlabel" in kwargs:
        ax.set_xlabel(kwargs["xlabel"])
    if "ylabel" in kwargs:
        ax.set_ylabel(kwargs["ylabel"])
    if "title" in kwargs:
        ax.set_title(kwargs["title"])


def load_cof_data(cof_file_path: str):
    """
    Load COF (coefficient of friction) data from file.

    Args:
        cof_file_path: Path to COF data file (Excel format)

    Returns:
        DataFrame with COF data or None if loading fails
    """
    import pandas as pd

    if not cof_file_path or not os.path.exists(cof_file_path):
        return None

    try:
        if cof_file_path.endswith((".xlsx", ".xls")):
            return pd.read_excel(cof_file_path)
        elif cof_file_path.endswith(".csv"):
            return pd.read_csv(cof_file_path)
        else:
            logger.warning(f"Unknown COF file format: {cof_file_path}")
            return None
    except Exception as e:
        logger.error(f"Error loading COF data: {e}")
        return None


def save_figure(fig, filepath: str, **kwargs):
    """
    Save figure to file.

    Args:
        fig: Matplotlib figure object
        filepath: Output file path
        **kwargs: Additional savefig arguments
    """
    defaults = {"dpi": 150, "bbox_inches": "tight", "facecolor": "white"}
    defaults.update(kwargs)

    try:
        fig.savefig(filepath, **defaults)
        logger.info(f"Figure saved: {filepath}")
    except Exception as e:
        logger.error(f"Error saving figure: {e}")
