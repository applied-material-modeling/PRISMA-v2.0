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
PRISMA Zarr Dataset Extractor
==============================
Standalone utility to extract and inspect PRISMA XRD datasets stored in Zarr format.

This script has NO dependencies on the XRD package - it works directly with the
Zarr files and metadata.json, making it useful for external analysis tools.

Usage:
    python zarr_extractor.py <zarr_dataset_path>

    # Or import as module:
    from zarr_extractor import extract_zarr, print_metadata
    data = extract_zarr("path/to/dataset")

Requirements:
    pip install zarr numpy

================================================================================
PRISMA ZARR DATA STRUCTURE
================================================================================

Directory Layout:
    {dataset_path}/
    ├── data.zarr/              # Main 4D measurement array
    ├── frame_numbers.zarr/     # Frame identifiers
    ├── azimuth_angles.zarr/    # Azimuthal angle values
    └── metadata.json           # Dimensions, column names, experiment params

Array Shapes:
    data:           (n_peaks, n_frames, n_azimuths, n_measurements)
    frame_numbers:  (n_peaks, n_frames)
    azimuth_angles: (n_peaks, n_azimuths)

Dimensions:
    n_peaks       - Number of diffraction peaks tracked (typically 2-5)
    n_frames      - Number of time/load steps in experiment (50-500+)
    n_azimuths    - Number of azimuthal angle bins (e.g., 36 for 5° spacing)
    n_measurements- Number of measured/calculated values per data point

Default Measurement Columns:
    Index | Name   | Description
    ------|--------|--------------------------------------------------
    0     | pos    | Peak position (2θ angle in degrees)
    1     | area   | Integrated peak intensity (arbitrary units)
    2     | sigma  | Gaussian width parameter (peak shape)
    3     | gamma  | Lorentzian width parameter (peak shape)
    4     | d      | d-spacing calculated from position (Ångströms)
    5     | strain | Lattice strain: (d - d_ref) / d_ref (dimensionless)
    6+    | delta_*| Frame-to-frame changes in measurements

Metadata JSON Fields:
    n_peaks, n_frames, n_azimuths  - Array dimensions
    measurement_cols               - List of column names in order
    col_idx                        - Dict mapping column name → index
    peak_miller_indices            - Miller indices for each peak [211, 200, ...]
    reference_d                    - Reference d-spacing array (n_peaks, n_azimuths)
    reference_values               - Dict of all reference measurements
    params                         - Experiment parameters (sample, stage, etc.)
    created                        - ISO timestamp of dataset creation

================================================================================

Author: William Gonzalez
Date: February 2026
"""

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Try to import zarr - provide helpful message if missing
try:
    import zarr
except ImportError:
    print("ERROR: zarr package not installed")
    print("Install with: pip install zarr")
    sys.exit(1)


def extract_zarr(path: str) -> dict[str, Any]:
    """
    Extract a PRISMA Zarr dataset and return as numpy arrays.

    Args:
        path: Path to the Zarr dataset directory (containing data.zarr, metadata.json, etc.)

    Returns:
        Dictionary containing:
            'data': np.ndarray           - Main 4D array (peaks, frames, azimuths, measurements)
            'frame_numbers': np.ndarray  - Frame identifiers (peaks, frames)
            'azimuth_angles': np.ndarray - Azimuth values in degrees (peaks, azimuths)
            'metadata': dict             - Full metadata from metadata.json
            'col_idx': dict              - Column name → index mapping
            'measurement_cols': list     - Ordered list of measurement column names
            'n_peaks': int
            'n_frames': int
            'n_azimuths': int
            'n_measurements': int
            'reference_data': np.ndarray | None  - Aggregated reference (peaks, azimuths, ref_cols)
            'reference_cols': list               - Column names for reference_data (may be empty)
            'reference_raw': np.ndarray | None   - Per-frame reference (peaks, ref_frames, azimuths, meas)
            'reference_raw_cols': list           - Column names for reference_raw (may be empty)

    Raises:
        FileNotFoundError: If path doesn't exist or is missing required files
        ValueError: If metadata is malformed

    Example:
        >>> data = extract_zarr("Processed/Sample_BEF/")
        >>> strain = data['data'][:, :, :, data['col_idx']['strain']]
        >>> print(f"Strain shape: {strain.shape}")
    """
    path = Path(path)

    # Validate path exists
    if not path.exists():
        raise FileNotFoundError(f"Dataset path not found: {path}")

    # Load metadata
    metadata_path = path / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.json not found in {path}")

    with open(metadata_path) as f:
        metadata = json.load(f)

    # Extract key dimensions
    n_peaks = metadata.get("n_peaks")
    n_frames = metadata.get("n_frames")
    n_azimuths = metadata.get("n_azimuths")
    measurement_cols = metadata.get("measurement_cols", [])
    col_idx = metadata.get("col_idx", {})
    n_measurements = len(measurement_cols)

    if None in (n_peaks, n_frames, n_azimuths):
        raise ValueError(
            "metadata.json missing required dimensions (n_peaks, n_frames, n_azimuths)"
        )

    # Load main data array
    data_path = path / "data.zarr"
    if not data_path.exists():
        raise FileNotFoundError(f"data.zarr not found in {path}")

    data_zarr = zarr.open(str(data_path), mode="r")
    data = np.array(data_zarr)

    # Load frame numbers (optional - some old datasets may not have this)
    frame_numbers = None
    frame_numbers_path = path / "frame_numbers.zarr"
    if frame_numbers_path.exists():
        frame_numbers_zarr = zarr.open(str(frame_numbers_path), mode="r")
        frame_numbers = np.array(frame_numbers_zarr)

    # Load azimuth angles (optional - some old datasets may not have this)
    azimuth_angles = None
    azimuth_angles_path = path / "azimuth_angles.zarr"
    if azimuth_angles_path.exists():
        azimuth_angles_zarr = zarr.open(str(azimuth_angles_path), mode="r")
        azimuth_angles = np.array(azimuth_angles_zarr)

    # Load reference arrays (optional - only present when the recipe defined a
    # reference). Aggregated reference: (n_peaks, n_azimuths, n_reference_cols);
    # per-frame raw reference: (n_peaks, n_ref_frames, n_azimuths, n_measurements).
    # Purely additive — datasets without a reference return None/[].
    reference_data = None
    reference_cols = metadata.get("reference_cols", [])
    reference_data_path = path / "reference_data.zarr"
    if reference_data_path.exists():
        reference_data = np.array(zarr.open(str(reference_data_path), mode="r"))

    reference_raw = None
    reference_raw_cols = metadata.get("reference_raw_cols", [])
    reference_raw_path = path / "reference_raw.zarr"
    if reference_raw_path.exists():
        reference_raw = np.array(zarr.open(str(reference_raw_path), mode="r"))

    return {
        "data": data,
        "frame_numbers": frame_numbers,
        "azimuth_angles": azimuth_angles,
        "metadata": metadata,
        "col_idx": col_idx,
        "measurement_cols": measurement_cols,
        "n_peaks": n_peaks,
        "n_frames": n_frames,
        "n_azimuths": n_azimuths,
        "n_measurements": n_measurements,
        "reference_data": reference_data,
        "reference_cols": reference_cols,
        "reference_raw": reference_raw,
        "reference_raw_cols": reference_raw_cols,
    }


def print_metadata(path: str, verbose: bool = True) -> dict[str, Any]:
    """
    Print a human-readable summary of the Zarr dataset metadata.

    Args:
        path: Path to the Zarr dataset directory
        verbose: If True, print detailed information; if False, minimal summary

    Returns:
        The metadata dictionary (same as in extract_zarr)

    Example:
        >>> print_metadata("Processed/Sample_BEF/")

        ================================================================================
        PRISMA ZARR DATASET: Processed/Sample_BEF/
        ================================================================================
        ...
    """
    path = Path(path)

    # Load metadata only (don't load full arrays for just printing)
    metadata_path = path / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.json not found in {path}")

    with open(metadata_path) as f:
        metadata = json.load(f)

    # Print header
    print()
    print("=" * 80)
    print(f"PRISMA ZARR DATASET: {path}")
    print("=" * 80)

    # Dimensions
    n_peaks = metadata.get("n_peaks", "unknown")
    n_frames = metadata.get("n_frames", "unknown")
    n_azimuths = metadata.get("n_azimuths", "unknown")
    measurement_cols = metadata.get("measurement_cols", [])
    n_measurements = len(measurement_cols)

    print()
    print("DIMENSIONS")
    print("-" * 40)
    print(f"  Peaks:        {n_peaks}")
    print(f"  Frames:       {n_frames}")
    print(f"  Azimuths:     {n_azimuths}")
    print(f"  Measurements: {n_measurements}")

    if isinstance(n_peaks, int) and isinstance(n_frames, int) and isinstance(n_azimuths, int):
        total_points = n_peaks * n_frames * n_azimuths * n_measurements
        print(
            f"  Total points: {total_points:,} ({total_points * 4 / 1024 / 1024:.2f} MB uncompressed)"
        )

    # Measurement columns
    print()
    print("MEASUREMENT COLUMNS")
    print("-" * 40)
    col_idx = metadata.get("col_idx", {})
    for i, col in enumerate(measurement_cols):
        idx = col_idx.get(col, i)
        print(f"  [{idx:2d}] {col}")

    # Experiment parameters
    params = metadata.get("params", {})
    if params:
        print()
        print("EXPERIMENT PARAMETERS")
        print("-" * 40)
        if "sample" in params:
            print(f"  Sample:    {params['sample']}")
        if "setting" in params:
            print(f"  Setting:   {params['setting']}")
        if "stage" in params:
            print(f"  Stage:     {params['stage']}")
        if "spacing" in params:
            print(f"  Spacing:   {params['spacing']}°")
        if "azimuths" in params:
            az = params["azimuths"]
            print(f"  Azimuths:  {az[0]}° to {az[1]}°")
        if "frames" in params:
            fr = params["frames"]
            print(f"  Frames:    {fr[0]} to {fr[1]}")
        if "exposure" in params:
            print(f"  Exposure:  {params['exposure']}")

    # Peak information
    miller = metadata.get("peak_miller_indices", [])
    active_peaks = params.get("active_peaks", [])
    if miller or active_peaks:
        print()
        print("PEAKS")
        print("-" * 40)
        for i, peak in enumerate(active_peaks):
            name = peak.get("name", f"Peak {i}")
            mi = peak.get("miller_index", miller[i] if i < len(miller) else "?")
            pos = peak.get("position", "?")
            limits = peak.get("limits", ["?", "?"])
            print(f"  [{i}] {name} ({mi}): {pos}° [{limits[0]}-{limits[1]}°]")

    # Reference values (new format: zarr array, old format: JSON in metadata)
    ref_zarr_path = os.path.join(path, "reference_data.zarr")
    has_ref_zarr = os.path.exists(ref_zarr_path)
    ref_cols = metadata.get("reference_cols", [])
    ref_d = metadata.get("reference_d")
    ref_values = metadata.get("reference_values")
    # Intensity-dataset reference (integrated reference powder patterns)
    ref_int_path = os.path.join(path, "reference_intensity.zarr")
    ref_int_raw_path = os.path.join(path, "reference_intensity_raw.zarr")
    has_ref_int = os.path.exists(ref_int_path) or os.path.exists(ref_int_raw_path)

    if has_ref_zarr or ref_d is not None or ref_values is not None or has_ref_int:
        print()
        print("REFERENCE VALUES")
        print("-" * 40)
        if has_ref_zarr:
            ref_data = zarr.open(ref_zarr_path, mode="r")
            print(f"  reference_data.zarr: shape={ref_data.shape}")
            print(f"  reference_cols: {ref_cols}")
        elif ref_d is not None:
            ref_d_arr = np.array(ref_d)
            print(f"  reference_d shape: {ref_d_arr.shape} (legacy JSON format)")
            print(f"  reference_d range: [{ref_d_arr.min():.4f}, {ref_d_arr.max():.4f}]")
        if ref_values is not None:
            print(f"  reference_values keys: {list(ref_values.keys())} (legacy JSON format)")
        if has_ref_int:
            n_ref_frames = metadata.get("n_ref_frames", "?")
            aggregation = metadata.get("reference_aggregation", "?")
            if os.path.exists(ref_int_path):
                ri = zarr.open(ref_int_path, mode="r")
                print(f"  reference_intensity.zarr: shape={ri.shape} (aggregation={aggregation})")
            if os.path.exists(ref_int_raw_path):
                rir = zarr.open(ref_int_raw_path, mode="r")
                print(
                    f"  reference_intensity_raw.zarr: shape={rir.shape} ({n_ref_frames} ref frames)"
                )

    # Powder pattern data
    two_theta_path = os.path.join(path, "two_theta.zarr")
    avg_path = os.path.join(path, "intensity_avg.zarr")
    full_path = os.path.join(path, "intensity_full.zarr")

    if os.path.exists(two_theta_path) or os.path.exists(avg_path) or os.path.exists(full_path):
        print()
        print("POWDER PATTERN DATA")
        print("-" * 40)
        if os.path.exists(two_theta_path):
            tt = zarr.open(two_theta_path, mode="r")
            print(f"  two_theta.zarr: shape={tt.shape}, range=[{tt[0]:.2f}, {tt[-1]:.2f}]°")
        if os.path.exists(avg_path):
            avg = zarr.open(avg_path, mode="r")
            print(f"  intensity_avg.zarr: shape={avg.shape}")
        if os.path.exists(full_path):
            full = zarr.open(full_path, mode="r")
            print(f"  intensity_full.zarr: shape={full.shape}")

    # Timestamps
    created = metadata.get("created")
    if created:
        print()
        print("TIMESTAMPS")
        print("-" * 40)
        print(f"  Created: {created}")

    print()
    print("=" * 80)
    print()

    return metadata


def get_measurement(data_dict: dict[str, Any], measurement: str) -> np.ndarray:
    """
    Extract a specific measurement from the dataset as a 3D array.

    Args:
        data_dict: Dictionary returned by extract_zarr()
        measurement: Name of measurement column (e.g., 'strain', 'd', 'area')

    Returns:
        3D numpy array of shape (n_peaks, n_frames, n_azimuths)

    Raises:
        KeyError: If measurement name not found in dataset

    Example:
        >>> data = extract_zarr("path/to/dataset")
        >>> strain = get_measurement(data, 'strain')
        >>> print(f"Mean strain: {strain.mean():.6f}")
    """
    col_idx = data_dict["col_idx"]
    if measurement not in col_idx:
        available = list(col_idx.keys())
        raise KeyError(f"Measurement '{measurement}' not found. Available: {available}")

    idx = col_idx[measurement]
    return data_dict["data"][:, :, :, idx]


def main():
    """CLI entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        print("\nUsage: python zarr_extractor.py <zarr_dataset_path>")
        print("\nExample:")
        print("  python zarr_extractor.py Processed/Sample1_BEF_Setting1/")
        sys.exit(1)

    dataset_path = sys.argv[1]

    try:
        # Print metadata summary
        print_metadata(dataset_path)

        # Extract full data
        print("Loading data arrays...")
        data = extract_zarr(dataset_path)

        print(f"Data array shape: {data['data'].shape}")
        print(f"Data dtype: {data['data'].dtype}")

        # Show sample statistics for each measurement
        print()
        print("MEASUREMENT STATISTICS (mean ± std)")
        print("-" * 40)
        for col in data["measurement_cols"]:
            vals = get_measurement(data, col)
            finite_vals = vals[np.isfinite(vals)]
            if len(finite_vals) > 0:
                print(f"  {col:12s}: {finite_vals.mean():12.6f} ± {finite_vals.std():.6f}")
            else:
                print(f"  {col:12s}: (no finite values)")

        print()
        print("Data extraction complete. Arrays available for programmatic use.")

    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
