# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
PRISMA Constants and Configuration Values
==========================================

Centralized constants for physics calculations, algorithm parameters,
system configuration, and default values. All magic numbers should be
defined here with documentation explaining their origin and purpose.

Usage:
    from XRD.core.constants import (
        DEFAULT_WAVELENGTH,
        MEMORY_TARGET_FRACTION,
        ProcessingDefaults,
    )

Organization:
    - Physics Constants: Values from physical laws/measurements
    - Processing Parameters: Algorithm tuning values
    - HPC Configuration: Cluster and memory settings
    - Signal Processing: Filter parameters
    - GUI Constants: Interface defaults
    - File Formats: Supported extensions and patterns

Author: William Gonzalez
Date: January 2026
Version: 1.2.0
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Final

# =============================================================================
# Physics Constants
# =============================================================================

# X-ray wavelength in Angstroms
# Common synchrotron wavelengths:
#   - APS: 0.115079 Å (10.78 keV)
#   - NSLS-II: varies by beamline
DEFAULT_WAVELENGTH: Final[float] = 0.115079  # Angstroms (Å)

# Planck's constant times speed of light (for energy-wavelength conversion)
# hc = 12398.419 eV·Å
HC_EV_ANGSTROM: Final[float] = 12398.419

# Conversion factor: degrees to radians
DEG_TO_RAD: Final[float] = 0.017453292519943295  # π/180

# Conversion factor: radians to degrees
RAD_TO_DEG: Final[float] = 57.29577951308232  # 180/π


# =============================================================================
# Detector Configuration
# =============================================================================


@dataclass(frozen=True)
class DetectorPreset:
    """Immutable detector configuration preset."""

    name: str
    pixel_size: tuple[float, float]  # (x, y) in μm
    detector_size: tuple[int, int]  # (width, height) in pixels


# Common detector configurations
DETECTOR_PRESETS: Final[dict[str, DetectorPreset]] = {
    "pilatus_2m": DetectorPreset(
        name="Pilatus 2M",
        pixel_size=(172.0, 172.0),
        detector_size=(1475, 1679),
    ),
    "pilatus_6m": DetectorPreset(
        name="Pilatus 6M",
        pixel_size=(172.0, 172.0),
        detector_size=(2463, 2527),
    ),
    "perkin_elmer": DetectorPreset(
        name="Perkin Elmer (GE)",
        pixel_size=(200.0, 200.0),
        detector_size=(2048, 2048),
    ),
    "mar345": DetectorPreset(
        name="MAR345",
        pixel_size=(100.0, 100.0),
        detector_size=(3450, 3450),
    ),
}


# =============================================================================
# Processing Parameters
# =============================================================================


@dataclass(frozen=True)
class ProcessingDefaults:
    """Default values for data processing operations."""

    # Azimuthal integration defaults
    azimuth_start: float = -90.0  # degrees
    azimuth_end: float = 90.0  # degrees
    azimuth_spacing: float = 5.0  # degrees between bins

    # Frame processing defaults
    frame_start: int = 0
    frame_end: int = 100
    frame_step: int = 1

    # Peak fitting defaults
    peak_fit_tolerance: float = 1e-6
    peak_fit_max_iterations: int = 100

    # D-spacing calculation precision
    d_spacing_decimals: int = 6

    # Strain calculation precision
    strain_decimals: int = 8


# Measurement column names in XRDDataset
MEASUREMENT_COLUMNS: Final[list[str]] = [
    "pos",  # Peak position in 2-theta (degrees)
    "area",  # Integrated intensity (counts)
    "sigma",  # Peak width (FWHM related)
    "gamma",  # Peak asymmetry parameter
    "d",  # D-spacing (Angstroms)
    "intensity",  # Raw observed intensity at peak position (Yobs)
    "strain",  # Calculated strain (dimensionless)
]

# Index mapping for measurement columns
MEASUREMENT_INDEX: Final[dict[str, int]] = {col: idx for idx, col in enumerate(MEASUREMENT_COLUMNS)}


# =============================================================================
# HPC and Memory Configuration
# =============================================================================

# CPU utilization
CORE_UTILIZATION_FACTOR: Final[float] = 0.75  # Use 75% of available cores

# Chunk sizes for different memory configurations (MB)
# Larger chunks = fewer tasks but more memory per task
DEFAULT_CHUNK_SIZE_MB: Final[int] = 100

# Worker configuration
DEFAULT_THREADS_PER_WORKER: Final[int] = 1  # Avoid oversubscription

# Timeout settings (seconds)
WORKER_STARTUP_TIMEOUT: Final[int] = 300  # 5 minutes
WORKER_HEARTBEAT_INTERVAL: Final[int] = 30  # 30 seconds
SCHEDULER_WORKER_TIMEOUT: Final[int] = 120  # 2 minutes
CONNECTION_TIMEOUT: Final[int] = 300  # 5 minutes
SHUTDOWN_TIMEOUT: Final[int] = 120  # 2 minutes

# MPI-specific settings
MPI_WAIT_FOR_WORKERS_TIMEOUT: Final[int] = 600  # 10 minutes


# =============================================================================
# Signal Processing Constants
# =============================================================================


@dataclass(frozen=True)
class FilterDefaults:
    """Default parameters for signal processing filters."""

    # Sampling rate for time-series data
    sample_rate: float = 50.0  # Hz (frames per second equivalent)

    # Butterworth bandstop filter defaults
    # Used to remove periodic noise from strain measurements
    bandstop_low: float = 6.0  # Hz - lower cutoff
    bandstop_high: float = 12.0  # Hz - upper cutoff
    bandstop_order: int = 4

    # Notch filter defaults
    # Used to remove specific frequency interference
    notch_frequency: float = 5.5  # Hz
    notch_quality: float = 50.0  # Q factor (higher = narrower notch)

    # Moving median filter defaults
    # Used for smoothing without edge distortion
    median_window_size: int = 11  # frames (odd number recommended)


# =============================================================================
# Zarr Storage Configuration
# =============================================================================

# Zarr compression settings
# Using Blosc for fast compression/decompression
ZARR_COMPRESSOR: Final[str] = "blosc"
ZARR_COMPRESSION_LEVEL: Final[int] = 5  # 0-9, higher = more compression
ZARR_SHUFFLE: Final[int] = 1  # Byte shuffle for better compression

# Zarr chunk sizes (tuned for typical dataset access patterns)
# Optimized for reading full frames or full azimuthal slices
DEFAULT_ZARR_CHUNKS: Final[tuple[int, int, int, int]] = (
    1,  # peaks: read one peak at a time
    100,  # frames: read 100 frames at a time
    72,  # azimuths: read all azimuths (typical: 72 bins = 5° spacing)
    6,  # measurements: read all measurements
)


# =============================================================================
# File Format Constants
# =============================================================================

# Supported single-frame image formats
SUPPORTED_SINGLE_FRAME: Final[frozenset[str]] = frozenset(
    {
        ".tif",
        ".tiff",
        ".edf",
        ".cbf",
        ".img",
    }
)

# Supported multi-frame image formats (GE detector format)
SUPPORTED_MULTI_FRAME: Final[frozenset[str]] = frozenset(
    {
        ".edf.ge1",
        ".edf.ge2",
        ".edf.ge3",
        ".edf.ge4",
        ".edf.ge5",
    }
)

# All supported image formats
SUPPORTED_IMAGE_FORMATS: Final[frozenset[str]] = SUPPORTED_SINGLE_FRAME | SUPPORTED_MULTI_FRAME

# Recipe file extension
RECIPE_EXTENSION: Final[str] = ".json"

# Dataset directory name
ZARR_DIRECTORY_NAME: Final[str] = "Zarr"

# Metadata filename
METADATA_FILENAME: Final[str] = "metadata.json"


# =============================================================================
# GUI Constants
# =============================================================================


@dataclass(frozen=True)
class GUIDefaults:
    """Default values for GUI elements."""

    # Window dimensions
    main_window_width: int = 1400
    main_window_height: int = 900

    # Plot dimensions
    plot_dpi: int = 100
    heatmap_figsize: tuple[float, float] = (10.0, 8.0)

    # Update intervals (milliseconds)
    progress_update_interval: int = 100
    preview_debounce_delay: int = 300

    # Recent files list
    max_recent_files: int = 10

    # Color schemes
    heatmap_cmap: str = "RdBu_r"  # Red-Blue diverging (strain)
    intensity_cmap: str = "viridis"  # For intensity data


# =============================================================================
# Visualization Constants
# =============================================================================


class GraphSetting(Enum):
    """Heatmap color scale settings."""

    STANDARD = 0  # Standard percentile-based scaling
    OLD_STANDARD = 1  # Legacy scaling method
    ROBUST = 2  # Robust scaling (IQR-based)
    ROBUST_LL = 3  # Robust with locked limits
    STANDARD_LL = 4  # Standard with locked limits


class Location(Enum):
    """Azimuthal location selection for visualization."""

    DIRECT = 0  # Only loading direction (0°)
    SURROUNDING = 1  # Loading direction ± neighbors
    FULL = 2  # Full azimuthal range


# Percentile bounds for standard scaling
PERCENTILE_LOW: Final[float] = 2.0  # 2nd percentile
PERCENTILE_HIGH: Final[float] = 98.0  # 98th percentile


# =============================================================================
# Version and Metadata
# =============================================================================

# Application name
APP_NAME: Final[str] = "PRISMA"
APP_FULL_NAME: Final[
    str
] = "Parallel Refinement and Integration System for Multi-Azimuthal Analysis"

# Configuration paths (relative to user home)
CONFIG_DIR_NAME: Final[str] = ".prisma"
CONFIG_FILENAME: Final[str] = "config.json"
LOG_DIR_NAME: Final[str] = "logs"

# GitLab repository URL (Argonne APS GitLab)
GITLAB_URL: Final[str] = "https://git.aps.anl.gov/parkjs/PRISMA"
ISSUES_URL: Final[str] = f"{GITLAB_URL}/-/issues"
RELEASES_URL: Final[str] = f"{GITLAB_URL}/-/releases"
