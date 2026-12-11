# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Core Data Structures for PRISMA
===============================
Defines the fundamental data structures used throughout the PRISMA pipeline:
- Stages: Enum for experimental stages
- PeakParams: Configuration for a single peak
- GSASParams: Comprehensive configuration for processing
- XRDDataset: Unified 4D dataset container

Moved from gsas_processing.py to reduce coupling.
"""

import logging
import os
from dataclasses import dataclass
from enum import Enum
from typing import cast

import dask.array as da
import numpy as np
import pandas as pd
import zarr

# Zarr v3 codec import (v2 uses numcodecs instead)
_ZARR_V3 = zarr.__version__.startswith("3")
if _ZARR_V3:
    try:
        from zarr.codecs import (  # noqa: F401  (probes zarr-3 codec availability for _ZARR_V3; names no longer used)
            BloscCname,
            BloscCodec,
            BloscShuffle,
        )
    except ImportError:
        _ZARR_V3 = False

# Import exceptions
from XRD.core import exceptions
from XRD.core.logging_config import get_logger

logger = get_logger(__name__)


class Stages(Enum):
    """Acquisition mode for an XRD dataset.

    IN  = in-situ (continuous acquisition during a process; depth/frame axis = time)
    EX  = ex-situ (snapshot scan(s); depth/frame axis = position/depth)
    """

    IN = 0
    EX = 1


# Legacy stage names used in recipes/Zarr metadata from <=1.1.0.
_LEGACY_STAGE_ALIASES = {
    "CONT": Stages.IN,
    "BEF": Stages.EX,
    "AFT": Stages.EX,
    "DELT": Stages.EX,
}


def stage_from_string(name: str, default: Stages = Stages.IN) -> Stages:
    """Resolve a stage name to a Stages enum, accepting current and legacy names.

    Used by both the recipe parser and the Zarr metadata loader so existing
    user data continues to deserialize after the BEF/AFT/CONT/DELT collapse.
    """
    if not name:
        return default
    upper = name.upper()
    try:
        return Stages[upper]
    except KeyError:
        return _LEGACY_STAGE_ALIASES.get(upper, default)


def is_time_based(params: "GSASParams") -> bool:
    """Check if dataset uses time-based Y-axis (vs depth). Checks y_axis_label first, then stage."""
    label = getattr(params, "y_axis_label", None)
    if label:
        return "time" in label.lower()
    return params.stage == Stages.IN


@dataclass
class PeakParams:
    """Configuration for a single peak."""

    name: str
    miller_index: str
    position: float
    limits: tuple[float, float]

    @classmethod
    def from_dict(cls, data: dict) -> "PeakParams":
        """Create PeakParams from dictionary."""
        return cls(
            name=data["name"],
            miller_index=data["miller_index"],
            position=data["position"],
            limits=tuple(data["limits"]),
        )


def estimate_peak_fwhm(sigma: float, gamma: float) -> float:
    """Estimate pseudo-Voigt FWHM in degrees 2θ from GSAS-II peak parameters.

    Uses the Thompson, Cox & Hastings (1987) approximation for the Voigt FWHM
    from its Gaussian and Lorentzian components. GSAS-II stores sigma as
    Gaussian variance in centideg² and gamma as Lorentzian FWHM in centidegrees.

    Args:
        sigma: Gaussian variance in centideg² (as stored in PeakList/reference_peaks).
        gamma: Lorentzian FWHM in centidegrees.

    Returns:
        Estimated FWHM in degrees 2θ.
    """
    fwhm_g = 2.355 * np.sqrt(max(sigma, 0.0)) / 100.0  # Gaussian FWHM (deg)
    fwhm_l = max(gamma, 0.0) / 100.0  # Lorentzian FWHM (deg)
    fwhm = (
        fwhm_g**5
        + 2.69269 * fwhm_g**4 * fwhm_l
        + 2.42843 * fwhm_g**3 * fwhm_l**2
        + 4.47163 * fwhm_g**2 * fwhm_l**3
        + 0.07842 * fwhm_g * fwhm_l**4
        + fwhm_l**5
    ) ** 0.2
    return float(max(fwhm, 0.0001))


def compute_fit_ok(
    pos: float,
    area: float,
    sigma: float,
    gamma: float,
    limits: tuple[float, float],
    pos_tol: float = 0.005,
    fwhm_min: float = 0.005,
    fwhm_max: float = 1.0,
    area_min: float = 0.5,
    area_esd: float = float("nan"),
    snr_threshold: float = 3.0,
    raw_snr: float = float("nan"),
    local_rwp: float = float("nan"),
    local_rwp_max: float | None = None,
) -> float:
    """Per-peak quality / presence flag from converged fit values.

    Returns 1.0 if every check passes (fit looks physically reasonable),
    0.0 if any fails (fit collapsed to a pathological local minimum), or
    NaN if any input is non-finite (couldn't decide).

    Thresholds are physical sanity floors/ceilings — not arbitrary clamps:
      - pos_tol (5 mdeg): position is "pinned" if it lands within this of
        either recipe limit. The optimizer drove past the boundary and got
        clamped by _validate_and_correct.
      - fwhm_min (5 mdeg): finer than any reasonable instrumental resolution.
      - fwhm_max (1°): wider than any peak in the typical integration window.
      - area_min (0.5): just above the existing area-clamp floor (0.1) at
        the reference aggregation step; an area near 0.1 means it was clamped.

    Detection-significance check (catches "soft inflation" where the optimizer
    absorbs noise into a fake wide peak, and catches genuinely absent peaks):
      - area_esd: per-peak area uncertainty from GSAS-II's sigDict
        (refine_peaks() result[0]). When finite and > 0, the peak must satisfy
        area / area_esd >= snr_threshold to count as a real detection.
      - raw_snr: model-free peak-height SNR from processing_utils.estimate_raw_snr,
        used as a FALLBACK only when area_esd is unavailable (NaN — parameter not
        varied / degenerate refinement / old data). An absent peak has raw_snr
        below snr_threshold. When both area_esd and raw_snr are NaN the check is
        skipped and only the physical-sanity criteria above apply.
      - snr_threshold: minimum ratio for a real detection. Default 3.0 ≈
        "3-sigma above zero," the crystallographic detection convention.
        Configurable per recipe via GSASParams.snr_threshold (raise to 5+ for
        rolled datasets where ESDs are optimistically small — see
        XRD/processing/rolling.py docstring). Shared by the ESD and raw-SNR checks.

    Per-peak local goodness-of-fit gate (opt-in):
      - local_rwp: weighted R-factor over just this peak's window
        (sqrt(Σ w·(Yobs-Ycalc)² / Σ w·Yobs²)); flags a model that misfits the
        data locally even when amplitude looks plausible.
      - local_rwp_max: only gates when set (not None); rejects local_rwp above it.
        Off by default because the Rwp scale is data-dependent and needs
        calibration; local_rwp is still stored as a diagnostic regardless.

    Used by _fit_single_histogram to populate the 'fit_ok' column in the per-peak
    DataFrame; downstream, processing_utils.null_rejected_rows suppresses rejected
    peaks and reference aggregation filters on this.
    """
    if not all(np.isfinite([pos, area, sigma, gamma])):
        return float("nan")
    fwhm = estimate_peak_fwhm(sigma, gamma)
    lo, hi = limits
    if abs(pos - lo) < pos_tol or abs(pos - hi) < pos_tol:
        return 0.0
    if not (fwhm_min < fwhm < fwhm_max):
        return 0.0
    if area <= area_min:
        return 0.0
    # Detection significance: area must be statistically distinguishable from
    # zero. Prefer GSAS-II's area ESD; fall back to the model-free raw
    # peak-height SNR when no ESD is available (degenerate refinement / old
    # data). If neither is available, skip (the physical-sanity checks stand).
    if np.isfinite(area_esd) and area_esd > 0:
        if area / area_esd < snr_threshold:
            return 0.0
    elif np.isfinite(raw_snr) and raw_snr < snr_threshold:
        return 0.0
    # Opt-in per-peak local goodness-of-fit gate (off unless a max is set).
    if local_rwp_max is not None and np.isfinite(local_rwp) and local_rwp > local_rwp_max:
        return 0.0
    return 1.0


def extract_peak_esds(sigDict: dict[str, float], n_peaks: int) -> list[dict[str, float]]:
    """Parse GSAS-II's sigDict into a list of per-peak ESD dicts.

    GSAS-II's `refine_peaks()` returns parameter uncertainties in result[0]
    (sigDict), keyed by parameter name from the varyList. For CW peak fits
    in DoPeakFit (GSASIIpwd.py), keys follow the pattern:
        'pos<i>', 'int<i>', 'sig<i>', 'gam<i>'
    where <i> is the 0-based peak index. Note GSAS uses **'int'** for the
    integrated intensity that PRISMA tracks as 'area' — we rename here so
    downstream code uses consistent naming.

    A parameter only appears in sigDict if it was varied in the
    refine_peaks() call (see GSASIIpwd.SetPeaksParms loop). Missing keys
    therefore mean "ESD not available" → NaN.

    Args:
        sigDict: dict from refine_peaks() result[0], or None / non-dict
                 (treated as "no ESDs available, return all-NaN").
        n_peaks: number of peaks in the fit (controls output length).

    Returns:
        List of length n_peaks, each entry a dict with keys
        'pos', 'area', 'sigma', 'gamma' mapping to the corresponding ESDs
        (or NaN when missing).
    """
    if not isinstance(sigDict, dict):
        return [
            {
                "pos": float("nan"),
                "area": float("nan"),
                "sigma": float("nan"),
                "gamma": float("nan"),
            }
            for _ in range(n_peaks)
        ]
    out = []
    for i in range(n_peaks):
        out.append(
            {
                "pos": float(sigDict.get(f"pos{i}", float("nan"))),
                "area": float(sigDict.get(f"int{i}", float("nan"))),
                "sigma": float(sigDict.get(f"sig{i}", float("nan"))),
                "gamma": float(sigDict.get(f"gam{i}", float("nan"))),
            }
        )
    return out


def group_peaks_by_overlap(
    active_peaks: list["PeakParams"],
    reference_peaks: dict | None = None,
    n_fwhm: float = 5.0,
    isolate: bool = False,
) -> list[list[int]]:
    """Partition peaks into non-overlapping groups for independent fitting.

    When reference_peaks is provided, computes each peak's physical extent from
    its FWHM (derived from fitted sigma/gamma) and groups peaks whose extents
    overlap. When no baseline data is available, falls back to user-defined limits.

    When isolate=True, forces each peak into its own group regardless of overlap.
    This gives each peak its own Jacobian during refinement.

    Args:
        active_peaks: List of PeakParams with .position and .limits.
        reference_peaks: Optional dict with 'sigma' and 'gamma' arrays
            (shape: n_peaks × n_azimuths, units: centideg² and centideg).
            When provided, enables physics-based FWHM grouping.
        n_fwhm: Number of FWHM half-widths on each side of the peak position
            to define its extent. Default 5.0 captures ~99% of intensity.

    Returns:
        List of groups, where each group is a list of indices into active_peaks.
    """
    if not active_peaks:
        return []
    if len(active_peaks) == 1:
        return [[0]]
    if isolate:
        return [[i] for i in range(len(active_peaks))]

    n_peaks = len(active_peaks)

    # Compute per-peak extents: (lower_bound, upper_bound)
    if reference_peaks is not None and "sigma" in reference_peaks and "gamma" in reference_peaks:
        # FWHM-based extents from reference data (averaged across azimuths)
        extents = []
        for i in range(n_peaks):
            avg_sigma = float(
                np.median(reference_peaks["sigma"][i][reference_peaks["sigma"][i] >= 0])
            )
            avg_gamma = float(
                np.median(reference_peaks["gamma"][i][reference_peaks["gamma"][i] >= 0])
            )
            fwhm = estimate_peak_fwhm(avg_sigma, avg_gamma)
            half_extent = n_fwhm * fwhm
            pos = active_peaks[i].position
            extents.append((pos - half_extent, pos + half_extent))
        logger.debug(
            f"FWHM-based peak extents: {[(f'{lo:.3f}', f'{hi:.3f}') for lo, hi in extents]}"
        )
    else:
        # Fallback: user-defined limits
        extents = [(p.limits[0], p.limits[1]) for p in active_peaks]

    # Sort peak indices by lower extent bound
    sorted_indices = sorted(range(n_peaks), key=lambda i: extents[i][0])

    # Sweep-line grouping: merge peaks whose extents overlap
    groups = [[sorted_indices[0]]]
    group_upper = extents[sorted_indices[0]][1]

    for i in range(1, len(sorted_indices)):
        idx = sorted_indices[i]
        if extents[idx][0] < group_upper:
            # Overlaps with current group
            groups[-1].append(idx)
            group_upper = max(group_upper, extents[idx][1])
        else:
            # No overlap — start new group
            groups.append([idx])
            group_upper = extents[idx][1]

    return groups


@dataclass
class GSASParams:
    """Parameters for GSAS processing configuration."""

    # Home directory for outputs
    home_dir: str  # Root directory for output data (e.g., /home/user/Processor)

    # Explicit input paths (user specifies exactly where data is)
    images_path: str  # Exact path to images directory
    refs_path: str | None  # Exact path to references directory (None if no refs)

    # File paths
    control_file: str
    mask_file: str
    intplot_export: bool | str  # False, True/"plots", or "zarr_only"

    # Sample information
    sample: str
    setting: str
    stage: Stages
    notes: str
    exposure: float  # exposure seconds (recipes convert string/numeric input to float)

    # Peak configuration
    active_peaks: list[PeakParams]

    # Analysis parameters
    azimuths: tuple[float, float]
    frames: tuple[int, int]  # (start_frame, end_frame) - use -1 for end_frame to process all
    # Note: Frame filtering (e.g., excluding air frames) should be done
    # in post-processing/visualization, not during core data processing

    # Processing parameters
    spacing: int
    step: int

    # Detector & beam parameters (REQUIRED for calibration and d-spacing)
    pixel_size: tuple[float, float]  # Detector pixel size in microns, e.g., (172.0, 172.0)
    wavelength: float  # X-ray wavelength in Angstroms, e.g., 0.240
    detector_size: tuple[int, int]  # Detector dimensions in pixels, e.g., (1475, 1679)

    # Optional peak configuration (fields with defaults must come last)
    available_peaks: list[PeakParams] | None = None  # Background/interference peaks
    save_full_powder: bool = False  # Save full azimuthal-resolution powder patterns to zarr
    isolate_peaks: bool = False  # Force each peak into its own refinement group

    # Automatic peak detection (opt-in). When auto_peaks is True and active_peaks is
    # empty, the pipeline detects peaks from the integrated 1D pattern before fitting
    # (see XRD.core.auto_peaks_integration). auto_peaks_options are forwarded to the
    # classical detector (e.g. {"snr": 3.0, "shoulders": True}).
    auto_peaks: bool = False
    auto_peaks_options: dict | None = None

    # Threshold-based masking (replaces broken .immask file approach)
    mask_threshold_min: float | None = None  # Min pixel intensity (below = masked)
    mask_threshold_max: float | None = None  # Max pixel intensity (above = masked)
    mask_sigma: float | None = None  # esdMul for GeneratePixelMask fast mode

    # Y-axis label for plots (user-defined, defaults from stage: in-situ→"Time (min)", ex-situ→"Depth (μm)")
    y_axis_label: str | None = None

    # Rolling-window pre-fit smoothing along the frame axis.
    # 0 disables; N > 0 replaces each frame's Yobs with the mean/sum over
    # Yobs[i-N : i+N+1] before fitting. Amplifies weak peaks at the cost of
    # temporal resolution and some peak broadening when peaks drift across
    # the window. Requires azimuthal dispatch mode.
    rolling_window: int = 0
    rolling_mode: str = "mean"  # "mean" or "sum"

    # Detection cutoff for compute_fit_ok's area/area_esd check. A peak
    # with area / area_esd < snr_threshold is flagged as "not detected"
    # (fit_ok = 0), catching the soft-inflation failure mode where the
    # optimizer absorbs noise into a fake peak. Default 3.0 ≈ "3-sigma
    # above zero" — the crystallographic detection convention. Raise to
    # 5+ for rolled datasets where ESDs are optimistically small (rolling
    # introduces residual correlation; see XRD/processing/rolling.py:10-13).
    snr_threshold: float = 3.0

    # When True (default), physical/derived columns of any peak row that failed
    # presence validation (fit_ok != 1.0) are replaced with NaN before writing,
    # so absent/rejected peaks store the missing-sentinel instead of junk. Set
    # False to retain the raw (junk) values for debugging — fit_ok, the ESDs, and
    # the raw_snr/local_rwp diagnostics are written either way.
    suppress_rejected_peaks: bool = True

    # Optional opt-in gate on the per-peak local R-factor (compute_local_rwp):
    # when set, a peak whose local_rwp exceeds this is flagged not-ok (junk
    # shape). None (default) disables the gate — local_rwp is still stored as a
    # diagnostic. The Rwp scale is data-dependent; calibrate before enabling.
    local_rwp_max: float | None = None

    def __post_init__(self) -> None:
        """
        Initialize available_peaks and validate required parameters.

        Performs fail-fast validation on required parameters to catch
        configuration errors early.
        """
        if self.available_peaks is None:
            self.available_peaks = []

        # =====================================================================
        # FAIL-FAST VALIDATION
        # =====================================================================
        # Validate home_dir if provided
        if self.home_dir:
            if not os.path.exists(self.home_dir):
                # For new processing locations, we create the directory
                # This is acceptable since home_dir is the output location
                try:
                    os.makedirs(self.home_dir, exist_ok=True)
                    logger.info(f"Created home_dir: {self.home_dir}")
                except OSError as e:
                    raise exceptions.ConfigurationError(
                        f"Cannot create home_dir: {self.home_dir}",
                        details={"path": self.home_dir, "error": str(e)},
                    ) from e
            elif not os.path.isdir(self.home_dir):
                raise exceptions.ConfigurationError(
                    f"home_dir is not a directory: {self.home_dir}", details={"path": self.home_dir}
                )

        # Validate active_peaks. Empty is allowed only when automatic detection is on
        # (auto_peaks): the pipeline fills active_peaks from the integrated pattern
        # before fitting (see XRD.core.auto_peaks_integration). Otherwise at least one
        # peak is required.
        if not self.active_peaks and not getattr(self, "auto_peaks", False):
            raise exceptions.ConfigurationError(
                "GSASParams requires at least one active peak "
                "(or set auto_peaks=True for automatic detection)",
                details={"active_peaks": self.active_peaks},
            )

        # Validate frame range
        if self.frames[0] > self.frames[1] and self.frames[1] != -1:
            raise exceptions.ConfigurationError(
                f"Invalid frame range: start ({self.frames[0]}) > end ({self.frames[1]})",
                details={"frames": self.frames},
            )

        # Validate azimuth range
        if self.azimuths[0] >= self.azimuths[1]:
            raise exceptions.ConfigurationError(
                f"Invalid azimuth range: start ({self.azimuths[0]}) >= end ({self.azimuths[1]})",
                details={"azimuths": self.azimuths},
            )

        # Validate rolling-window settings
        if self.rolling_window < 0:
            raise exceptions.ConfigurationError(
                f"rolling_window must be >= 0, got {self.rolling_window}",
                details={"rolling_window": self.rolling_window},
            )
        if self.rolling_mode not in ("mean", "sum"):
            raise exceptions.ConfigurationError(
                f"rolling_mode must be 'mean' or 'sum', got {self.rolling_mode!r}",
                details={"rolling_mode": self.rolling_mode},
            )

        # Validate optional per-peak local-Rwp gate
        if self.local_rwp_max is not None and self.local_rwp_max <= 0:
            raise exceptions.ConfigurationError(
                f"local_rwp_max must be > 0 when set, got {self.local_rwp_max}",
                details={"local_rwp_max": self.local_rwp_max},
            )

        # Import path_manager for path generation
        from XRD.utils.path_manager import create_standard_structure

        # Ensure directory structure exists for outputs (now guaranteed to be a valid directory)
        if self.home_dir:
            create_standard_structure(self.home_dir)

    @property
    def miller(self) -> int:
        """Return miller index of first peak for compatibility."""
        if self.active_peaks:
            return int(self.active_peaks[0].miller_index)
        return 211  # Default

    @property
    def limits(self) -> tuple[float, float]:
        """Return combined limits covering all peaks."""
        if not self.active_peaks:
            return (4.5, 9.0)

        all_limits = [peak.limits for peak in self.active_peaks]
        min_limit = min(limit[0] for limit in all_limits)
        max_limit = max(limit[1] for limit in all_limits)
        return (min_limit, max_limit)

    @property
    def backgrounds(self) -> tuple[float, float]:
        """Return background limits (same as overall limits)."""
        return self.limits

    @property
    def num_peaks(self) -> int:
        """Return number of active peaks."""
        return len(self.active_peaks)

    def get_intplot_mode(self) -> str:
        """
        Normalize intplot_export value to a standard mode string.

        Returns:
            "disabled" - Normal processing (fit peaks, save XRDDataset)
            "plots" - Generate intensity plots + zarr data
            "zarr_only" - Generate zarr data only, skip plots
        """
        if isinstance(self.intplot_export, bool):
            return "plots" if self.intplot_export else "disabled"
        elif isinstance(self.intplot_export, str):
            mode = self.intplot_export.lower().strip()
            if mode in ("zarr_only", "zarr", "data_only"):
                return "zarr_only"
            elif mode in ("plots", "both", "all"):
                return "plots"
            else:
                return "disabled"
        else:
            return "disabled"

    def filename(self) -> str:
        """Generate base filename for this dataset with peak info."""
        peak_names = "-".join(
            [peak.miller_index for peak in self.active_peaks[:2]]
        )  # Limit to first 2 peaks
        return f"{self.sample}-{self.stage.name}-{peak_names}"

    def total_angle(self) -> float:
        """Calculate total azimuthal angle range."""
        return self.azimuths[-1] - self.azimuths[0]

    def image_file(self) -> str:
        """
        Return explicit path to images directory.

        Returns:
            Path to images directory as specified by user
        """
        return self.images_path

    def ref_file(self) -> str | None:
        """
        Return explicit path to references directory.

        Returns:
            Path to refs directory (or None if no references available)
        """
        return self.refs_path

    def save_path(self, timestamp: str | None = None) -> str:
        """
        Generate path for saving Zarr data.

        Args:
            timestamp: Optional timestamp (generates new if None)

        Returns:
            Path to Zarr storage: {home_dir}/Processed/{DateStamp}/{Sample}/Zarr/{ParamsString}/
            Example params: Sample1_Setting1_AFT_211-200-110_143022
        """
        from XRD.utils.path_manager import (
            _build_rolling_suffix,
            generate_zarr_params_string,
            get_timestamp,
            get_zarr_path,
        )

        if timestamp is None:
            timestamp = get_timestamp()

        # Generate parameter string
        params_string = generate_zarr_params_string(
            sample=self.sample,
            setting=self.setting,
            stage=self.stage.name,
            peaks=[(peak.name, peak.miller_index) for peak in self.active_peaks],
            timestamp=timestamp,
            notes=self.notes,
            rolling_suffix=_build_rolling_suffix(self.rolling_window, self.rolling_mode),
        )

        # Generate full path
        path = get_zarr_path(self.home_dir, self.sample, params_string)
        return path

    def intensity_plot_path(self, timestamp: str | None = None) -> str:
        """
        Generate path for saving intensity plots (dataset-level, not per-peak).

        Note: Intensity plots are for the entire dataset, so no peak identifier in path.

        Args:
            timestamp: Optional timestamp (generates new if None)

        Returns:
            Path to intensity plot directory
            Example params: Sample1_Setting1_AFT_143022
        """
        from XRD.utils.path_manager import (
            _build_rolling_suffix,
            generate_intensity_params_string,
            get_intensity_path,
            get_timestamp,
        )

        if timestamp is None:
            timestamp = get_timestamp()

        # Generate parameter string (no peak info, dataset-level)
        params_string = generate_intensity_params_string(
            sample=self.sample,
            setting=self.setting,
            stage=self.stage.name,
            timestamp=timestamp,
            notes=self.notes,
            rolling_suffix=_build_rolling_suffix(self.rolling_window, self.rolling_mode),
        )

        # Generate full path
        return get_intensity_path(self.home_dir, self.sample, params_string)

    def get_dataset_id(self) -> str:
        """
        Generate unique dataset ID for this parameter configuration.
        Used to link analysis outputs back to source data.

        Returns:
            8-character hex string identifying this dataset
        """
        from XRD.utils.path_manager import generate_dataset_id

        params_dict = {
            "sample": self.sample,
            "setting": self.setting,
            "stage": self.stage.name,
            "azimuths": self.azimuths,
            "frames": self.frames,
            "spacing": self.spacing,
            "peaks": [p.miller_index for p in self.active_peaks],
        }

        return generate_dataset_id(params_dict)

    # ============ PEAK METADATA METHODS (replacing PeakConfig) ============

    def get_active_peak_positions(self) -> list[float]:
        """Get list of active peak positions for fitting."""
        return [peak.position for peak in self.active_peaks]

    def get_available_peak_positions(self) -> list[float]:
        """Get list of available peak positions (background/interference peaks)."""
        return [peak.position for peak in (self.available_peaks or [])]

    def get_background_candidates(self, limits: tuple[float, float]) -> list[float]:
        """
        Get peaks that should be treated as background peaks.
        Returns available peaks that are not active and within the analysis range.

        Args:
            limits: 2θ range limits (min, max)

        Returns:
            List of peak positions to add as background peaks
        """
        active_positions = set(self.get_active_peak_positions())
        available_positions = self.get_available_peak_positions()

        # Find interference candidates: available but not selected for analysis
        interference_peaks = [pos for pos in available_positions if pos not in active_positions]

        # Filter to only peaks within the background fitting range
        background_candidates = [pos for pos in interference_peaks if limits[0] <= pos <= limits[1]]

        return background_candidates

    def get_miller_indices(self) -> list[int]:
        """Get Miller indices for active peaks."""
        return [int(peak.miller_index) for peak in self.active_peaks]

    def get_peak_names(self) -> list[str]:
        """Get display names for active peaks."""
        return [peak.name for peak in self.active_peaks]

    def get_peak_metadata(self, peak_position: float) -> dict:
        """
        Get metadata for a specific peak position.

        Args:
            peak_position: 2θ position of the peak

        Returns:
            Dictionary with peak metadata
        """
        # Search in active peaks first
        for peak in self.active_peaks:
            if abs(peak.position - peak_position) < 0.01:  # Tolerance for float comparison
                return {
                    "name": peak.name,
                    "miller_index": peak.miller_index,
                    "position": peak.position,
                    "limits": peak.limits,
                    "category": "active",
                }

        # Search in available peaks
        for peak in self.available_peaks or []:
            if abs(peak.position - peak_position) < 0.01:
                return {
                    "name": peak.name,
                    "miller_index": peak.miller_index,
                    "position": peak.position,
                    "limits": peak.limits,
                    "category": "available",
                }

        # Default metadata for unknown peaks
        return {
            "name": f"Peak {peak_position:.2f}°",
            "miller_index": "000",
            "position": peak_position,
            "limits": (peak_position - 0.2, peak_position + 0.2),
            "category": "unknown",
        }


# TODO(ppds): Implement .ppds (PRISMA Processed Dataset) extension — zip the
# Zarr directory and rename with .ppds extension so the output has a distinct
# identity. Update save/load methods, file dialogs, and documentation.


class XRDDataset:
    """
    Unified 4D dataset for XRD data with flexible access patterns.
    Shape: (peaks, frames, azimuths, measurements)

    FIXED: Uses numpy arrays internally during construction, converts to dask for computation
    """

    def __init__(
        self,
        n_peaks: int,
        n_frames: int,
        n_azimuths: int,
        measurement_cols: list[str],
        params: "GSASParams",
        chunks: tuple | None = None,
        created_timestamp: str | None = None,
    ):
        """
        Initialize XRD dataset.

        Args:
            n_peaks: Number of diffraction peaks
            n_frames: Number of time/depth frames
            n_azimuths: Number of azimuthal bins
            measurement_cols: List of measurement column names
            params: Processing parameters
            chunks: Dask chunking strategy
        """
        self.n_peaks = n_peaks
        self.n_frames = n_frames
        self.n_azimuths = n_azimuths
        self.measurement_cols = measurement_cols
        self.n_measurements = len(measurement_cols)
        self.params = params

        # Create measurement column mapping
        self.col_idx = {col: i for i, col in enumerate(measurement_cols)}

        # Advanced chunking strategy optimized for 100MB target (2025 best practice)
        if chunks is None:
            chunks = self._calculate_optimal_chunks(
                n_peaks, n_frames, n_azimuths, self.n_measurements
            )
        self.chunks = chunks

        # Timestamp
        self.created_timestamp = created_timestamp

        # CRITICAL FIX: Use numpy arrays during construction
        # Will convert to dask after data is populated.
        # Default measurement values to NaN (not 0) so consumers can distinguish
        # "no fit ran / fit raised exception" (NaN — no value was ever written)
        # from "fit converged but drove parameter to zero" (0 — explicit write).
        # This is the diagnostic signal Phase B Q2 needs ("where is area==0
        # originating?"). The mask filter in set_frame_data (~line 686) still
        # skips NaN inputs, so explicit NaN writes are harmless no-ops.
        self._numpy_data = np.full(
            (n_peaks, n_frames, n_azimuths, self.n_measurements), np.nan, dtype="float32"
        )
        self._numpy_frame_numbers = np.zeros((n_peaks, n_frames), dtype="int32")
        self._numpy_azimuth_angles = np.zeros((n_peaks, n_azimuths), dtype="float32")

        # Initialize dask arrays as None (will be set in finalize)
        self.data: da.Array | None = None
        self.frame_numbers: da.Array | None = None
        self.azimuth_angles: da.Array | None = None

        # Metadata
        self.peak_miller_indices = np.zeros(n_peaks, dtype="int32")

        # Reference / derived fields populated later by the processing pipeline
        # (reference aggregation, strain/pct calculation) or by load(). Declared
        # here so the attributes have stable, checkable types.
        self.reference_values: dict[str, np.ndarray] | None = None
        self.reference_d: np.ndarray | None = None
        self.reference_raw: np.ndarray | None = None
        self.reference_raw_cols: list[str] = []
        self.two_theta: np.ndarray | None = None
        self.intensity_avg: np.ndarray | None = None
        self.intensity_full: np.ndarray | None = None
        self.failed_frames: list | None = None
        self.processing_timestamp: str | None = None

        # Track if we're in construction mode
        self._construction_mode = True

    def _calculate_optimal_chunks(
        self, n_peaks: int, n_frames: int, n_azimuths: int, n_measurements: int
    ) -> tuple[int, ...]:
        """
        Calculate optimal chunk sizes targeting ~100MB per chunk (2025 Dask best practice).

        Returns:
            Tuple of chunk sizes for (peaks, frames, azimuths, measurements)
        """
        # Target chunk size in bytes (100MB)
        target_bytes = 100 * 1024 * 1024

        # Size of each element (float32 = 4 bytes)
        element_size = 4

        # Calculate total elements that fit in target size
        target_elements = target_bytes // element_size

        # Always keep peaks as 1 (process one Miller index at a time)
        peak_chunk = 1
        meas_chunk = n_measurements  # Keep all measurements together

        # Calculate frame and azimuth chunks to reach target
        remaining_elements = target_elements // (peak_chunk * meas_chunk)

        # Determine optimal frame and azimuth distribution
        if remaining_elements >= n_frames * n_azimuths:
            # Small dataset - can fit everything in one chunk
            frame_chunk = n_frames
            az_chunk = n_azimuths
        else:
            # Balance between frame and azimuth chunks
            # Prefer larger frame chunks for better sequential access
            aspect_ratio = n_frames / n_azimuths if n_azimuths > 0 else 1

            if aspect_ratio >= 1:  # More frames than azimuths
                # Prioritize frame chunks
                frame_chunk = min(n_frames, int((remaining_elements * 0.7) ** 0.5 * aspect_ratio))
                frame_chunk = max(1, min(frame_chunk, n_frames))
                az_chunk = min(n_azimuths, remaining_elements // frame_chunk)
                az_chunk = max(1, az_chunk)
            else:  # More azimuths than frames
                # Balance more evenly
                az_chunk = min(n_azimuths, int((remaining_elements * 0.7) ** 0.5 / aspect_ratio))
                az_chunk = max(1, min(az_chunk, n_azimuths))
                frame_chunk = min(n_frames, remaining_elements // az_chunk)
                frame_chunk = max(1, frame_chunk)

        # Ensure chunks don't exceed array dimensions
        frame_chunk = min(frame_chunk, n_frames)
        az_chunk = min(az_chunk, n_azimuths)

        chunks = (peak_chunk, frame_chunk, az_chunk, meas_chunk)

        # Calculate actual chunk size for reporting
        chunk_elements = peak_chunk * frame_chunk * az_chunk * meas_chunk
        chunk_mb = chunk_elements * element_size / (1024 * 1024)

        logger.debug("   Optimized Chunk Strategy (100MB target):")
        logger.debug(f"   Target: 100MB, Actual: {chunk_mb:.1f}MB per chunk")
        logger.debug(f"   Chunks: {chunks}")
        logger.debug(f"   Elements per chunk: {chunk_elements:,}")

        return chunks

    def set_frame_data(self, peak_idx: int, frame_idx: int, df: pd.DataFrame) -> None:
        """Set entire frame data from DataFrame — vectorized numpy assignment."""
        if not self._construction_mode:
            raise RuntimeError(
                "Cannot modify data after finalization. Data is immutable once converted to Dask."
            )

        df_sorted = df.sort_values("azimuth").reset_index(drop=True)

        # Vectorized azimuth index computation
        start_az = self.params.azimuths[0]
        spacing = self.params.spacing
        az_indices = np.round((df_sorted["azimuth"].to_numpy() - start_az) / spacing).astype(int)
        az_indices = np.clip(az_indices, 0, self.n_azimuths - 1)

        # Set azimuth angles (vectorized)
        self._numpy_azimuth_angles[peak_idx, az_indices] = df_sorted["azimuth"].values.astype(
            "float32"
        )

        # Set frame number
        if "frame" in df_sorted.columns and len(df_sorted) > 0:
            self._numpy_frame_numbers[peak_idx, frame_idx] = df_sorted.iloc[0]["frame"]

        # Vectorized measurement assignment — one column at a time
        for col in self.measurement_cols:
            if col in df_sorted.columns:
                col_idx = self.col_idx[col]
                values = df_sorted[col].values
                mask = ~np.isnan(values)
                if mask.any():
                    self._numpy_data[peak_idx, frame_idx, az_indices[mask], col_idx] = values[mask]

    def _azimuth_to_index(self, azimuth: float) -> int:
        """Convert azimuth angle to array index - FIXED version"""
        # Calculate index based on spacing and start angle
        start_azimuth = self.params.azimuths[0]
        spacing = self.params.spacing

        # Calculate relative position from start, then round to nearest spacing increment
        relative_azimuth = azimuth - start_azimuth
        index = int(round(relative_azimuth / spacing))

        # Ensure index is within bounds
        return max(0, min(index, self.n_azimuths - 1))

    def finalize(self) -> None:
        """Convert numpy arrays to dask arrays after construction is complete"""
        if self._construction_mode:
            logger.debug("Finalizing dataset - converting to Dask arrays...")

            # Convert numpy arrays to dask
            self.data = da.from_array(self._numpy_data, chunks=self.chunks)
            logger.debug("data array converted")
            self.frame_numbers = da.from_array(
                self._numpy_frame_numbers, chunks=(self.chunks[0], self.chunks[1])
            )
            logger.debug("frame_numbers array converted")
            self.azimuth_angles = da.from_array(
                self._numpy_azimuth_angles, chunks=(self.chunks[0], self.chunks[2])
            )
            logger.debug("azimuth_angles array converted")
            # Report statistics — finite count, since NaN is the missing-data
            # sentinel. np.isfinite over the whole cube allocates a bool mask the
            # size of the dataset, so only compute it when DEBUG logging is
            # actually enabled (log-only; no functional effect, bit-identical).
            if logger.isEnabledFor(logging.DEBUG):
                finite_n = int(np.sum(np.isfinite(self._numpy_data)))
                total = self._numpy_data.size
                logger.debug(
                    "Dataset finalized: %d/%d finite values (%.2f%%)",
                    finite_n,
                    total,
                    100 * finite_n / total if total else 0.0,
                )

            # Clear construction mode flag
            self._construction_mode = False

            # Release the raw numpy backing arrays. Once finalized, every access
            # path uses the dask self.data / frame_numbers / azimuth_angles —
            # there is no post-finalize reader of these _numpy_* attributes (all
            # readers are in __init__, behind set_frame_data's construction guard,
            # or inside `if self._construction_mode:` branches). On this dask
            # da.from_array copies its input rather than viewing it, so keeping
            # these would be a full duplicate of the dataset resident in memory.
            # Co-located with the construction-mode flip so the invariant holds:
            # _construction_mode is False  <=>  these are released. Must stay
            # after the da.from_array wraps and the finite-count stat above.
            self._numpy_data = None
            self._numpy_frame_numbers = None
            self._numpy_azimuth_angles = None

    # ============ FLEXIBLE ACCESS PATTERNS ============

    def get_peak(self, peak_idx: int) -> da.Array:
        """Get all data for a specific peak"""
        if self.data is None:
            self.finalize()
        assert self.data is not None
        return cast(da.Array, self.data[peak_idx])

    def get_frame(self, peak_idx: int, frame_idx: int) -> da.Array:
        """Get specific frame data"""
        if self.data is None:
            self.finalize()
        assert self.data is not None
        return cast(da.Array, self.data[peak_idx, frame_idx])

    def get_azimuth_timeseries(self, peak_idx: int, azimuth_idx: int) -> da.Array:
        """Get time series for specific peak/azimuth"""
        if self.data is None:
            self.finalize()
        assert self.data is not None
        return cast(da.Array, self.data[peak_idx, :, azimuth_idx])

    def get_measurement(self, measurement: str) -> da.Array:
        """Get specific measurement across all dimensions"""
        if self.data is None:
            self.finalize()
        assert self.data is not None
        col_idx = self.col_idx[measurement]
        return cast(da.Array, self.data[:, :, :, col_idx])

    def get_peak_measurement(self, peak_idx: int, measurement: str) -> da.Array:
        """Get specific measurement for one peak"""
        if self.data is None:
            self.finalize()
        assert self.data is not None
        col_idx = self.col_idx[measurement]
        return cast(da.Array, self.data[peak_idx, :, :, col_idx])

    # ============ COMPUTATIONAL METHODS ============

    def calculate_delta(self, measurement: str, axis: int = 1) -> None:
        """Calculate differences along specified axis and write to pre-allocated column."""
        delta_name = f"delta {measurement}"

        if self._construction_mode:
            col_idx = self.col_idx[measurement]
            data_slice = self._numpy_data[:, :, :, col_idx]
            delta_values = np.diff(data_slice, axis=axis, prepend=0)

            if delta_name in self.col_idx:
                # Pre-allocated path (production) — write in-place, no copy
                self._numpy_data[:, :, :, self.col_idx[delta_name]] = delta_values
            else:
                # Fallback for datasets constructed without pre-allocated columns
                self._numpy_data = np.concatenate(
                    [self._numpy_data, delta_values[..., np.newaxis]], axis=-1
                )
                self.col_idx[delta_name] = self.n_measurements
                self.measurement_cols.append(delta_name)
                self.n_measurements += 1
        else:
            # Dask path (for post-finalization use, e.g. in visualizer)
            if self.data is None:
                self.finalize()
            assert self.data is not None
            col_idx = self.col_idx[measurement]
            data_slice = self.data[:, :, :, col_idx]
            delta_values = da.diff(data_slice, axis=axis, prepend=0)
            self.add_measurement(delta_name, delta_values)

    def calculate_strain(self, reference_d: np.ndarray) -> None:
        """Calculate strain and write to pre-allocated columns (or append if not pre-allocated)."""
        logger.debug("calculating strain...")
        if self._construction_mode:
            d_col_idx = self.col_idx["d"]
            d_values = self._numpy_data[:, :, :, d_col_idx]

            # Broadcast reference_d to match data dimensions. The broadcast view
            # is only ever read (through the masks and masked division below),
            # never mutated, so materializing it with .copy() would allocate a
            # full (peaks, frames, azimuths) plane for nothing — the dask branch
            # already broadcasts without copying. Values and dtype are identical.
            if reference_d.ndim == 2:  # (peaks, azimuths)
                reference_d_broadcast = np.broadcast_to(
                    reference_d[:, np.newaxis, :], (self.n_peaks, self.n_frames, self.n_azimuths)
                )
            else:
                reference_d_broadcast = reference_d

            # Calculate strain only where both values are valid; leave the rest
            # as NaN (the missing-data sentinel) so suppressed / no-fit cells do
            # not read as a real "zero strain" measurement.
            strain = np.full_like(d_values, np.nan)
            d_mask = (d_values != 0) & ~np.isnan(d_values)
            ref_mask = (reference_d_broadcast != 0) & ~np.isnan(reference_d_broadcast)
            combined_mask = d_mask & ref_mask
            strain[combined_mask] = (
                d_values[combined_mask] - reference_d_broadcast[combined_mask]
            ) / reference_d_broadcast[combined_mask]

            if "strain" in self.col_idx:
                # Pre-allocated path (production) — write in-place, no copy
                self._numpy_data[:, :, :, self.col_idx["strain"]] = strain
                self._numpy_data[:, :, :, self.col_idx["abs strain"]] = np.abs(strain)
            else:
                # Fallback for datasets constructed without pre-allocated columns
                self._numpy_data = np.concatenate(
                    [self._numpy_data, strain[..., np.newaxis]], axis=-1
                )
                self.col_idx["strain"] = self.n_measurements
                self.measurement_cols.append("strain")
                self.n_measurements += 1

                self._numpy_data = np.concatenate(
                    [self._numpy_data, np.abs(strain)[..., np.newaxis]], axis=-1
                )
                self.col_idx["abs strain"] = self.n_measurements
                self.measurement_cols.append("abs strain")
                self.n_measurements += 1

        else:
            # Work with dask arrays after finalization
            assert self.data is not None
            d_col_idx = self.col_idx["d"]
            d_values = self.data[:, :, :, d_col_idx]

            import dask.array as da

            # Broadcast reference_d to match data dimensions
            if reference_d.ndim == 2:  # (peaks, azimuths)
                # Broadcast to match d_values shape
                reference_d_broadcast = np.broadcast_to(
                    reference_d[:, np.newaxis, :], (self.n_peaks, self.n_frames, self.n_azimuths)
                )
            else:
                reference_d_broadcast = reference_d

            # Convert to dask array
            reference_d_da = da.from_array(reference_d_broadcast, chunks=self.chunks[:3])

            # Calculate strain with proper masking
            # Use da.where to handle division by zero
            strain = da.where(
                (reference_d_da != 0) & (d_values != 0),
                (d_values - reference_d_da) / reference_d_da,
                np.nan,  # Uncomputable (missing/rejected d or ref) → NaN, not 0
            )

            self.add_measurement("strain", strain)

            # Add absolute strain
            abs_strain = da.abs(strain)
            self.add_measurement("abs strain", abs_strain)

    def calculate_pct(self, measurement: str) -> None:
        """Calculate true percentage change: ((measurement - reference) / reference) * 100"""
        # Check for comprehensive reference values first, fallback to reference_d for backward compatibility
        logger.debug(f"calculating pct {measurement}...")
        if hasattr(self, "reference_values") and self.reference_values:
            if measurement not in self.reference_values:
                raise ValueError(
                    f"Reference values for measurement '{measurement}' not available. Available: {list(self.reference_values.keys())}"
                )
            reference_array = self.reference_values[measurement]
        elif hasattr(self, "reference_d") and self.reference_d is not None:
            if measurement != "d":
                raise ValueError(
                    f"Only d-spacing reference available. Cannot calculate PCT for '{measurement}'. Dataset needs reprocessing with updated reference calculation."
                )
            reference_array = self.reference_d
        else:
            raise ValueError(
                "No reference values available for PCT calculation. Dataset must be processed with reference images."
            )

        if measurement not in self.col_idx:
            raise ValueError(f"Measurement '{measurement}' not found in dataset")

        if self.data is None:
            self.finalize()
        assert self.data is not None

        # Get measurement data
        col_idx = self.col_idx[measurement]
        measurement_data = self.data[:, :, :, col_idx]

        # Create reference broadcast to match measurement data shape
        if reference_array.ndim == 2:  # (peaks, azimuths)
            # Broadcast to (peaks, frames, azimuths)
            reference_broadcast = da.from_array(
                np.broadcast_to(
                    reference_array[:, np.newaxis, :],
                    (self.n_peaks, self.n_frames, self.n_azimuths),
                ),
                chunks=self.chunks[:3],
            )
        else:
            reference_broadcast = da.from_array(reference_array, chunks=self.chunks[:3])

        # Calculate TRUE percentage change with proper masking to avoid division by zero
        pct_values = da.where(
            (reference_broadcast != 0) & (measurement_data != 0) & ~da.isnan(reference_broadcast),
            ((measurement_data - reference_broadcast) / reference_broadcast)
            * 100,  # True percentage change
            np.nan,  # Uncomputable (missing/rejected value or ref) → NaN, not 0
        )

        pct_name = f"pct {measurement}"
        self.add_measurement(pct_name, pct_values)

    def add_measurement(self, name: str, values: da.Array | np.ndarray) -> None:
        """Add a new measurement to the dataset"""
        if self.data is None:
            self.finalize()
        assert self.data is not None

        if name not in self.col_idx:
            # Ensure values have correct shape
            if values.shape[:3] != self.data.shape[:3]:
                raise ValueError(
                    f"New measurement shape {values.shape} incompatible with dataset shape {self.data.shape[:3]}"
                )

            # Expand data array
            values_expanded = values[..., np.newaxis] if values.ndim == 3 else values

            # Convert numpy to dask if needed
            if isinstance(values_expanded, np.ndarray):
                values_expanded = da.from_array(values_expanded, chunks=self.chunks)

            new_data = da.concatenate([self.data, values_expanded], axis=-1)
            self.data = new_data

            # Update metadata
            self.col_idx[name] = self.n_measurements
            self.measurement_cols.append(name)
            self.n_measurements += 1

    # ============ I/O METHODS - FIXED ============

    def save(self, path: str) -> None:
        """Save to Zarr format (delegates to XRD.core.io)."""
        from XRD.core.io import save_dataset

        save_dataset(self, path)

    @classmethod
    def load(cls, path: str, params: "GSASParams") -> "XRDDataset":
        """Load from Zarr format (delegates to XRD.core.io)."""
        from XRD.core.io import load_dataset

        return load_dataset(path, params, cls)

    # ============ CONVERSION FOR VISUALIZATION ============

    def to_visualization_dataframe(self, peak_idx: int, measurement: str) -> pd.DataFrame:
        """
        Convert specific peak and measurement to DataFrame for visualization.
        Returns DataFrame with columns: frame, azimuth, value
        """
        if measurement not in self.col_idx:
            raise ValueError(f"Measurement '{measurement}' not found in dataset")

        if self.data is None:
            self.finalize()
        assert self.data is not None

        col_idx = self.col_idx[measurement]
        peak_data = self.data[peak_idx, :, :, col_idx].compute()

        # Create coordinate arrays
        frames = np.arange(self.n_frames)
        azimuths = np.array(
            [self.params.azimuths[0] + i * self.params.spacing for i in range(self.n_azimuths)]
        )

        # Create meshgrid and flatten
        frame_grid, azimuth_grid = np.meshgrid(frames, azimuths, indexing="ij")

        df = pd.DataFrame(
            {
                "frame": frame_grid.flatten(),
                "azimuth": azimuth_grid.flatten(),
                measurement: peak_data.flatten(),
            }
        )

        # Remove NaN values
        df = df.dropna()

        return df
