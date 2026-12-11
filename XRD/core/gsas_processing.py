# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""Backward-compatible re-export layer for gsas_processing.

All functionality has moved to submodules:
  - XRD.core.gsas.project      — GSAS-II env, project init, masks
  - XRD.core.gsas.integration  — 2D→1D integration
  - XRD.core.gsas.fitting      — peak refinement
  - XRD.core.dispatch           — work distribution
  - XRD.core.pipeline           — orchestration pipelines

Import from here for backward compatibility; prefer direct imports
from the submodules for new code. The imports below are intentional
re-exports (F401 is disabled for this file in pyproject.toml).

Author(s): William Gonzalez
Date: October 2025
Version: 1.2.0
"""

import warnings

# Data structures (defined in data_structures.py, re-exported for compat)
from XRD.core.data_structures import (
    GSASParams,
    PeakParams,
    Stages,
    XRDDataset,
    group_peaks_by_overlap,
    stage_from_string,
)

# Work distribution
from XRD.core.dispatch import (
    _distribute_frames,
    _distribute_frames_with_peak_split,
    _distribute_histograms,
    _distribute_histograms_for_bootstrap,
    _merge_peak_split_results,
    _reassemble_frame_results,
    _resolve_dispatch_mode,
)

# Fitting (peak refinement)
from XRD.core.gsas.fitting import (
    _fit_single_histogram,
    fit_histogram_batch,
    process_frame_batch,
)

# Integration (2D → 1D)
from XRD.core.gsas.integration import (
    _do_integration,
    _integrate_single_frame,
    integrate_batch,
)

# GSAS-II project setup & environment
from XRD.core.gsas.project import (
    G2script,
    _apply_masks,
    _check_gsas_available,
    _detect_blas_library,
    _gsas_import_error,
    _gsas_optimization_info,
    _performance_monitoring_available,
    _setup_worker_environment,
    calculate_gsas_performance_config,
    initialize_project,
    log_frame_error,
    optimize_numpy_performance,
    setup_hpc_environment,
)

# Pipeline orchestration
from XRD.core.pipeline import (
    _extract_powder_data,
    _process_peak_split_work_unit,
    fit_images,
    integrate_images,
    integrate_reference_images,
    load_or_process_data,
    main,
    process_images,
    subtract_datasets,
)

warnings.filterwarnings("ignore")
