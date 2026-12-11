# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""GSAS-II integration subpackage.

Separates GSAS-II-specific code (project setup, 2D-1D integration,
peak fitting) from library-agnostic pipeline orchestration.
"""

from XRD.core.gsas.fitting import (
    _fit_single_histogram,
    fit_histogram_batch,
    process_frame_batch,
)
from XRD.core.gsas.integration import (
    _do_integration,
    _integrate_single_frame,
    integrate_batch,
)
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
