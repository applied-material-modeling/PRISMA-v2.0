# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
HPC module - High-performance computing cluster support
=======================================================

Author(s): William Gonzalez
Date: October 2025
Version: 1.2.0
"""

from XRD.hpc.cluster import (
    MPIExecutor,
    SerialExecutor,
    configure_hpc_environment,
    get_executor,
    is_mpi_environment,
)
from XRD.hpc.run_service import (
    RunHandle,
    RunService,
    RunSpec,
    RunStatus,
    StubRunService,
    make_run_service,
)

__all__ = [
    "get_executor",
    "MPIExecutor",
    "SerialExecutor",
    "is_mpi_environment",
    "configure_hpc_environment",
    # Run-service facade (local/remote backends build against this contract)
    "RunService",
    "RunSpec",
    "RunHandle",
    "RunStatus",
    "StubRunService",
    "make_run_service",
]
