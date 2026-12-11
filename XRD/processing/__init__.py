# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Processing module - Data generation and workflow management
===========================================================

Author(s): William Gonzalez
Date: October 2025
Version: 1.2.0
"""

from typing import Any


def __getattr__(name: str) -> Any:
    """Lazy imports — avoid pulling in dask/scipy/GSAS-II just to touch this package."""
    if name == "generate_data":
        from XRD.processing.data_generator import main as generate_main

        return generate_main
    if name == "batch_process":
        from XRD.processing.batch_processor import main as batch_main

        return batch_main
    if name == "create_gsas_params_from_recipe":
        from XRD.processing.recipes import create_gsas_params_from_recipe

        return create_gsas_params_from_recipe
    if name == "load_recipe_from_file":
        from XRD.processing.recipes import load_recipe_from_file

        return load_recipe_from_file
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "generate_data",
    "batch_process",
    "create_gsas_params_from_recipe",
    "load_recipe_from_file",
]
