# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Core module - Data structures and GSAS-II integration
=====================================================

Author(s): William Gonzalez
Date: October 2025
Version: 1.2.0
"""

from typing import Any

_GSAS_NAMES = {
    "XRDDataset",
    "GSASParams",
    "PeakParams",
    "Stages",
    "fit_images",
    "integrate_images",
    "process_images",
    "load_or_process_data",
    "subtract_datasets",
}
_LOADER_NAMES = {"ImageLoader", "ImageFrameInfo", "validate_frame_ordering"}


def __getattr__(name: str) -> Any:
    """Lazy imports — avoid pulling in dask/scipy/GSAS-II just to touch this package."""
    if name in _GSAS_NAMES:
        import XRD.core.gsas_processing as gp

        return getattr(gp, name)
    if name in _LOADER_NAMES:
        import XRD.core.image_loader as il

        return getattr(il, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = list(_GSAS_NAMES | _LOADER_NAMES)
