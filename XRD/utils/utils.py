# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Utility Functions Module
========================
General utility functions and helpers for XRD processing.

Author(s): William Gonzalez
Date: October 2025
Version: 1.2.0
"""

import functools
from typing import cast

import numpy as np


@functools.lru_cache(maxsize=128)
def calculate_d_spacing(two_theta: float, wavelength: float) -> float:
    """
    Calculate d-spacing using Bragg's law with caching
    """
    return float(wavelength / (2 * np.sin(np.radians(two_theta / 2))))


def detect_outliers(data: np.ndarray, threshold: float = 1.5) -> np.ndarray:
    """
    Detect outliers using IQR method
    """
    q1 = np.percentile(data, 25)
    q3 = np.percentile(data, 75)
    iqr = q3 - q1
    lower_bound = q1 - threshold * iqr
    upper_bound = q3 + threshold * iqr
    return cast(np.ndarray, (data >= lower_bound) & (data <= upper_bound))
