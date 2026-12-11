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
PRISMA Recipe Builder Launcher (development convenience)
========================================================
Thin wrapper for running the Recipe Builder GUI from a source checkout with
``python run_recipe_builder.py``. The installed ``prisma-recipe-builder``
console script invokes :func:`XRD.gui.recipe_builder.main` directly.
"""

from XRD.gui.recipe_builder import main

if __name__ == "__main__":
    main()
