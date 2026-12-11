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
PRISMA Batch Processor Launcher (development convenience)
=========================================================
Thin wrapper for running the batch processor from a source checkout. The
installed ``prisma-batch`` console script invokes
:func:`XRD.processing.batch_processor.main` directly.

Usage:
    python run_batch_processor.py                  # Process all recipes in recipes/
    python run_batch_processor.py recipe.json      # Process single recipe
    python run_batch_processor.py --help           # Show help information
"""

from XRD.processing.batch_processor import main

if __name__ == "__main__":
    main()
