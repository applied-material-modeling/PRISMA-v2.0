# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
PRISMA Test Suite
=================

Automated tests for PRISMA - Parallel Refinement and Integration System
for Multi-Azimuthal Analysis.

Test Organization:
    tests/
    ├── conftest.py              # Shared fixtures
    ├── test_gsas_processing.py  # XRDDataset, GSASParams, PeakParams
    ├── test_image_loader.py     # ImageLoader, ImageFrameInfo
    ├── test_recipes.py          # Recipe validation and loading
    ├── test_config_manager.py   # Configuration management
    └── test_data_generator.py   # Data generation pipeline

Running Tests:
    pytest                       # Run all tests
    pytest -v                    # Verbose output
    pytest -k "test_dataset"     # Run tests matching pattern
    pytest --cov=XRD             # With coverage report
    pytest -m "not slow"         # Skip slow tests
    pytest -m "not gui"          # Skip GUI tests

Markers:
    @pytest.mark.slow            # Tests that take > 5 seconds
    @pytest.mark.integration     # Integration tests (multiple modules)
    @pytest.mark.gui             # Tests requiring Qt display
"""
