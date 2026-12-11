#!/bin/bash
# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

################################################################################
# PRISMA Headless Recipe Builder
# ===============================
# Bash wrapper for the interactive CLI recipe builder.
#
# Usage:
#   ./scripts/recipe_cli.sh                              # Create new recipe
#   ./scripts/recipe_cli.sh path/to/recipe.json          # Edit existing recipe
#   ./scripts/recipe_cli.sh --dupe path/to/recipe.json   # Duplicate recipe (new filename, pre-filled values)
#
# Author: William Gonzalez
################################################################################

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Source the activation helper if present (sets up modules, venv, PYTHONPATH)
if [ -f "$PROJECT_ROOT/activate_xrd.sh" ]; then
    source "$PROJECT_ROOT/activate_xrd.sh"
elif [ -f "$PROJECT_ROOT/.venv313/bin/activate" ]; then
    source "$PROJECT_ROOT/.venv313/bin/activate"
elif [ -f "$PROJECT_ROOT/.venv/bin/activate" ]; then
    source "$PROJECT_ROOT/.venv/bin/activate"
fi

# Find a working Python interpreter
if command -v python3 &> /dev/null; then
    PYTHON=python3
elif command -v python &> /dev/null; then
    PYTHON=python
else
    echo -e "${RED}Error: No python3 or python found in PATH${NC}"
    exit 1
fi

cd "$PROJECT_ROOT"
$PYTHON -m XRD.tools.recipe_cli "$@"
