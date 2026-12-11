# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Per-module coverage gate for the PRISMA scientific core.
========================================================
The global ``--cov-fail-under`` can stay green while a single science-critical
module silently regresses (a big well-covered file masks a small collapsing one).
This script enforces a minimum line-coverage floor for each core module, reading
``coverage.json`` (produced by ``pytest --cov-report=json``).

Floors are set a few points below the value each module reached after the M1
"true validation" test wave, so an accidental regression trips CI while normal
churn does not. Modules still awaiting their test wave (pipeline → M2 e2e,
calibration → M3) are intentionally omitted until those tests land.

Usage (run after pytest):
    python tools/check_core_coverage.py
Exit code 0 = all floors satisfied, 1 = a floor was missed or a module is absent.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# module path suffix -> minimum percent_covered
FLOORS: dict[str, int] = {
    "XRD/core/data_structures.py": 80,
    "XRD/core/io.py": 60,
    "XRD/core/processing_utils.py": 65,
    "XRD/core/refinement.py": 70,
    "XRD/processing/recipe_validator.py": 80,
    "XRD/processing/recipes.py": 70,
    "XRD/processing/rolling.py": 80,
    "XRD/processing/sequence_utils.py": 90,
    "XRD/utils/utils.py": 50,
}


def main() -> int:
    cov_path = Path("coverage.json")
    if not cov_path.exists():
        print("ERROR: coverage.json not found — run pytest with --cov-report=json first.")
        return 1

    data = json.loads(cov_path.read_text())
    measured = {p.replace("\\", "/"): v for p, v in data.get("files", {}).items()}

    failures: list[str] = []
    print("Per-module coverage floors (scientific core):")
    for suffix, floor in sorted(FLOORS.items()):
        entry = next((v for p, v in measured.items() if p.endswith(suffix)), None)
        if entry is None:
            failures.append(f"{suffix}: NOT MEASURED (expected in coverage report)")
            print(f"  [MISS] {suffix}: not measured")
            continue
        pct = float(entry["summary"]["percent_covered"])
        ok = pct >= floor
        print(f"  [{'ok ' if ok else 'LOW'}] {suffix}: {pct:.1f}% (floor {floor}%)")
        if not ok:
            failures.append(f"{suffix}: {pct:.1f}% < {floor}% floor")

    if failures:
        print("\nPer-module coverage FAILED:")
        for msg in failures:
            print(f"  - {msg}")
        return 1

    print("\nAll core-module coverage floors satisfied.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
