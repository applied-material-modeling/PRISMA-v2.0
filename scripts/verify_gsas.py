# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
GSAS-II Verification Script
===========================
Checks if GSAS-II is correctly installed and configured for PRISMA.
"""
import os
import sys


def check_gsas():
    print("Checking GSAS-II Configuration...")
    print("=" * 60)

    # 1. Check Environment Variable
    gsas_dir = os.environ.get("GSAS2DIR")
    print(f"GSAS2DIR env var: {gsas_dir if gsas_dir else 'Not set'}")

    if gsas_dir:
        if os.path.exists(gsas_dir):
            print(f"  [OK] Path exists: {gsas_dir}")
            if gsas_dir not in sys.path:
                print("  [INFO] Adding to sys.path")
                sys.path.insert(0, gsas_dir)
        else:
            print(f"  [FAIL] Path does not exist: {gsas_dir}")

    # 2. Try Import
    try:
        import G2script

        print(f"  [OK] Import successful: G2script ({G2script.__file__})")
        return True
    except ImportError:
        try:
            from GSASII import GSASIIscriptable as G2script

            print("  [OK] Import successful: GSASIIscriptable")
            return True
        except ImportError as e:
            print(f"  [FAIL] Import failed: {e}")
            return False


if __name__ == "__main__":
    success = check_gsas()
    if not success:
        print("\nTo fix this:")
        print("1. Locate your GSAS-II installation (e.g., C:\\GSAS-II)")
        print("2. Set system environment variable GSAS2DIR to that path")
        print("3. Or run: set GSAS2DIR=path/to/gsas && python scripts/verify_gsas.py")
        sys.exit(1)
    else:
        print("\nGSAS-II is ready for PRISMA.")
        sys.exit(0)
