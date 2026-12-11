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
PRISMA Unified Launcher (development convenience)
=================================================
Thin wrapper around the packaged entry point so the app can be started from a
source checkout with ``python run_prisma.py``. The installed ``prisma`` console
script invokes :func:`XRD.launcher.main` directly.

Usage:
    python run_prisma.py              # Launch GUI (or CLI if headless)
    python run_prisma.py --help       # Show help
    python run_prisma.py --verify     # Verify installation

Frozen-exe note:
    This module is the PyInstaller entry point (see installer/PRISMA.spec), so it is
    also what gets re-executed when the bundled ``PRISMA.exe`` spawns
    ``ProcessPoolExecutor`` workers or is launched in batch mode. Two things MUST
    happen before any GUI import:
      1. ``multiprocessing.freeze_support()`` — otherwise every spawned worker would
         re-launch the GUI instead of running its task.
      2. The hidden ``--run-batch`` sub-command dispatch — the Process tab's local
         backend launches the batch processor via ``PRISMA.exe --run-batch …``
         because in the frozen app ``sys.executable`` is the exe, not python, and
         ``run_batch_processor.py`` is not bundled.
"""

import multiprocessing
import sys


def _dispatch() -> None:
    """Route the process to the GUI, or to the batch processor in ``--run-batch`` mode."""
    # Batch sub-command: the frozen Process-tab backend re-execs the exe as
    # ``PRISMA.exe --run-batch --recipe-list … --home … --workers N``. Strip the
    # sentinel and hand the rest to the batch CLI (its argparse reads sys.argv[1:]).
    if len(sys.argv) > 1 and sys.argv[1] == "--run-batch":
        from XRD.processing.batch_processor import main as batch_main

        del sys.argv[1]
        batch_main()
        return

    from XRD.launcher import main

    main()


if __name__ == "__main__":
    # MUST be first: in the frozen exe, ProcessPoolExecutor workers re-launch this
    # program; freeze_support() runs the worker and exits instead of falling through
    # to the GUI. No-op in the parent process and in source runs.
    multiprocessing.freeze_support()
    _dispatch()
