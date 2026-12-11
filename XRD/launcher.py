# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
PRISMA Unified Launcher
=======================
Package entry point for the PRISMA application, exposed as the ``prisma``
console script.

Launches the unified GUI (Recipe Builder + Data Analyzer tabs) and falls back
to a CLI message for headless environments (e.g. HPC without a display).

This module is intentionally lightweight: GSAS-II path setup happens in
:func:`initialize_gsas_path` before any heavy GUI/GSAS imports are triggered
(those are deferred inside :func:`launch_gui`), which matters for
PyInstaller-bundled executables.
"""

import argparse
import os
import sys


def initialize_gsas_path():
    """Initialize the GSAS-II path from config before any heavy XRD imports.

    Critical for PyInstaller-bundled executables where GSAS-II is installed
    separately and must be added to ``sys.path`` at runtime.

    Returns:
        True if the GSAS path was configured successfully, False otherwise.
    """
    try:
        import json
        from pathlib import Path

        config_path = Path.home() / ".prisma" / "config.json"
        if not config_path.exists():
            # Config doesn't exist yet (first launch) - configured by GUI.
            return False

        with open(config_path) as f:
            config = json.load(f)

        gsas_path = config.get("gsas_path")
        if gsas_path and os.path.exists(gsas_path):
            if gsas_path not in sys.path:
                sys.path.insert(0, gsas_path)
            os.environ["GSAS2DIR"] = gsas_path
            return True
        return False
    except Exception as e:
        # Don't crash if config loading fails - the GUI will handle setup.
        print(f"Warning: Could not initialize GSAS-II path: {e}", file=sys.stderr)
        return False


def is_headless():
    """Return True if running without a usable display (HPC, SSH without X11)."""
    if sys.platform == "win32":
        return False
    if "DISPLAY" not in os.environ:
        return True
    try:
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is None:
            app = QApplication(sys.argv)
        return False
    except Exception:
        return True


def launch_gui():
    """Launch the PRISMA GUI application."""
    from XRD.gui.main_launcher import main

    main()


def launch_cli():
    """Print guidance for headless environments where the GUI can't run."""
    print("=" * 60)
    print("PRISMA - Headless Mode")
    print("=" * 60)
    print("\nRunning in headless environment (no display detected).")
    print("\nAvailable commands:")
    print("  prisma-batch                 - Process recipe batches")
    print("  prisma-batch --help          - Show batch processor help")
    print("\nFor GUI access, use X11 forwarding or run on a system with display.")
    print("=" * 60)


def verify_installation():
    """Run installation verification."""
    try:
        from XRD.tools.verify_installation import main as verify_main

        verify_main()
    except ImportError:
        print("Error: Installation verification module not found.", file=sys.stderr)
        print("Please ensure PRISMA is properly installed.", file=sys.stderr)
        sys.exit(1)


def main():
    """Main entry point with command-line argument parsing."""
    # CRITICAL: Initialize GSAS-II path BEFORE any heavy XRD imports.
    initialize_gsas_path()

    from XRD import __version__

    parser = argparse.ArgumentParser(
        prog="prisma",
        description=(
            "PRISMA - Parallel Refinement and Integration System for " "Multi-Azimuthal Analysis"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s              Launch PRISMA GUI
  %(prog)s --verify     Verify installation
  %(prog)s --version    Show version

For headless operation (HPC), use prisma-batch instead.
        """,
    )
    parser.add_argument("--verify", action="store_true", help="Verify PRISMA installation")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    args = parser.parse_args()

    if args.verify:
        verify_installation()
        return

    if is_headless():
        launch_cli()
    else:
        launch_gui()


if __name__ == "__main__":
    main()
