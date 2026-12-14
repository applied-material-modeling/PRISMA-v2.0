# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Automatic Peak Detection CLI
============================
Command-line entry point for the classical peak detector
(:mod:`XRD.core.peak_detection`): read a 1D powder pattern, detect peaks with no
human input, and write them in recipe-ready ``active_peaks`` JSON (the same
{name, miller_index, position, limits} layout ``PeakParams.from_dict`` consumes).

Usage::

    python -m XRD.tools.auto_peaks pattern.csv                 # print active_peaks JSON
    python -m XRD.tools.auto_peaks pattern.xy --out peaks.json # write to file
    python -m XRD.tools.auto_peaks pattern.csv --no-shoulders  # max-precision mode

Input: a two-column file (2-theta, intensity), comma- or whitespace-separated,
``#`` comments allowed.

To auto-detect from a loaded dataset instead, use the Python API directly:
    from XRD.core.peak_detection import detect_peaks_in_dataset
    params.active_peaks = detect_peaks_in_dataset(dataset)
"""

import argparse
import json
import logging
import sys

import numpy as np

from XRD.core.peak_detection import detect_peak_params

logger = logging.getLogger(__name__)


def _read_xy(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read a two-column (2-theta, intensity) file; comma or whitespace separated."""
    for delim in (",", None):
        try:
            arr = np.loadtxt(path, delimiter=delim, comments="#")
        except Exception:
            continue
        if arr.ndim == 2 and arr.shape[1] >= 2:
            return arr[:, 0].astype(float), arr[:, 1].astype(float)
    raise ValueError(f"{path}: could not read two numeric columns (2-theta, intensity)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m XRD.tools.auto_peaks",
        description="Automatically detect powder-diffraction peaks and emit recipe-ready active_peaks JSON.",
    )
    parser.add_argument("pattern", help="two-column (2-theta, intensity) file: .csv/.xy/.txt")
    parser.add_argument("--out", default=None, help="output JSON path (default: print to stdout)")
    parser.add_argument(
        "--snr", type=float, default=3.0, help="detection threshold in noise sigma (default 3.0)"
    )
    parser.add_argument(
        "--no-shoulders",
        action="store_true",
        help="disable shoulder recovery (max precision, fewer peaks)",
    )
    parser.add_argument(
        "--half-window",
        type=float,
        default=0.2,
        help="minimum half-width of each peak's limits, in degrees (default 0.2)",
    )
    args = parser.parse_args(argv)

    two_theta, intensity = _read_xy(args.pattern)
    peaks = detect_peak_params(
        two_theta,
        intensity,
        half_window=args.half_window,
        snr=args.snr,
        shoulders=not args.no_shoulders,
    )
    payload = {
        "active_peaks": [
            {
                "name": p.name,
                "miller_index": p.miller_index,
                "position": p.position,
                "limits": list(p.limits),
            }
            for p in peaks
        ]
    }
    text = json.dumps(payload, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"detected {len(peaks)} peaks -> {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
