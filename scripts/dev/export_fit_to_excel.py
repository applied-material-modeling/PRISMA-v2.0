# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Export one measurement column from a fit data.zarr into an Excel workbook,
one sheet per peak, each sheet a 2-D (frames x azimuths) grid.

Edit the configuration block below, then run:
    python scripts/dev/export_fit_to_excel.py
"""

import json
import os
import re

import numpy as np
import pandas as pd
import zarr

# ═══════════════════════════════════════════════════════════════════════
# Configuration — edit these before running
# ═══════════════════════════════════════════════════════════════════════

# EDIT: directory containing data.zarr + metadata.json (a fit output dir)
DATA_DIR = r"path/to/fit_output_dir"
COLUMN = "area"  # any name from metadata.json → col_idx (e.g. "pos", "fwhm", "d", "strain")
OUTPUT = None  # None → auto: <DATA_DIR>/<basename>_<COLUMN>.xlsx

# ═══════════════════════════════════════════════════════════════════════


_INVALID_SHEET_CHARS = re.compile(r"[:\\/?*\[\]]")


def sanitize_sheet_name(name, used):
    """Make a string safe as an Excel sheet name and unique within `used`."""
    clean = _INVALID_SHEET_CHARS.sub("", name).strip()
    clean = re.sub(r"\s+", " ", clean) or "Sheet"
    clean = clean[:31]
    base = clean
    i = 2
    while clean in used:
        suffix = f"_{i}"
        clean = base[: 31 - len(suffix)] + suffix
        i += 1
    used.add(clean)
    return clean


def main():
    meta_path = os.path.join(DATA_DIR, "metadata.json")
    data_path = os.path.join(DATA_DIR, "data.zarr")
    frames_path = os.path.join(DATA_DIR, "frame_numbers.zarr")
    azimuths_path = os.path.join(DATA_DIR, "azimuth_angles.zarr")

    with open(meta_path) as f:
        metadata = json.load(f)

    col_idx = metadata.get("col_idx", {})
    if COLUMN not in col_idx:
        available = ", ".join(sorted(col_idx.keys()))
        raise ValueError(f"COLUMN '{COLUMN}' not in metadata col_idx. Available: {available}")
    col = int(col_idx[COLUMN])

    active_peaks = metadata.get("params", {}).get("active_peaks", [])

    data = zarr.open(data_path, mode="r")[:]  # (n_peaks, n_frames, n_az, n_cols)
    frames = zarr.open(frames_path, mode="r")[:]  # (n_frames,)
    azimuths = zarr.open(azimuths_path, mode="r")[:]  # (n_az,)

    n_peaks, n_frames, n_az, _ = data.shape
    az_labels = np.round(azimuths, 2)

    out = OUTPUT
    if out is None:
        base = os.path.basename(DATA_DIR.rstrip("/\\"))
        out = os.path.join(DATA_DIR, f"{base}_{COLUMN}.xlsx")

    used_names = set()
    sheet_order = []
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        for i in range(n_peaks):
            info = active_peaks[i] if i < len(active_peaks) else {}
            name = info.get("name", f"Peak{i}")
            miller = info.get("miller_index", "")
            label = f"{name}_{miller}" if miller != "" else name
            sheet = sanitize_sheet_name(label, used_names)
            sheet_order.append(sheet)

            slice2d = data[i, :, :, col]  # (n_frames, n_az)
            df = pd.DataFrame(slice2d, index=frames, columns=az_labels)
            df.index.name = "frame"
            df.to_excel(writer, sheet_name=sheet)

    print(f"Wrote {out}")
    print(f"  column: {COLUMN}  (col_idx={col})")
    print(f"  shape per sheet: {n_frames} frames × {n_az} azimuths")
    print(f"  sheets: {', '.join(sheet_order)}")


if __name__ == "__main__":
    main()
