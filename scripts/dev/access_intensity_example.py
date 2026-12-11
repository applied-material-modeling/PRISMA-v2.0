# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Minimal example: load a raw-intensity zarr produced by the Integration
pipeline and pull values at each reference peak position declared in metadata.

Run from repo root:
    python scripts/dev/access_intensity_example.py
"""

import json
import os

import numpy as np
import zarr

# EDIT: point to your dataset's intensity_data.zarr (output of integration)
ZARR_ROOT = r"path/to/intensity_data.zarr"


def main():
    # ── Load arrays ──
    intensity = zarr.open(os.path.join(ZARR_ROOT, "intensity.zarr"), mode="r")
    two_theta = zarr.open(os.path.join(ZARR_ROOT, "two_theta.zarr"), mode="r")[:]
    azimuths = zarr.open(os.path.join(ZARR_ROOT, "azimuth_angles.zarr"), mode="r")[:]
    frames = zarr.open(os.path.join(ZARR_ROOT, "frame_numbers.zarr"), mode="r")[:]

    with open(os.path.join(ZARR_ROOT, "metadata.json")) as f:
        meta = json.load(f)

    print(f"intensity shape: {intensity.shape} (frames, azimuths, 2theta)  dtype={intensity.dtype}")
    print(f"2theta:    {two_theta[0]:.3f} - {two_theta[-1]:.3f} deg  ({len(two_theta)} pts)")
    print(f"azimuths:  {azimuths[0]:.0f} - {azimuths[-1]:.0f} deg  ({len(azimuths)} bins)")
    print(f"frames:    {frames[0]} - {frames[-1]}  ({len(frames)} frames)")
    print()

    # ── Pull intensity at each reference peak position ──
    ref_peaks = meta["params"]["active_peaks"]
    frame_idx = 1000  # any frame you like

    print(f"Reference peak intensities at frame {frame_idx} (azimuth-averaged):")
    print(f"  {'peak':<22} {'2theta':>8}  {'I_avg':>10}  {'I_max(az)':>10}")
    for peak in ref_peaks:
        label = f"{peak['name']}-{peak['miller_index']}"
        pos = peak["position"]
        i_2theta = int(np.argmin(np.abs(two_theta - pos)))

        # Slice: (n_azimuths,) at this frame and 2θ index
        column = intensity[frame_idx, :, i_2theta]
        print(
            f"  {label:<22} {two_theta[i_2theta]:>8.3f}  "
            f"{np.nanmean(column):>10.1f}  {np.nanmax(column):>10.1f}"
        )

    # ── Pull a full 1D pattern (azimuth-averaged) for one frame ──
    pattern = np.nanmean(intensity[frame_idx, :, :], axis=0)  # (n_2θ,)
    print(
        f"\nAzimuth-averaged pattern at frame {frame_idx}: "
        f"min={pattern.min():.1f}, max={pattern.max():.1f}, len={len(pattern)}"
    )


if __name__ == "__main__":
    main()
