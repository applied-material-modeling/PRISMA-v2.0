# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""Single-frame, single-azimuth fit debugger.

Runs the same staged refinement that production uses (set_refinements →
add_peak → calc_autobkg → reference warm-start → 4 stages) but on ONE
azimuth of ONE frame, with stage-by-stage snapshots and a matplotlib
overlay so you can see exactly where weak peaks go wrong.

Edit the configuration block below, then run:
    python scripts/dev/debug_single_frame.py

Requires GSAS-II to be initialized (XRD/initialize_gsas_headless.py).
"""

import contextlib
import json
import logging
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import zarr

# ═══════════════════════════════════════════════════════════════════════
# Configuration — edit before running
# ═══════════════════════════════════════════════════════════════════════
RECIPE_PATH = r"path/to/recipe.json"  # EDIT: PRISMA recipe JSON to debug
FRAME_INDEX = 0  # which frame to fit (0-based, post-step indexing)
AZ_INDEX = 0  # which azimuth slice within that frame
REFERENCE_DIR = None  # path to existing dataset directory containing
# reference_data.zarr; None = cold start
PEAK_INDEX = None  # int or None; if set, prints/plots only this peak.
# None = show all peaks.
SAVE_FIG_PATH = None  # path to .png; None = plt.show() interactively
# ═══════════════════════════════════════════════════════════════════════


def _setup_logging():
    """Stream INFO logs to stdout so the per-stage refinement trace
    (refinement.py:_format_peak_params output) is visible."""
    root = logging.getLogger()
    # Drop any pre-existing handlers (PRISMA may have added file handlers)
    for h in list(root.handlers):
        root.removeHandler(h)
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(name)s %(levelname)s | %(message)s"))
    root.addHandler(handler)
    root.setLevel(logging.INFO)


def _load_reference_values(reference_dir):
    """Return reference_peaks dict (pos/area/sigma/gamma arrays) from a saved
    dataset directory, or None if not available."""
    if reference_dir is None:
        return None
    ref_zarr = os.path.join(reference_dir, "reference_data.zarr")
    meta_path = os.path.join(reference_dir, "metadata.json")
    if not os.path.exists(ref_zarr) or not os.path.exists(meta_path):
        print(
            f"[ref] {reference_dir} missing reference_data.zarr or metadata.json — using cold start"
        )
        return None
    with open(meta_path) as f:
        meta = json.load(f)
    cols = meta.get("reference_cols", [])
    arr = zarr.open(ref_zarr, mode="r")[:]  # (peaks, azimuths, n_cols)
    needed = ["pos", "area", "sigma", "gamma"]
    if not all(c in cols for c in needed):
        print(f"[ref] reference_data.zarr cols={cols} missing some of {needed} — using cold start")
        return None
    out = {c: arr[..., cols.index(c)] for c in needed}
    print(f"[ref] loaded reference from {reference_dir} (shape={arr.shape}, cols={cols})")
    return out


def _format_peaks(peak_list):
    """Compact peak summary for console printing."""
    rows = []
    for i, p in enumerate(peak_list):
        rows.append(f"  P{i}: pos={p[0]:7.4f}  area={p[1]:10.2f}  sig={p[2]:9.4f}  gam={p[3]:9.4f}")
    return "\n".join(rows)


def _eval_pseudo_voigt(x, pos, sigma_centidegsq, gamma_centideg, area):
    """Match scripts/peak_profile_heatmap.py:pseudo_voigt — area in GSAS centideg
    units, returns intensity above zero baseline."""
    LN2 = np.log(2)
    H_G = 2.3548 * np.sqrt(max(sigma_centidegsq, 1e-6)) / 100.0
    H_L = max(gamma_centideg, 0.0) / 100.0
    H = (
        H_G**5
        + 2.69269 * H_G**4 * H_L
        + 2.42843 * H_G**3 * H_L**2
        + 4.47163 * H_G**2 * H_L**3
        + 0.07842 * H_G * H_L**4
        + H_L**5
    ) ** 0.2
    H = max(H, 1e-6)
    r = H_L / H
    eta = np.clip(1.36603 * r - 0.47719 * r**2 + 0.11116 * r**3, 0, 1)
    dx = x - pos
    G = (2.0 / H) * np.sqrt(LN2 / np.pi) * np.exp(-4.0 * LN2 * (dx / H) ** 2)
    L = (2.0 / (np.pi * H)) / (1.0 + 4.0 * (dx / H) ** 2)
    return (area / 100.0) * (eta * L + (1.0 - eta) * G)


def _evaluate_chebyshev_background(coeffs, two_theta, limits):
    """Evaluate GSAS-II's chebyschev-1 background on a 2θ grid.

    Mirrors GSASIIpwd.getBackground() lines 1015-1017:
        xpos = -1. + 2.*(xdata - xdata[0])/dt   where dt = xdata[-1] - xdata[0]
        ybi  = coeff[i] * cos(i * arccos(xpos))

    The basis cos(i*arccos(x)) is T_i(x) (Chebyshev polynomial of the first
    kind), so summing matches np.polynomial.chebyshev.chebval. GSAS-II
    normalizes over the *limits-clipped data extent*, so we do the same:
    select the in-limits slice and use its span.
    """
    lo, hi = limits
    if not coeffs:
        return np.zeros_like(two_theta)
    in_limits = (two_theta >= lo) & (two_theta <= hi)
    if not in_limits.any():
        return np.zeros_like(two_theta)
    tt_lo = float(two_theta[in_limits].min())
    tt_hi = float(two_theta[in_limits].max())
    span = tt_hi - tt_lo
    if span <= 0:
        return np.zeros_like(two_theta)
    u = -1.0 + 2.0 * (two_theta - tt_lo) / span
    # u goes outside [-1, 1] outside the limits; clip so np.cos(i*arccos(u))
    # stays well-defined for the visual.
    return np.polynomial.chebyshev.chebval(np.clip(u, -1.0, 1.0), list(coeffs))


def main():
    _setup_logging()

    # ── Imports that depend on GSAS-II being initialized ──
    from XRD.core.data_structures import group_peaks_by_overlap
    from XRD.core.gsas.integration import _do_integration
    from XRD.core.gsas.project import G2script, _setup_worker_environment, initialize_project
    from XRD.core.image_loader import ImageLoader
    from XRD.core.processing_utils import prepare_frame_file
    from XRD.core.refinement import (
        _set_gsas_controls,
        _write_peak_values,
        perform_accurate_refinement,
    )
    from XRD.processing.recipes import create_gsas_params_from_recipe, load_recipe_from_file

    _setup_worker_environment(G2script)
    G2script.SetPrintLevel("none")

    # ── Load recipe + frames ──
    recipe = load_recipe_from_file(RECIPE_PATH)
    params = create_gsas_params_from_recipe(recipe)
    print("\n=== Recipe ===")
    print(f"  sample={params.sample}  stage={params.stage.name}  setting={params.setting}")
    print(f"  limits={params.limits}  spacing={params.spacing}  azimuths={params.azimuths}")
    print(
        f"  active_peaks: {[(p.name, p.miller_index, p.position, p.limits) for p in params.active_peaks]}"
    )

    frames = ImageLoader.discover_frames(
        directory=params.images_path,
        start_frame=params.frames[0],
        end_frame=params.frames[1],
        step=params.step,
    )
    if len(frames) <= FRAME_INDEX:
        raise IndexError(f"FRAME_INDEX={FRAME_INDEX} but only {len(frames)} frames discovered")
    frame_info = frames[FRAME_INDEX]
    print(f"\n=== Frame {FRAME_INDEX} ===")
    print(f"  file: {frame_info.file_path}")
    print(
        f"  multiframe: {frame_info.is_multiframe}  file_frame_index: {frame_info.file_frame_index}"
    )

    # ── Optional reference warm-start ──
    reference_peaks = _load_reference_values(REFERENCE_DIR)

    # ── Integrate the frame ──
    actual_file, temp_file = prepare_frame_file(frame_info, FRAME_INDEX, frame_info.file_path)
    project = G2script.G2Project(newgpx=f"/tmp/prisma_debug_{os.getpid()}.gpx")
    image = initialize_project(project, params, actual_file)
    histograms = _do_integration(image, FRAME_INDEX)
    if temp_file and os.path.exists(temp_file):
        with contextlib.suppress(Exception):
            os.remove(temp_file)

    if len(histograms) <= AZ_INDEX:
        raise IndexError(f"AZ_INDEX={AZ_INDEX} but only {len(histograms)} azimuths integrated")
    hist_item = histograms[AZ_INDEX]
    print(f"\n=== Azimuth {AZ_INDEX} ({len(histograms)} total) ===")

    # ── Set up the histogram exactly as _fit_single_histogram does ──
    # We re-implement here (rather than calling _fit_single_histogram) so we
    # can snapshot intermediate PeakList state between stages.
    fit_project = G2script.G2Project(newgpx=f"/tmp/prisma_debug_fit_{os.getpid()}.gpx")
    fit_project.data[hist_item["hist_name"]] = hist_item["hist_data"]
    histo = fit_project.histogram(hist_item["hist_name"])

    histo.set_refinements(
        {
            "Limits": params.limits,
            "Background": {"no. coeffs": 6, "type": "chebyschev-1", "refine": True},
        }
    )

    active_peaks = params.get_active_peak_positions()
    for peak in active_peaks:
        histo.add_peak(1, ttheta=peak)

    try:
        histo.calc_autobkg(opt=1)
    except Exception:
        histo.calc_autobkg(1, 9)

    # Warm-start: write reference values into PeakList (mirror fitting.py:88-116)
    if reference_peaks is not None:
        new_peak_list = list(histo.PeakList)
        for peak_index in range(len(active_peaks)):
            if peak_index >= len(new_peak_list):
                continue
            try:
                ref_pos = float(reference_peaks["pos"][peak_index, AZ_INDEX])
                ref_area = float(reference_peaks["area"][peak_index, AZ_INDEX])
                ref_sigma = float(reference_peaks["sigma"][peak_index, AZ_INDEX])
                ref_gamma = float(reference_peaks["gamma"][peak_index, AZ_INDEX])
            except IndexError:
                continue
            if not all(np.isfinite([ref_pos, ref_area, ref_sigma, ref_gamma])):
                continue
            if ref_area <= 0 or ref_sigma < 0 or ref_gamma < 0:
                continue
            new_peak_list[peak_index] = [ref_pos, ref_area, ref_sigma, ref_gamma]
        _write_peak_values(histo, new_peak_list)
        print("\n=== Initial peaks (after reference warm-start) ===")
    else:
        print("\n=== Initial peaks (cold start) ===")
    print(_format_peaks(list(histo.PeakList)))

    # Snapshot initial state
    snapshots = [("initial", [list(p) for p in histo.PeakList])]

    # ── Per-stage refinement with snapshots ──
    peak_groups = group_peaks_by_overlap(
        params.active_peaks,
        reference_peaks=reference_peaks,
        isolate=getattr(params, "isolate_peaks", False),
    )

    print(f"\n=== Peak groups: {peak_groups} ===")

    print("\n=== Stage 1: area only ===")
    _set_gsas_controls(histo, min_dM_M=0.1)
    perform_accurate_refinement(
        histo,
        params,
        1,
        5,
        ref_sequence=[{"area": True, "pos": False, "sig": False, "gam": False}],
        peak_groups=peak_groups,
        thresholds={"area": 0.01},
    )
    snapshots.append(("stage1_area", [list(p) for p in histo.PeakList]))

    print("\n=== Stage 2: position only ===")
    _set_gsas_controls(histo, min_dM_M=0.01)
    perform_accurate_refinement(
        histo,
        params,
        1,
        5,
        ref_sequence=[{"area": False, "pos": True, "sig": False, "gam": False}],
        peak_groups=peak_groups,
        thresholds={"pos": 0.001},
    )
    snapshots.append(("stage2_pos", [list(p) for p in histo.PeakList]))

    print("\n=== Stage 3: sigma/gamma (per-peak isolated) ===")
    shape_groups = [[i] for i in range(len(list(histo.PeakList)))]
    _set_gsas_controls(histo, min_dM_M=0.01, deriv_type="Hessian SVD")
    perform_accurate_refinement(
        histo,
        params,
        1,
        5,
        ref_sequence=[
            {"area": False, "pos": False, "sig": True, "gam": False},
            {"area": False, "pos": False, "sig": False, "gam": True},
            {"area": False, "pos": False, "sig": True, "gam": True},
        ],
        peak_groups=shape_groups,
        thresholds={"sig": 0.01, "gam": 0.01},
    )
    snapshots.append(("stage3_shape", [list(p) for p in histo.PeakList]))

    print("\n=== Stage 4: full ===")
    _set_gsas_controls(histo, min_dM_M=0.001)
    rvals_4 = perform_accurate_refinement(
        histo,
        params,
        1,
        5,
        ref_sequence=[{"area": True, "pos": True, "sig": True, "gam": True}],
        peak_groups=peak_groups,
        thresholds={"pos": 0.0005, "area": 0.005, "sig": 0.005, "gam": 0.005},
    )
    snapshots.append(("stage4_full", [list(p) for p in histo.PeakList]))

    # ── Final report ──
    print("\n=== Final r-factors (stage 4) ===")
    if isinstance(rvals_4, dict):
        print(f"  Rwp = {rvals_4.get('Rwp', float('nan')):.3f}%")
        print(f"  GOF (reduced χ²) = {rvals_4.get('GOF', float('nan')):.3f}")
    else:
        print("  No rvals captured (refine_peaks returned None or non-dict)")

    print("\n=== Final peaks ===")
    print(_format_peaks(list(histo.PeakList)))

    bkg_coeffs = list(histo.data["Background"][0][3:])
    print(f"\n=== Final Chebyshev-1 background coefficients ({len(bkg_coeffs)}): ===")
    for i, c in enumerate(bkg_coeffs):
        print(f"  c{i} = {c:.4g}")

    # ── Plot ──
    two_theta = np.array(histo.getdata("X"))
    yobs = np.array(histo.getdata("Yobs"))
    bkg_curve = _evaluate_chebyshev_background(bkg_coeffs, two_theta, params.limits)

    fig, (ax_full, ax_zoom) = plt.subplots(2, 1, figsize=(11, 8), sharex=False)

    # Top: full integration window
    ax_full.scatter(two_theta, yobs, s=3, color="#333", label="Raw", zorder=3)
    ax_full.plot(
        two_theta,
        bkg_curve,
        color="#888",
        lw=1.0,
        ls="--",
        label=f"Cheb bkg ({len(bkg_coeffs)} coef)",
    )

    # Sum of all peaks at each stage, plus initial
    stage_colors = {
        "initial": "#1f77b4",
        "stage1_area": "#2ca02c",
        "stage2_pos": "#ff7f0e",
        "stage3_shape": "#9467bd",
        "stage4_full": "#d62728",
    }
    for label, peaks in snapshots:
        total = np.zeros_like(two_theta)
        for i, p in enumerate(peaks):
            if PEAK_INDEX is not None and i != PEAK_INDEX:
                continue
            total += _eval_pseudo_voigt(two_theta, p[0], p[2], p[3], p[1])
        ax_full.plot(
            two_theta,
            total + bkg_curve,
            color=stage_colors.get(label, "k"),
            lw=1.2,
            alpha=0.85,
            label=label,
        )
    ax_full.set_xlabel("2θ (°)")
    ax_full.set_ylabel("Intensity")
    ax_full.set_title(f"Full window — frame {FRAME_INDEX} az {AZ_INDEX}")
    ax_full.legend(fontsize=8, loc="best")

    # Bottom: zoom on the focused peak's limits (or first peak if PEAK_INDEX=None)
    focus_idx = PEAK_INDEX if PEAK_INDEX is not None else 0
    if focus_idx < len(params.active_peaks):
        focus_peak = params.active_peaks[focus_idx]
        lo, hi = focus_peak.limits
        zmask = (two_theta >= lo) & (two_theta <= hi)
        tt_z = two_theta[zmask]
        yobs_z = yobs[zmask]
        bkg_z = bkg_curve[zmask]
        ax_zoom.scatter(tt_z, yobs_z, s=6, color="#333", label="Raw", zorder=3)
        ax_zoom.plot(tt_z, bkg_z, color="#888", lw=1.0, ls="--", label="Cheb bkg")
        for label, peaks in snapshots:
            total = np.zeros_like(tt_z)
            p = peaks[focus_idx]
            total += _eval_pseudo_voigt(tt_z, p[0], p[2], p[3], p[1])
            ax_zoom.plot(
                tt_z,
                total + bkg_z,
                color=stage_colors.get(label, "k"),
                lw=1.5,
                alpha=0.85,
                label=label,
            )
        ax_zoom.set_xlabel("2θ (°)")
        ax_zoom.set_ylabel("Intensity")
        ax_zoom.set_title(
            f"Zoom — peak {focus_idx} ({focus_peak.name} {focus_peak.miller_index}) limits {focus_peak.limits}"
        )
        ax_zoom.legend(fontsize=8, loc="best")

    plt.tight_layout()
    if SAVE_FIG_PATH:
        fig.savefig(SAVE_FIG_PATH, dpi=120)
        print(f"\nSaved figure to {SAVE_FIG_PATH}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
