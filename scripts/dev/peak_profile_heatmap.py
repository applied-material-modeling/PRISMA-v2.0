# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Peak Profile Heatmap — side-by-side comparison with fitted peak overlay.

Two columns, each with a heatmap (2θ × frame, color = intensity) on top
and a hover-linked 1D profile below. Fitted peak shapes (pseudo-Voigt)
are overlaid on the profile using sigma, gamma, pos, area from the fit.
Synced zoom and dynamic colorbar rescaling.

Edit the configuration block below, then run:
    python scripts/dev/peak_profile_heatmap.py
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import zarr
from matplotlib.colors import LogNorm
from matplotlib.gridspec import GridSpec

# ═══════════════════════════════════════════════════════════════════════
# Configuration — edit these before running
# ═══════════════════════════════════════════════════════════════════════

# Panel 1 — first dataset (e.g. before)
# EDIT: paths to the integration zarr and matching fit-output directory
INT_DIR_1 = r"path/to/dataset1/intensity_data.zarr"
FIT_DIR_1 = r"path/to/dataset1/fit_output_dir"
NAME_1 = "Dataset1"

# Panel 2 — second dataset (e.g. after) for side-by-side comparison
INT_DIR_2 = r"path/to/dataset2/intensity_data.zarr"
FIT_DIR_2 = r"path/to/dataset2/fit_output_dir"
NAME_2 = "Dataset2"

# 2θ window for both panels (None = full range)
TWO_THETA_MIN = None
TWO_THETA_MAX = None

FRAME_MIN = None  # None = first frame
FRAME_MAX = None  # None = last frame
FRAME_SHIFT = -27  # shift panel 2's frames on the y-axis (positive = up)
AZIMUTH_IDX = "avg"  # "avg" for azimuth-averaged, or integer index
COLORMAP = "viridis"
LOG_SCALE = True

# When True, and FIT_DIR shows rolling_window>0 in its metadata, source the
# heatmap/profile intensities from FIT_DIR/intensity_avg.zarr (= rolled,
# matches what the fits actually saw) instead of INT_DIR (= raw integration).
# Set False to compare un-rolled raw against the fit overlay.
USE_ROLLED = True
# ═══════════════════════════════════════════════════════════════════════


def pseudo_voigt(x, pos, sigma_centidegsq, gamma_centideg, area):
    """Reconstruct a pseudo-Voigt peak in raw histogram intensity units.

    GSAS-II stores:
      sigma = Gaussian variance in centideg²
      gamma = Lorentzian FWHM in centidegrees
      area  = scale factor for a peak shape that integrates to 1.0 over
              centidegrees (see GSASIIpwd.getFCJVoigt3 / getPeakProfile,
              where yc = intens * Df with sum(100*Df*dx_deg) ≈ 1).

    The area-normalized Gaussian/Lorentzian below integrate to 1.0 over
    DEGREES, so we divide area by 100 to honor GSAS-II's centideg
    integration convention. The returned values are then directly
    comparable to raw histogram counts above background.
    """
    LN2 = np.log(2)

    # FWHM in degrees
    H_G = 2.3548 * np.sqrt(max(sigma_centidegsq, 1e-6)) / 100.0  # Gaussian FWHM
    H_L = max(gamma_centideg, 0.0) / 100.0  # Lorentzian FWHM

    # Total FWHM via TCH 5th-order polynomial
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

    # Divide area by 100: GSAS-II area integrates over centideg, but
    # G and L above integrate over deg.
    return (area / 100.0) * (eta * L + (1.0 - eta) * G)


def load_intensity_data(data_dir, azimuth_idx):
    """Load intensity and 2θ arrays from zarr files in dataset directory."""
    two_theta_path = os.path.join(data_dir, "two_theta.zarr")
    plotting_intensity = os.path.join(data_dir, "intensity.zarr")
    avg_path = os.path.join(data_dir, "intensity_avg.zarr")
    full_path = os.path.join(data_dir, "intensity_full.zarr")

    if not os.path.exists(two_theta_path):
        raise FileNotFoundError(f"two_theta.zarr not found in {data_dir}")

    two_theta = zarr.open(two_theta_path, mode="r")[:]

    if os.path.exists(plotting_intensity):
        full = zarr.open(plotting_intensity, mode="r")[:]
        if full.ndim == 3:
            if azimuth_idx == "avg":
                intensity = np.nanmean(full, axis=1)
            else:
                intensity = full[:, int(azimuth_idx), :]
        else:
            intensity = full
        return two_theta, intensity

    if azimuth_idx == "avg":
        if not os.path.exists(avg_path):
            raise FileNotFoundError(
                f"No intensity data found in {data_dir}. "
                "Expected intensity.zarr, intensity_avg.zarr, or intensity_full.zarr."
            )
        intensity = zarr.open(avg_path, mode="r")[:]
    else:
        if not os.path.exists(full_path):
            raise FileNotFoundError(
                f"intensity_full.zarr not found in {data_dir}. "
                'Set AZIMUTH_IDX = "avg" to use intensity_avg.zarr instead.'
            )
        full = zarr.open(full_path, mode="r")
        intensity = full[:, int(azimuth_idx), :]

    return two_theta, intensity


def slice_data(two_theta, intensity, tt_min, tt_max, f_min, f_max):
    """Slice intensity array to the requested 2θ and frame ranges."""
    mask = np.ones(len(two_theta), dtype=bool)
    if tt_min is not None:
        mask &= two_theta >= tt_min
    if tt_max is not None:
        mask &= two_theta <= tt_max
    two_theta = two_theta[mask]
    intensity = intensity[:, mask]

    f_start = f_min if f_min is not None else 0
    f_end = f_max if f_max is not None else intensity.shape[0]
    intensity = intensity[f_start:f_end]

    return two_theta, intensity, f_start


def rolling_annotation(fit_dir):
    """Return a short ' (rolled ±N mean|sum)' suffix if fit_dir used rolling, else ''."""
    if not fit_dir:
        return ""
    meta_path = os.path.join(fit_dir, "metadata.json")
    if not os.path.exists(meta_path):
        return ""
    try:
        with open(meta_path) as f:
            metadata = json.load(f)
    except (OSError, json.JSONDecodeError):
        return ""
    params = metadata.get("params", {})
    win = int(params.get("rolling_window", 0) or 0)
    if win <= 0:
        return ""
    mode = params.get("rolling_mode", "mean")
    return f" (rolled ±{win} {mode})"


def resolve_intensity_dir(int_dir, fit_dir):
    """Pick where to load intensity data from.

    The fit pipeline applies rolling-window smoothing to Yobs between
    integration and fitting (see XRD/processing/rolling.py). After that, it
    saves intensity_avg.zarr (and intensity_full.zarr) inside FIT_DIR — so
    those files contain the *rolled* intensity that the fits actually saw.
    INT_DIR (the standalone integrate_images output) always contains the
    un-rolled raw intensity.

    When USE_ROLLED is True and FIT_DIR's metadata reports a non-zero
    rolling_window, prefer FIT_DIR. Otherwise fall back to INT_DIR. Returns
    (data_dir, source_label) where source_label is one of 'rolled' or 'raw'.
    """
    if USE_ROLLED and fit_dir:
        meta_path = os.path.join(fit_dir, "metadata.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path) as f:
                    md = json.load(f)
                window = int(md.get("params", {}).get("rolling_window", 0) or 0)
                avg_path = os.path.join(fit_dir, "intensity_avg.zarr")
                full_path = os.path.join(fit_dir, "intensity_full.zarr")
                has_intensity = os.path.exists(avg_path) or os.path.exists(full_path)
                if window > 0 and has_intensity:
                    return fit_dir, "rolled"
            except (OSError, json.JSONDecodeError):
                pass
    return int_dir, "raw"


def load_fit_data(fit_dir):
    """Load fitted peak parameters from a dataset directory.

    Returns list of dicts with per-frame averages of pos, sigma, gamma, area.
    """
    meta_path = os.path.join(fit_dir, "metadata.json")
    data_path = os.path.join(fit_dir, "data.zarr")

    if not os.path.exists(meta_path) or not os.path.exists(data_path):
        print(f"Warning: fitted dataset not found at {fit_dir}, skipping overlay")
        return [], {}

    with open(meta_path) as f:
        metadata = json.load(f)

    col_idx = metadata.get("col_idx", {})
    needed = {"pos", "sigma", "gamma", "area"}
    missing = needed - set(col_idx.keys())
    if missing:
        print(f"Warning: missing columns {missing} in fitted dataset, skipping overlay")
        return [], {}

    active_peaks = metadata.get("params", {}).get("active_peaks", [])
    data = zarr.open(data_path, mode="r")[:]  # (n_peaks, n_frames, n_azimuths, n_measurements)

    # If the dataset has a 'fit_ok' column, use it to mask broken fits
    # automatically. Datasets predating C2 won't have it; in that case avg_col
    # falls back to nanmean over the raw column (old behavior).
    fit_ok_col = col_idx.get("fit_ok")
    # Optional per-peak ESDs and joint goodness-of-fit (added in C4 plumbing).
    # All defensive — old datasets lack these columns.
    area_esd_col = col_idx.get("area_esd")
    wR_col = col_idx.get("wR")
    chi2_col = col_idx.get("chi2")

    peaks = []
    for i, peak_info in enumerate(active_peaks):
        if i >= data.shape[0]:
            break

        def avg_col(name, peak_idx=i, mask_with_fit_ok=True):
            # NaN = missing/failed fit; 0 = converged-to-zero (algorithmic
            # collapse). When fit_ok is available, also mask any (frame, az)
            # whose fit_ok != 1.0 so plotted curves only reflect trustworthy
            # fits — broken cells become gaps. Old datasets without fit_ok
            # behave as before.
            col = data[peak_idx, :, :, int(col_idx[name])]  # (n_frames, n_azimuths)
            if mask_with_fit_ok and fit_ok_col is not None:
                ok = data[peak_idx, :, :, fit_ok_col]
                # ok==1.0 → keep; otherwise NaN-out for this peak's plot
                col = np.where(ok == 1.0, col, np.nan)
            return np.nanmean(col, axis=1)  # (n_frames,)

        peak_dict = {
            "name": peak_info.get("name", f"Peak {i}"),
            "miller": peak_info.get("miller_index", ""),
            "limits": peak_info.get("limits", []),
            "pos": avg_col("pos"),
            "sigma": avg_col("sigma"),
            "gamma": avg_col("gamma"),
            "area": avg_col("area"),
        }
        # Per-peak ESDs and fit_ok for the hover annotation. Don't apply the
        # fit_ok mask to ESDs/fit_ok itself — we want raw per-frame values
        # (especially area_esd which is the SIGNAL that fit_ok=0 was set).
        if area_esd_col is not None:
            peak_dict["area_esd"] = np.nanmean(data[i, :, :, area_esd_col], axis=1)
        if fit_ok_col is not None:
            # 'fit_ok' is per-(peak, frame, az). For the title we just want a
            # single per-frame summary — take the per-frame mean and check for
            # any "broken" (non-1.0) cells.
            ok_arr = data[i, :, :, fit_ok_col]
            peak_dict["fit_ok"] = np.nanmean(ok_arr, axis=1)
        peaks.append(peak_dict)

    # Joint per-histogram metrics (wR/chi²) — same value across all peaks at
    # a given (frame, az). Read from peak 0; mean across azimuths.
    joint = {}
    if wR_col is not None and data.shape[0] > 0:
        joint["wR"] = np.nanmean(data[0, :, :, wR_col], axis=1)
    if chi2_col is not None and data.shape[0] > 0:
        joint["chi2"] = np.nanmean(data[0, :, :, chi2_col], axis=1)

    return peaks, joint


def visible_range(ax, two_theta, intensity, frame_offset, log_scale):
    """Return (vmin, vmax) over the currently visible window, or (None, None)."""
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()

    tt_mask = (two_theta >= xlim[0]) & (two_theta <= xlim[1])
    f_lo = max(0, int(ylim[0]) - frame_offset)
    f_hi = min(intensity.shape[0], int(ylim[1]) - frame_offset + 1)

    if f_lo >= f_hi or not tt_mask.any():
        return None, None

    visible = intensity[f_lo:f_hi][:, tt_mask]
    if visible.size == 0:
        return None, None

    vmin = np.nanmin(visible)
    vmax = np.nanmax(visible)
    if log_scale:
        vmin = max(vmin, 1e-1)
    return vmin, vmax


# Colors for fitted peak overlay lines
FIT_COLORS = ["#ff4444", "#44ff44", "#ffaa00", "#ff44ff", "#44ffff", "#ffff44"]


def main():
    # ── Load data ──
    datasets = []
    # Single-panel mode: comment out one of the tuples below.
    panel_inputs = [
        (INT_DIR_1, FIT_DIR_1, NAME_1, 0),
        (INT_DIR_2, FIT_DIR_2, NAME_2, FRAME_SHIFT),
    ]
    for int_dir, fit_dir, name, shift in panel_inputs:
        src_dir, src_label = resolve_intensity_dir(int_dir, fit_dir)
        if src_dir is None:
            continue
        two_theta, intensity = load_intensity_data(src_dir, AZIMUTH_IDX)
        two_theta, intensity, frame_offset = slice_data(
            two_theta, intensity, TWO_THETA_MIN, TWO_THETA_MAX, FRAME_MIN, FRAME_MAX
        )
        if fit_dir:
            fit_peaks, joint_metrics = load_fit_data(fit_dir)
        else:
            fit_peaks, joint_metrics = [], {}
        # Title gets the rolling annotation only when we're actually showing rolled
        # data — so 'raw' stays clean even if FIT_DIR has a rolling window.
        title_suffix = rolling_annotation(fit_dir) if src_label == "rolled" else ""
        datasets.append(
            {
                "two_theta": two_theta,
                "intensity": intensity,
                "frame_offset": frame_offset,
                "display_offset": frame_offset + shift,
                "fit_peaks": fit_peaks,
                "joint_metrics": joint_metrics,  # {'wR': arr, 'chi2': arr} keyed per frame
                "name": name + title_suffix,
                "intensity_source": src_label,
            }
        )

    n_cols = len(datasets)
    for ds in datasets:
        n_f, n_p = ds["intensity"].shape
        print(
            f"[{ds['name']}] {n_f} frames × {n_p} 2θ pts, "
            f"2θ {ds['two_theta'][0]:.3f}–{ds['two_theta'][-1]:.3f}°, "
            f"frames {ds['frame_offset']}–{ds['frame_offset'] + n_f - 1}, "
            f"source={ds['intensity_source']}"
        )

    # ── Build figure ──
    fig = plt.figure(figsize=(7 * n_cols, 7))
    gs = GridSpec(2, n_cols, height_ratios=[3, 1], hspace=0.08, wspace=0.25)

    # Shared color scale: union of all panels' ranges (= largest range).
    shared_vmin = np.nanmin([np.nanmin(ds["intensity"]) for ds in datasets])
    shared_vmax = np.nanmax([np.nanmax(ds["intensity"]) for ds in datasets])
    if LOG_SCALE:
        shared_vmin = max(
            min(np.nanmin(ds["intensity"][ds["intensity"] > 0]) for ds in datasets),
            1e-1,
        )

    panels = []

    for col, ds in enumerate(datasets):
        tt = ds["two_theta"]
        inten = ds["intensity"]
        fo = ds["frame_offset"]
        do = ds["display_offset"]
        n_frames = inten.shape[0]
        frames = np.arange(do, do + n_frames)

        # Share both X and Y with first heatmap for synced zoom
        share_x = panels[0]["ax_heat"] if col > 0 else None
        share_y = panels[0]["ax_heat"] if col > 0 else None
        ax_heat = fig.add_subplot(gs[0, col], sharex=share_x, sharey=share_y)
        ax_prof = fig.add_subplot(gs[1, col], sharex=ax_heat)

        # Heatmap — shared color scale across panels
        norm = LogNorm(vmin=shared_vmin, vmax=shared_vmax) if LOG_SCALE else None
        im = ax_heat.pcolormesh(
            tt,
            frames,
            inten,
            cmap=COLORMAP,
            norm=norm,
            vmin=None if LOG_SCALE else shared_vmin,
            vmax=None if LOG_SCALE else shared_vmax,
            shading="auto",
        )
        ax_heat.set_title(ds["name"])
        if col == 0:
            ax_heat.set_ylabel("Frame")
        cb = fig.colorbar(im, ax=ax_heat, label="Intensity", pad=0.02)

        # Fit position overlay on heatmap
        for i, peak in enumerate(ds["fit_peaks"]):
            pos = peak["pos"]
            pos_sliced = pos[fo : fo + n_frames]
            if len(pos_sliced) != n_frames:
                pos_sliced = pos[:n_frames]
            color = FIT_COLORS[i % len(FIT_COLORS)]
            ax_heat.plot(pos_sliced, frames, color=color, lw=1.2, alpha=0.9, label=peak["name"])
        if ds["fit_peaks"]:
            ax_heat.legend(loc="upper right", fontsize=8)

        # Profile subplot — raw intensity as scatter points
        line_prof = ax_prof.scatter(tt, inten[0], s=4, color="#333", zorder=2, label="Raw")
        ax_prof.set_xlabel("2θ (°)")
        if col == 0:
            ax_prof.set_ylabel("Intensity")
        ax_prof.set_xlim(tt[0], tt[-1])
        prof_title = ax_prof.set_title(f"Frame {do}", fontsize=10)

        # Pre-create fitted peak profile lines (one per peak, initially empty)
        fit_prof_lines = []
        for i, peak in enumerate(ds["fit_peaks"]):
            color = FIT_COLORS[i % len(FIT_COLORS)]
            (fit_line,) = ax_prof.plot([], [], color=color, lw=1.5, alpha=0.85, label=peak["name"])
            fit_prof_lines.append(fit_line)
        if fit_prof_lines:
            ax_prof.legend(loc="upper right", fontsize=7)

        # Horizontal indicator
        hline = ax_heat.axhline(do, color="cyan", lw=0.8, ls="--", alpha=0.7)

        panels.append(
            {
                "ax_heat": ax_heat,
                "ax_prof": ax_prof,
                "im": im,
                "cb": cb,
                "line_prof": line_prof,
                "fit_prof_lines": fit_prof_lines,
                "prof_title": prof_title,
                "hline": hline,
                "two_theta": tt,
                "intensity": inten,
                "frame_offset": fo,
                "display_offset": do,
                "fit_peaks": ds["fit_peaks"],
                "joint_metrics": ds.get("joint_metrics", {}),
            }
        )

    # ── Light styling ──
    fig.patch.set_facecolor("white")
    for p in panels:
        for ax in (p["ax_heat"], p["ax_prof"]):
            ax.set_facecolor("white")
            ax.tick_params(colors="black")
            ax.xaxis.label.set_color("black")
            ax.yaxis.label.set_color("black")
            ax.title.set_color("black")
            for spine in ax.spines.values():
                spine.set_color("#ccc")

    # ── Hover callback — updates both panels with raw + fitted profiles ──
    def on_move(event):
        hovered = None
        for p in panels:
            if event.inaxes is p["ax_heat"]:
                hovered = p
                break
        if hovered is None:
            return

        frame_y = int(round(event.ydata))

        # Collect each panel's (ymin, ymax) so we can union them at the end
        # and apply a shared Y scale across profile subplots.
        panel_yranges = []

        for p in panels:
            do = p["display_offset"]
            idx = frame_y - do
            n_f = p["intensity"].shape[0]
            if idx < 0 or idx >= n_f:
                continue

            # Update raw intensity profile (scatter)
            row = p["intensity"][idx]
            p["line_prof"].set_offsets(np.column_stack([p["two_theta"], row]))

            # Build title: frame number + joint goodness-of-fit (if available)
            # + per-peak SNR/fit_ok summary for any peak that's flagged broken.
            # Joint metrics are per-histogram (same for all peaks in this frame).
            title_parts = [f"Frame {frame_y}"]
            jm = p.get("joint_metrics", {})
            wR_arr = jm.get("wR")
            chi2_arr = jm.get("chi2")
            f_idx_for_metrics = idx  # joint metrics are indexed by raw frame_idx
            if (
                wR_arr is not None
                and f_idx_for_metrics < len(wR_arr)
                and not np.isnan(wR_arr[f_idx_for_metrics])
            ):
                title_parts.append(f"wR={wR_arr[f_idx_for_metrics]:.1f}%")
            if (
                chi2_arr is not None
                and f_idx_for_metrics < len(chi2_arr)
                and not np.isnan(chi2_arr[f_idx_for_metrics])
            ):
                title_parts.append(f"χ²={chi2_arr[f_idx_for_metrics]:.2f}")

            # Per-peak SNR (area / area_esd) — list any peak whose fit_ok==0
            # OR (when fit_ok absent) whose SNR is below 3.
            broken = []
            for peak in p["fit_peaks"]:
                name = peak.get("miller", "") or peak.get("name", "?")
                area_arr = peak.get("area")
                esd_arr = peak.get("area_esd")
                ok_arr = peak.get("fit_ok")
                if area_arr is None or idx >= len(area_arr):
                    continue
                a = area_arr[idx]
                ae = esd_arr[idx] if (esd_arr is not None and idx < len(esd_arr)) else float("nan")
                ok = ok_arr[idx] if (ok_arr is not None and idx < len(ok_arr)) else float("nan")
                snr = a / ae if (np.isfinite(a) and np.isfinite(ae) and ae > 0) else float("nan")
                # broken = explicit fit_ok=0 OR (no fit_ok info AND low SNR)
                is_broken = (np.isfinite(ok) and ok < 0.5) or (
                    not np.isfinite(ok) and np.isfinite(snr) and snr < 3.0
                )
                if is_broken:
                    snr_str = f"{snr:.1f}" if np.isfinite(snr) else "?"
                    broken.append(f"{name}(snr={snr_str})")
            if broken:
                title_parts.append("broken: " + " ".join(broken))

            p["prof_title"].set_text(" | ".join(title_parts))
            p["hline"].set_ydata([frame_y, frame_y])

            # Update fitted peak profiles (clipped to peak limits).
            # Plot the ACTUAL fitted area (not a rescale-to-raw) and add a linear
            # baseline estimated from the window edges, so the curve sits on the
            # same baseline as the raw data and any fit drift is visible.
            for _j, (fit_line, peak) in enumerate(
                zip(p["fit_prof_lines"], p["fit_peaks"], strict=False)
            ):
                limits = peak.get("limits", [])
                if (
                    idx < len(peak["pos"])
                    and not np.isnan(peak["pos"][idx])
                    and not np.isnan(peak["area"][idx])
                    and len(limits) == 2
                ):
                    lmask = (p["two_theta"] >= limits[0]) & (p["two_theta"] <= limits[1])
                    tt_clip = p["two_theta"][lmask]
                    raw_in_limits = row[lmask]
                    if len(tt_clip) > 0:
                        profile = pseudo_voigt(
                            tt_clip,
                            peak["pos"][idx],
                            peak["sigma"][idx],
                            peak["gamma"][idx],
                            peak["area"][idx],
                        )
                        # Linear baseline from outer 10% (min 3 pts) of each window edge
                        n_edge = max(3, len(raw_in_limits) // 10)
                        left_bg = np.nanmedian(raw_in_limits[:n_edge])
                        right_bg = np.nanmedian(raw_in_limits[-n_edge:])
                        span = tt_clip[-1] - tt_clip[0]
                        if span > 0 and np.isfinite(left_bg) and np.isfinite(right_bg):
                            baseline = (
                                left_bg + (right_bg - left_bg) * (tt_clip - tt_clip[0]) / span
                            )
                            profile = profile + baseline
                        fit_line.set_data(tt_clip, profile)
                    else:
                        fit_line.set_data([], [])
                else:
                    fit_line.set_data([], [])

            # Collect Y range over the visible 2θ window (raw + fitted peaks).
            xlim = p["ax_prof"].get_xlim()
            vis_mask = (p["two_theta"] >= xlim[0]) & (p["two_theta"] <= xlim[1])
            vis_row = row[vis_mask] if vis_mask.any() else row
            ymin, ymax = np.nanmin(vis_row), np.nanmax(vis_row)
            for fit_line in p["fit_prof_lines"]:
                xd, yd = fit_line.get_data()
                if len(yd) > 0:
                    fit_vis = (xd >= xlim[0]) & (xd <= xlim[1])
                    if fit_vis.any():
                        ymin = min(ymin, np.nanmin(yd[fit_vis]))
                        ymax = max(ymax, np.nanmax(yd[fit_vis]))
            if np.isfinite(ymin) and np.isfinite(ymax):
                panel_yranges.append((ymin, ymax))

        # Apply the union of all panels' Y ranges to every profile subplot
        # → shared scale using the largest range.
        if panel_yranges:
            ymin = min(r[0] for r in panel_yranges)
            ymax = max(r[1] for r in panel_yranges)
            margin = (ymax - ymin) * 0.05 if ymax > ymin else 1
            for p in panels:
                p["ax_prof"].set_ylim(ymin - margin, ymax + margin)

        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", on_move)

    # ── Dynamic colorbar rescaling on zoom ──
    _updating = False

    def on_lim_changed(_ax):
        nonlocal _updating
        if _updating:
            return
        _updating = True
        # Union of visible ranges across all panels → largest range.
        vmins, vmaxs = [], []
        for p in panels:
            vmn, vmx = visible_range(
                p["ax_heat"], p["two_theta"], p["intensity"], p["display_offset"], LOG_SCALE
            )
            if vmn is not None:
                vmins.append(vmn)
                vmaxs.append(vmx)
        if vmins and vmaxs:
            vmin = min(vmins)
            vmax = max(vmaxs)
            if vmin < vmax:
                for p in panels:
                    if LOG_SCALE:
                        p["im"].set_norm(LogNorm(vmin=vmin, vmax=vmax))
                    else:
                        p["im"].set_clim(vmin, vmax)
        fig.canvas.draw_idle()
        _updating = False

    for p in panels:
        p["ax_heat"].callbacks.connect("xlim_changed", on_lim_changed)
        p["ax_heat"].callbacks.connect("ylim_changed", on_lim_changed)

    plt.show()


if __name__ == "__main__":
    main()
