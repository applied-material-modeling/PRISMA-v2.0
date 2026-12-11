# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""Headless CLI recipe builder and editor.

Usage:
    python -m XRD.tools.recipe_cli                          # Create new recipe
    python -m XRD.tools.recipe_cli path/to/recipe.json      # Edit existing recipe
    python -m XRD.tools.recipe_cli --dupe path/to/recipe.json  # Duplicate (new file, pre-filled values)

Author(s): William Gonzalez
"""

import glob as _glob
import json
import os
import sys
from datetime import datetime

try:
    import readline
except ImportError:
    readline = None  # Windows without pyreadline3 — tab completion disabled


# ---------------------------------------------------------------------------
# Path tab-completion
# ---------------------------------------------------------------------------


def _path_completer(text, state):
    """Readline completer that expands filesystem paths on Tab."""
    expanded = os.path.expanduser(text)
    if os.path.isdir(expanded) and not expanded.endswith(os.sep):
        expanded += os.sep
    matches = _glob.glob(expanded + "*")
    # Append separator to directories so the user can keep tabbing
    matches = [m + os.sep if os.path.isdir(m) else m for m in matches]
    if state < len(matches):
        return matches[state]
    return None


# ---------------------------------------------------------------------------
# Constants (match XRD/gui/recipe_builder.py)
# ---------------------------------------------------------------------------

DETECTOR_PRESETS = {
    "Pilatus300K": {"pixel_size": [172.0, 172.0], "detector_size": [1475, 1679]},
    "Pilatus1M": {"pixel_size": [172.0, 172.0], "detector_size": [1043, 981]},
    "Pilatus2M": {"pixel_size": [172.0, 172.0], "detector_size": [1679, 1475]},
}


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------


def prompt_path(label, default=None, required=False):
    """Prompt for a filesystem path with Tab-completion."""
    if readline is not None:
        old_completer = readline.get_completer()
        old_delims = readline.get_completer_delims()
        readline.set_completer(_path_completer)
        readline.set_completer_delims(" \t\n;")
        readline.parse_and_bind("tab: complete")
    try:
        return prompt(label, default=default, required=required, type_fn=str)
    finally:
        if readline is not None:
            readline.set_completer(old_completer)
            readline.set_completer_delims(old_delims)


def prompt(label, default=None, required=False, type_fn=str):
    """Prompt user for input with optional default value.

    Args:
        label: Display label for the prompt
        default: Default value (shown in brackets, accepted with Enter)
        required: If True, empty input is rejected
        type_fn: Type conversion function (str, int, float)

    Returns:
        Converted value, or None if optional and left blank
    """
    suffix = f" [{default}]" if default is not None else ""
    while True:
        raw = input(f"  {label}{suffix}: ").strip()
        if not raw:
            if default is not None:
                return type_fn(default) if not isinstance(default, type_fn) else default
            if required:
                print("    (required)")
                continue
            return None
        try:
            return type_fn(raw)
        except (ValueError, TypeError):
            print(f"    (invalid {type_fn.__name__}, try again)")


def prompt_yn(label, default="n"):
    """Prompt for yes/no answer."""
    suffix = f" [{'Y/n' if default == 'y' else 'y/N'}]"
    raw = input(f"  {label}{suffix}: ").strip().lower()
    if not raw:
        return default == "y"
    return raw.startswith("y")


def prompt_choice(label, choices, default=None):
    """Prompt user to pick from a list of choices."""
    choices_str = "/".join(choices)
    suffix = f" [{default}]" if default else ""
    while True:
        raw = input(f"  {label} ({choices_str}){suffix}: ").strip()
        if not raw and default:
            return default
        # Case-insensitive match
        for c in choices:
            if raw.lower() == c.lower():
                return c
        print(f"    (pick one of: {choices_str})")


# ---------------------------------------------------------------------------
# Wizard sections
# ---------------------------------------------------------------------------


def section_paths(existing):
    """Collect file/directory paths."""
    print("\n--- Paths ---")
    home_dir = prompt_path("Home directory", existing.get("home_dir", "."), required=True)
    images_path = prompt_path("Images path", existing.get("images_path"), required=True)
    refs_path = prompt_path("References path (blank=none)", existing.get("refs_path"))
    control_file = prompt_path(
        "Control file (.imctrl)", existing.get("control_file"), required=True
    )
    mask_file = prompt_path("Mask file (blank=none)", existing.get("mask_file") or None)
    return {
        "home_dir": home_dir,
        "images_path": images_path,
        "refs_path": refs_path,
        "control_file": control_file,
        "mask_file": mask_file or "",
    }


def section_masking(existing):
    """Collect masking parameters."""
    print("\n--- Masking ---")
    tmin = prompt(
        "Mask threshold min (blank=none)", existing.get("mask_threshold_min"), type_fn=float
    )
    tmax = prompt(
        "Mask threshold max (blank=none)", existing.get("mask_threshold_max"), type_fn=float
    )
    sigma = prompt("Mask sigma (blank=none)", existing.get("mask_sigma"), type_fn=float)
    return {
        "mask_threshold_min": tmin,
        "mask_threshold_max": tmax,
        "mask_sigma": sigma,
    }


def section_metadata(existing):
    """Collect sample metadata."""
    print("\n--- Metadata ---")
    sample = prompt("Sample name", existing.get("sample"), required=True)
    setting = prompt("Setting", existing.get("setting"), required=True)
    stage = prompt("Stage (e.g. ex-situ, in-situ)", existing.get("stage"), required=True)
    exposure = prompt("Exposure", existing.get("exposure", "1"))

    # Y-axis label — default based on stage
    if "in" in stage.lower():
        y_default = "Time (min)"
    elif "ex" in stage.lower():
        y_default = "Depth (μm)"
    else:
        y_default = "Frame"
    y_axis_label = prompt("Y-axis label", existing.get("y_axis_label", y_default), required=True)

    notes = prompt("Notes", existing.get("notes") or None)
    return {
        "sample": sample,
        "setting": setting,
        "stage": stage,
        "exposure": exposure or "1",
        "y_axis_label": y_axis_label,
        "notes": notes or "",
    }


def section_detector(existing):
    """Collect detector and beam parameters."""
    print("\n--- Detector ---")
    det = existing.get("detector_params", {})
    existing_ps = det.get("pixel_size", [172.0, 172.0])
    existing_ds = det.get("detector_size", [1475, 1679])

    # Try to match existing values to a preset
    preset_default = "Pilatus300K"
    for name, vals in DETECTOR_PRESETS.items():
        if vals["pixel_size"] == existing_ps and vals["detector_size"] == existing_ds:
            preset_default = name
            break

    preset = prompt_choice(
        "Detector preset", [*list(DETECTOR_PRESETS.keys()), "custom"], preset_default
    )

    if preset == "custom":
        px = prompt("Pixel size X (um)", existing_ps[0], type_fn=float)
        py = prompt("Pixel size Y (um)", existing_ps[1], type_fn=float)
        dx = prompt("Detector size X (px)", existing_ds[0], type_fn=int)
        dy = prompt("Detector size Y (px)", existing_ds[1], type_fn=int)
        pixel_size = [px, py]
        detector_size = [dx, dy]
    else:
        pixel_size = DETECTOR_PRESETS[preset]["pixel_size"]
        detector_size = DETECTOR_PRESETS[preset]["detector_size"]
        print(f"    pixel_size: {pixel_size}, detector_size: {detector_size}")

    wavelength = prompt("Wavelength (A)", det.get("wavelength", 0.240), type_fn=float)

    return {
        "detector_params": {
            "pixel_size": pixel_size,
            "wavelength": wavelength,
            "detector_size": detector_size,
        }
    }


def section_processing(existing):
    """Collect processing parameters."""
    print("\n--- Processing ---")
    frame_start = prompt("Frame start", existing.get("frame_start", 0), type_fn=int)
    frame_end = prompt("Frame end (-1=all)", existing.get("frame_end", -1), type_fn=int)
    step = prompt("Step", existing.get("step", 1), type_fn=int)
    az_start = prompt("Azimuth start", existing.get("az_start", -180), type_fn=float)
    az_end = prompt("Azimuth end", existing.get("az_end", 180), type_fn=float)
    spacing = prompt("Spacing", existing.get("spacing", 360), type_fn=int)
    return {
        "frame_start": frame_start,
        "frame_end": frame_end,
        "step": step,
        "az_start": az_start,
        "az_end": az_end,
        "spacing": spacing,
    }


def section_peaks(existing):
    """Collect peak definitions."""
    print("\n--- Peaks ---")
    existing_peaks = existing.get("active_peaks", [])
    peaks = []

    # Edit existing peaks first
    for i, ep in enumerate(existing_peaks):
        print(f"\n  Peak {i + 1} (existing):")
        name = prompt("Name", ep.get("name"), required=True)
        miller = prompt("Miller index", ep.get("miller_index"), required=True)
        position = prompt("Position (2th)", ep.get("position"), required=True, type_fn=float)
        lim = ep.get("limits", [position - 0.5, position + 0.5])
        lim_min = prompt("Limit min", round(lim[0], 2), type_fn=float)
        lim_max = prompt("Limit max", round(lim[1], 2), type_fn=float)
        peaks.append(
            {
                "name": name,
                "miller_index": miller,
                "position": position,
                "limits": [lim_min, lim_max],
            }
        )
        if i < len(existing_peaks) - 1 and not prompt_yn("Keep next existing peak?", "y"):
            break

    # Add new peaks
    while True:
        if peaks:
            if not prompt_yn("Add another peak?", "n"):
                break
        elif not existing_peaks:
            print("\n  (At least one peak required)")

        idx = len(peaks) + 1
        print(f"\n  Peak {idx}:")
        name = prompt("Name", required=True)
        miller = prompt("Miller index", required=True)
        position = prompt("Position (2th)", required=True, type_fn=float)
        lim_min = prompt("Limit min", round(position - 0.5, 2), type_fn=float)
        lim_max = prompt("Limit max", round(position + 0.5, 2), type_fn=float)
        peaks.append(
            {
                "name": name,
                "miller_index": miller,
                "position": position,
                "limits": [lim_min, lim_max],
            }
        )

    return {"active_peaks": peaks}


# ---------------------------------------------------------------------------
# Summary and save
# ---------------------------------------------------------------------------


def print_summary(recipe):
    """Print a compact recipe summary."""
    print("\n--- Summary ---")
    print(f"  Sample: {recipe['sample']} / {recipe['stage']} / {recipe['setting']}")
    print(f"  Images: {recipe['images_path']}")
    refs = recipe.get("refs_path")
    if refs:
        print(f"  Refs: {refs}")
    print(f"  Control: {recipe['control_file']}")
    fs, fe = recipe["frame_start"], recipe["frame_end"]
    print(f"  Frames: {fs}-{fe} (step {recipe['step']})")
    print(f"  Azimuths: {recipe['az_start']} to {recipe['az_end']} (spacing {recipe['spacing']})")

    peaks_str = ", ".join(f"{p['name']} ({p['position']})" for p in recipe["active_peaks"])
    print(f"  Peaks: {peaks_str}")

    # Masking summary
    mask_parts = []
    if recipe.get("mask_file"):
        mask_parts.append(os.path.basename(recipe["mask_file"]))
    tmin, tmax = recipe.get("mask_threshold_min"), recipe.get("mask_threshold_max")
    if tmin is not None or tmax is not None:
        mask_parts.append(f"threshold [{tmin}, {tmax}]")
    if recipe.get("mask_sigma") is not None:
        mask_parts.append(f"sigma {recipe['mask_sigma']}")
    if mask_parts:
        print(f"  Masking: {' + '.join(mask_parts)}")
    else:
        print("  Masking: none")

    det = recipe.get("detector_params", {})
    print(
        f"  Detector: {det.get('detector_size')}, pixel {det.get('pixel_size')}, "
        f"lambda={det.get('wavelength')} A"
    )


def save_recipe(recipe, edit_path=None):
    """Validate and save recipe to JSON."""
    # Validate (best-effort — importing validator triggers heavy deps: dask/scipy/OpenBLAS)
    try:
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        from XRD.processing.recipe_validator import RecipeValidator

        validator = RecipeValidator(recipe, "<cli>")
        try:
            validator.validate_structure()
            validator.validate_logic()
        except (ValueError, Exception) as e:
            print(f"\n  Validation warning: {e}")
            if not prompt_yn("Save anyway?", "n"):
                return None
    except (ImportError, SystemExit, KeyboardInterrupt, Exception):
        pass  # validator not available or heavy import failed — skip

    if edit_path:
        # Editing: offer to overwrite or save as new
        if prompt_yn(f"Overwrite {edit_path}?", "y"):
            save_path = edit_path
        else:
            save_path = None
    else:
        save_path = None

    if save_path is None:
        # Generate new filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        millers = "_".join(p["miller_index"] for p in recipe["active_peaks"])
        filename = (
            f"{recipe['sample']}_{recipe['setting']}_{recipe['stage']}_{millers}_{timestamp}.json"
        )
        recipe_dir = os.path.join(recipe["home_dir"], "Params", "recipes")
        os.makedirs(recipe_dir, exist_ok=True)
        save_path = os.path.join(recipe_dir, filename)

    with open(save_path, "w") as f:
        json.dump(recipe, f, indent=4)

    print(f"\n  Saved: {save_path}")
    return save_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    """Run the interactive recipe wizard."""
    edit_path = None
    existing = {}
    dupe_mode = False

    # Parse args: [--dupe] [path]
    args = sys.argv[1:]
    if "--dupe" in args:
        dupe_mode = True
        args.remove("--dupe")

    if args:
        source_path = args[0]
        if os.path.exists(source_path):
            with open(source_path) as f:
                existing = json.load(f)
            if dupe_mode:
                print(f"Duplicating: {source_path}")
                # edit_path stays None → save always creates new file
            else:
                edit_path = source_path
                print(f"Editing: {edit_path}")
        else:
            print(f"File not found: {source_path}")
            print("Starting new recipe.\n")

    print("PRISMA Recipe Builder")
    print("=" * 40)

    recipe = {}
    recipe.update(section_paths(existing))
    recipe.update(section_masking(existing))
    recipe.update(section_metadata(existing))
    recipe.update(section_detector(existing))
    recipe.update(section_processing(existing))
    if existing.get("active_peaks") and not prompt_yn("Edit peaks?", "n"):
        recipe["active_peaks"] = existing["active_peaks"]
    else:
        recipe.update(section_peaks(existing))

    # Add calibration stub (auto-calibrate is GUI-only for now)
    recipe["calibration"] = existing.get("calibration", {"auto_calibrate": False})

    print_summary(recipe)

    if prompt_yn("\n  Save?", "y"):
        save_recipe(recipe, edit_path)
    else:
        print("  Cancelled.")


if __name__ == "__main__":
    main()
