# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License - see the LICENSE file in the project root for the
# full license text and disclaimer.

"""Integrate RAW detector images into a 1D 2theta/intensity pattern.

This is the EARLY-stage companion to the Recipe Builder's "Auto-detect peaks"
button. Auto-detect needs a 1D pattern file, but on a fresh dataset no pattern
exists yet (peaks are not known, so no processing has run). This tool runs
integration ONLY (2D -> 1D via GSAS-II, no peak fitting, no references) and writes
a two-column .xy you can feed straight into Auto-detect, breaking the
chicken-and-egg: you need peaks to process, but you want a pattern to find peaks.

Unlike ``export_pattern`` (which reads an already-processed Zarr dataset), this
starts from raw images + a calibration (.imctrl) and needs no prior run.

Examples::

    # from a recipe JSON (uses its images_path, control_file, azimuths, spacing)
    python -m XRD.tools.prepare_pattern recipe.json --out pattern.xy

    # straight from images + calibration, no recipe
    python -m XRD.tools.prepare_pattern --images path/to/images --control cal.imctrl \
        --frame-index 0 --out pattern.xy

Requires GSAS-II (integration runs through it), the same as a normal local run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _combine_azimuths(frame_rows: list[dict], combine: str) -> tuple[np.ndarray, np.ndarray]:
    """Reduce one frame's azimuth bins (list of {two_theta, intensity}) to 1D."""
    if not frame_rows:
        raise ValueError("Frame has no azimuth bins to combine.")
    two_theta = np.asarray(frame_rows[0]["two_theta"], dtype=float)
    stack = np.vstack([np.asarray(r["intensity"], dtype=float) for r in frame_rows])
    reducers = {"mean": np.nanmean, "median": np.nanmedian, "max": np.nanmax}
    with np.errstate(all="ignore"):
        intensity = reducers[combine](stack, axis=0)
    return two_theta, np.asarray(intensity, dtype=float)


def _params_from_recipe(recipe_path: Path) -> Any:
    """Build GSASParams from a recipe JSON (peaks not required: auto_peaks path)."""
    from XRD.processing.recipes import create_gsas_params_from_recipe

    recipe = json.loads(recipe_path.read_text())
    # integration needs no peaks; mark auto_peaks so param creation does not require them
    recipe.setdefault("auto_peaks", True)
    return create_gsas_params_from_recipe(recipe, validate_paths=True)


def _params_from_args(images: Path, control: Path, frames: tuple[int, int], step: int) -> Any:
    """Build a minimal recipe dict -> GSASParams from direct image/control args."""
    from XRD.processing.recipes import create_gsas_params_from_recipe

    # Mirror the Recipe Builder's default recipe shape (XRD/gui/recipe_builder.py)
    # so every field create_gsas_params_from_recipe requires is present. Only the
    # paths and frame range matter for integration; the rest are neutral defaults
    # (integration ignores sample/setting/stage/rwp).
    recipe = {
        "images_path": str(images),
        "image_folder": str(images),
        "control_file": str(control),
        "sample": "A1",
        "setting": "Standard",
        "stage": "IN",
        "step": step,
        "spacing": 360,
        "frame_start": frames[0],
        "frame_end": frames[1],
        "az_start": -180,
        "az_end": 180,
        "exposure": "019",
        "local_rwp_max": 20.0,
        "notes": "",
        "auto_peaks": True,
    }
    return create_gsas_params_from_recipe(recipe, validate_paths=True)


def prepare_pattern(
    recipe: str | Path | None = None,
    *,
    images: str | Path | None = None,
    control: str | Path | None = None,
    output_path: str | Path | None = None,
    frame_index: int = 0,
    combine: str = "mean",
    frames: tuple[int, int] = (0, -1),
    step: int = 1,
) -> Path:
    """Integrate raw images and write one frame's 1D pattern as .xy.

    Provide either ``recipe`` (a recipe JSON) or both ``images`` and ``control``.
    """
    from XRD.core.pipeline import integrate_images
    from XRD.hpc import SerialExecutor

    if recipe is not None:
        params = _params_from_recipe(Path(recipe))
    elif images is not None and control is not None:
        params = _params_from_args(Path(images), Path(control), frames, step)
    else:
        raise ValueError("Provide a recipe JSON, or both --images and --control.")

    executor = SerialExecutor()
    try:
        per_frame = integrate_images(params, executor)
    finally:
        executor.close()

    if not per_frame:
        raise ValueError(
            "Integration produced no frames. Check the images directory, frame range, "
            "and that the control (.imctrl) file is valid."
        )
    if frame_index < 0 or frame_index >= len(per_frame):
        raise ValueError(
            f"Frame index {frame_index} is out of range; integrated {len(per_frame)} frame(s)."
        )

    two_theta, intensity = _combine_azimuths(per_frame[frame_index], combine)
    if len(two_theta) != len(intensity):
        raise ValueError("Integrated 2theta and intensity lengths do not match.")
    if not np.any(np.isfinite(intensity)):
        raise ValueError("The selected frame integrated to no finite intensity values.")

    if output_path is None:
        output_path = Path.cwd() / f"pattern_frame_{frame_index}.xy"
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    values = np.column_stack((two_theta, intensity))
    np.savetxt(
        output,
        values,
        delimiter=",",
        fmt=("%.6f", "%.8g"),
        header=f"frame_index={frame_index}, combine={combine}\n2theta_deg,intensity",
        comments="# ",
    )
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m XRD.tools.prepare_pattern",
        description="Integrate raw detector images into a 1D 2theta/intensity .xy "
        "pattern (no fitting) for use with Auto-detect peaks.",
    )
    parser.add_argument(
        "recipe",
        nargs="?",
        default=None,
        help="recipe JSON (uses its images_path, control_file, azimuths, spacing). "
        "Omit to use --images and --control instead.",
    )
    parser.add_argument("--images", help="directory of raw detector images")
    parser.add_argument("--control", help="GSAS-II control (.imctrl) calibration file")
    parser.add_argument(
        "--frame-index",
        type=int,
        default=0,
        help="which integrated frame to export (default: 0)",
    )
    parser.add_argument(
        "--combine",
        choices=("mean", "median", "max"),
        default="mean",
        help="how to combine azimuth bins into one pattern (default: mean)",
    )
    parser.add_argument(
        "--out",
        help="output .xy/.csv path (default: pattern_frame_<index>.xy in the current dir)",
    )
    args = parser.parse_args(argv)

    if args.recipe is None and not (args.images and args.control):
        parser.error("Provide a recipe JSON, or both --images and --control.")

    try:
        output = prepare_pattern(
            args.recipe,
            images=args.images,
            control=args.control,
            output_path=args.out,
            frame_index=args.frame_index,
            combine=args.combine,
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    print(f"Wrote 1D pattern to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
