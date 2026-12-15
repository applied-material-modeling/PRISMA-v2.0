# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""Export one frame from a PRISMA Zarr dataset as a 2theta/intensity pattern.

This provides a pattern file usable by the recipe builder's "Auto-detect peaks"
button. It reads either an integration output (``intensity_data.zarr``) or a
processed dataset containing ``two_theta.zarr`` and ``intensity_avg.zarr``.

Examples::

    python -m XRD.tools.export_pattern path/to/run/intensity_data.zarr --list-frames
    python -m XRD.tools.export_pattern path/to/run/intensity_data.zarr --frame-index 4
    python -m XRD.tools.export_pattern path/to/processed_dataset --frame-number 120
    python -m XRD.tools.export_pattern path/to/run/intensity_data.zarr \
        --frame-index 4 --azimuth-index 2 --out pattern.xy

For 3D intensity data (frames x azimuth bins x 2theta bins), the default pattern
averages all azimuth bins for the selected frame. Use ``--azimuth-index`` or
``--azimuth-angle`` to extract one bin instead. For processed datasets with only
``intensity_avg.zarr``, the saved per-frame powder pattern is used directly.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import zarr


def _open_array(path: Path) -> Any:
    """Open one Zarr array and raise a path-specific error on failure."""
    if not path.exists():
        raise ValueError(f"Missing Zarr array: {path}")
    try:
        return zarr.open(str(path), mode="r")
    except Exception as exc:
        raise ValueError(f"Could not open Zarr array {path}: {exc}") from exc


def _find_store(path: Path) -> Path:
    """Resolve a supplied output directory or Zarr-store directory."""
    path = path.expanduser().resolve()
    if not path.exists():
        raise ValueError(f"Zarr path does not exist: {path}")

    candidates = [path]
    nested_intensity_store = path / "intensity_data.zarr"
    if nested_intensity_store.is_dir():
        candidates.insert(0, nested_intensity_store)

    for candidate in candidates:
        has_theta = (candidate / "two_theta.zarr").exists()
        has_integrated = (candidate / "intensity.zarr").exists()
        has_processed = any(
            (candidate / name).exists() for name in ("intensity_avg.zarr", "intensity_full.zarr")
        )
        if has_theta and (has_integrated or has_processed):
            return candidate

    raise ValueError(
        f"Could not find a PRISMA pattern store at {path}. Expected either "
        "intensity_data.zarr/{two_theta,intensity}.zarr or a processed dataset "
        "with two_theta.zarr and intensity_avg.zarr/intensity_full.zarr."
    )


def _frame_numbers(store: Path, n_frames: int) -> np.ndarray:
    """Read frame labels where present, otherwise use zero-based frame indices."""
    frame_path = store / "frame_numbers.zarr"
    if not frame_path.exists():
        return np.arange(n_frames, dtype=int)

    values = np.asarray(_open_array(frame_path)[:])
    if values.ndim == 2:
        values = values[0]
    if values.ndim != 1 or len(values) != n_frames:
        return np.arange(n_frames, dtype=int)
    return values.astype(int, copy=False)


def _azimuth_angles(store: Path, n_azimuths: int) -> np.ndarray | None:
    """Read azimuth labels where present."""
    azimuth_path = store / "azimuth_angles.zarr"
    if not azimuth_path.exists():
        return None
    values = np.asarray(_open_array(azimuth_path)[:])
    if values.ndim == 2:
        values = values[0]
    if values.ndim != 1 or len(values) != n_azimuths:
        return None
    return values.astype(float, copy=False)


def _select_frame(
    frame_labels: np.ndarray,
    *,
    frame_index: int | None,
    frame_number: int | None,
) -> int:
    """Resolve the requested zero-based frame index or acquisition frame number."""
    if frame_number is not None:
        matches = np.flatnonzero(frame_labels == frame_number)
        if not len(matches):
            available = ", ".join(str(int(v)) for v in frame_labels)
            raise ValueError(
                f"Frame number {frame_number} is not present. Available frame numbers: {available}"
            )
        return int(matches[0])

    index = 0 if frame_index is None else frame_index
    if index < 0 or index >= len(frame_labels):
        raise ValueError(
            f"Frame index {index} is out of range; valid indices are 0 through "
            f"{len(frame_labels) - 1}."
        )
    return index


def _reduce_azimuths(
    frame_data: np.ndarray,
    *,
    combine: str,
    azimuth_index: int | None,
    azimuth_angle: float | None,
    azimuth_angles: np.ndarray | None,
) -> np.ndarray:
    """Select one azimuth bin or reduce a frame's azimuth dimension."""
    if frame_data.ndim != 2:
        raise ValueError(f"Expected a frame with shape (azimuth, 2theta), got {frame_data.shape}.")

    if azimuth_index is not None and azimuth_angle is not None:
        raise ValueError("Choose either --azimuth-index or --azimuth-angle, not both.")

    if azimuth_angle is not None:
        if azimuth_angles is None:
            raise ValueError("This Zarr store does not contain azimuth angle labels.")
        index = int(np.argmin(np.abs(azimuth_angles - azimuth_angle)))
    elif azimuth_index is not None:
        index = azimuth_index
    else:
        index = None

    if index is not None:
        if index < 0 or index >= frame_data.shape[0]:
            raise ValueError(
                f"Azimuth index {index} is out of range; valid indices are 0 through "
                f"{frame_data.shape[0] - 1}."
            )
        return frame_data[index]

    reducers = {
        "mean": np.nanmean,
        "median": np.nanmedian,
        "max": np.nanmax,
    }
    with np.errstate(all="ignore"):
        return reducers[combine](frame_data, axis=0)


def _load_pattern(
    store: Path,
    *,
    frame_index: int | None,
    frame_number: int | None,
    combine: str,
    azimuth_index: int | None,
    azimuth_angle: float | None,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Load 2theta and intensity vectors from one frame of a supported PRISMA store."""
    two_theta = np.asarray(_open_array(store / "two_theta.zarr")[:], dtype=float)
    if two_theta.ndim != 1:
        raise ValueError(f"Expected a 1D two_theta array, got shape {two_theta.shape}.")

    if (store / "intensity.zarr").exists():
        # Integration-only output: frames x azimuths x 2theta bins.
        intensity_array = _open_array(store / "intensity.zarr")
        if len(intensity_array.shape) != 3:
            raise ValueError(
                "intensity.zarr in an intensity_data store must have shape "
                "(frames, azimuths, 2theta bins)."
            )
        n_frames, n_azimuths, n_bins = intensity_array.shape
        if n_bins != len(two_theta):
            raise ValueError(
                f"Intensity has {n_bins} 2theta bins but two_theta has {len(two_theta)} values."
            )
        frame_labels = _frame_numbers(store, n_frames)
        selected_frame = _select_frame(
            frame_labels, frame_index=frame_index, frame_number=frame_number
        )
        frame_data = np.asarray(intensity_array[selected_frame, :, :], dtype=float)
        azimuth_angles = _azimuth_angles(store, n_azimuths)
        intensity = _reduce_azimuths(
            frame_data,
            combine=combine,
            azimuth_index=azimuth_index,
            azimuth_angle=azimuth_angle,
            azimuth_angles=azimuth_angles,
        )
        return (
            two_theta,
            np.asarray(intensity, dtype=float),
            selected_frame,
            int(frame_labels[selected_frame]),
        )

    # Processed dataset output: intensity_avg is frames x 2theta bins; optional
    # intensity_full is frames x azimuths x 2theta bins.
    average_path = store / "intensity_avg.zarr"
    full_path = store / "intensity_full.zarr"
    use_full = azimuth_index is not None or azimuth_angle is not None or not average_path.exists()

    if use_full:
        if not full_path.exists():
            raise ValueError(
                "Selecting an azimuth requires intensity_full.zarr in the processed dataset."
            )
        intensity_array = _open_array(full_path)
        if len(intensity_array.shape) != 3:
            raise ValueError("intensity_full.zarr must have shape (frames, azimuths, 2theta bins).")
        n_frames, n_azimuths, n_bins = intensity_array.shape
        if n_bins != len(two_theta):
            raise ValueError(
                f"Intensity has {n_bins} 2theta bins but two_theta has {len(two_theta)} values."
            )
        frame_labels = _frame_numbers(store, n_frames)
        selected_frame = _select_frame(
            frame_labels, frame_index=frame_index, frame_number=frame_number
        )
        frame_data = np.asarray(intensity_array[selected_frame, :, :], dtype=float)
        azimuth_angles = _azimuth_angles(store, n_azimuths)
        intensity = _reduce_azimuths(
            frame_data,
            combine=combine,
            azimuth_index=azimuth_index,
            azimuth_angle=azimuth_angle,
            azimuth_angles=azimuth_angles,
        )
        return (
            two_theta,
            np.asarray(intensity, dtype=float),
            selected_frame,
            int(frame_labels[selected_frame]),
        )

    if not average_path.exists():
        raise ValueError(
            "The processed dataset has neither intensity_avg.zarr nor a selected intensity_full.zarr."
        )
    intensity_array = _open_array(average_path)
    if len(intensity_array.shape) == 1:
        n_frames, n_bins = 1, intensity_array.shape[0]
    elif len(intensity_array.shape) == 2:
        n_frames, n_bins = intensity_array.shape
    else:
        raise ValueError(
            f"Expected intensity_avg with 1 or 2 dimensions, got {intensity_array.shape}."
        )
    if n_bins != len(two_theta):
        raise ValueError(
            f"Intensity has {n_bins} 2theta bins but two_theta has {len(two_theta)} values."
        )
    frame_labels = _frame_numbers(store, n_frames)
    selected_frame = _select_frame(frame_labels, frame_index=frame_index, frame_number=frame_number)
    if len(intensity_array.shape) == 1:
        intensity = np.asarray(intensity_array[:], dtype=float)
    else:
        intensity = np.asarray(intensity_array[selected_frame, :], dtype=float)
    return two_theta, intensity, selected_frame, int(frame_labels[selected_frame])


def export_pattern(
    zarr_path: str | Path,
    output_path: str | Path | None = None,
    *,
    frame_index: int | None = 0,
    frame_number: int | None = None,
    combine: str = "mean",
    azimuth_index: int | None = None,
    azimuth_angle: float | None = None,
) -> Path:
    """Export one frame as a comma-separated 2theta/intensity pattern."""
    store = _find_store(Path(zarr_path))
    two_theta, intensity, selected_index, frame_label = _load_pattern(
        store,
        frame_index=frame_index,
        frame_number=frame_number,
        combine=combine,
        azimuth_index=azimuth_index,
        azimuth_angle=azimuth_angle,
    )
    if len(two_theta) != len(intensity):
        raise ValueError("The selected intensity pattern does not match the 2theta axis length.")
    if not np.any(np.isfinite(intensity)):
        raise ValueError("The selected frame contains no finite intensity values.")

    if output_path is None:
        output_path = store.parent / f"pattern_frame_{frame_label}.xy"
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    values = np.column_stack((two_theta, intensity))
    np.savetxt(
        output,
        values,
        delimiter=",",
        fmt=("%.6f", "%.8g"),
        header=f"frame_index={selected_index}, frame_number={frame_label}\n2theta_deg,intensity",
        comments="# ",
    )
    return output


def _print_frames(zarr_path: str | Path) -> None:
    """Print available zero-based indices and frame labels."""
    store = _find_store(Path(zarr_path))
    intensity_name = "intensity.zarr"
    intensity_path = store / intensity_name
    if not intensity_path.exists():
        intensity_path = store / "intensity_avg.zarr"
    if not intensity_path.exists():
        intensity_path = store / "intensity_full.zarr"
    intensity_array = _open_array(intensity_path)
    n_frames = 1 if len(intensity_array.shape) == 1 else intensity_array.shape[0]
    labels = _frame_numbers(store, n_frames)
    print("index\tframe number")
    for index, label in enumerate(labels):
        print(f"{index}\t{int(label)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m XRD.tools.export_pattern",
        description="Export one PRISMA Zarr frame as a two-column 2theta/intensity pattern.",
    )
    parser.add_argument(
        "zarr_path",
        help="intensity_data.zarr, its parent run folder, or a processed dataset folder",
    )
    frame_group = parser.add_mutually_exclusive_group()
    frame_group.add_argument(
        "--frame-index",
        type=int,
        default=None,
        help="zero-based position in the Zarr frame array (default: 0)",
    )
    frame_group.add_argument(
        "--frame-number",
        type=int,
        help="actual frame label stored in the Zarr data",
    )
    parser.add_argument(
        "--list-frames",
        action="store_true",
        help="list zero-based frame indices and stored frame numbers, then exit",
    )
    parser.add_argument(
        "--combine",
        choices=("mean", "median", "max"),
        default="mean",
        help="how to combine azimuth bins when exporting a 3D frame (default: mean)",
    )
    azimuth_group = parser.add_mutually_exclusive_group()
    azimuth_group.add_argument(
        "--azimuth-index",
        type=int,
        help="export one zero-based azimuth bin instead of combining bins",
    )
    azimuth_group.add_argument(
        "--azimuth-angle",
        type=float,
        help="export the bin nearest this azimuth angle (degrees)",
    )
    parser.add_argument(
        "--out",
        help="output .xy/.csv path (default: pattern_frame_<frame number>.xy beside the Zarr store)",
    )
    args = parser.parse_args(argv)

    try:
        if args.list_frames:
            _print_frames(args.zarr_path)
            return 0
        output = export_pattern(
            args.zarr_path,
            args.out,
            frame_index=args.frame_index,
            frame_number=args.frame_number,
            combine=args.combine,
            azimuth_index=args.azimuth_index,
            azimuth_angle=args.azimuth_angle,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Exported 2theta/intensity pattern to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
