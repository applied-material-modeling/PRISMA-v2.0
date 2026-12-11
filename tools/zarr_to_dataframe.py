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
PRISMA Zarr → Pandas DataFrame Exporter
=======================================
One entry point to open a PRISMA processed dataset (ZARR) and get its
**reference** and **pure/sample** data back as separate Pandas DataFrames —
mirroring the on-disk separation (reference lives in its own sub-store, never
merged into the sample array).

Handles BOTH PRISMA dataset kinds automatically:

  1. Fitted XRDDataset       (data.zarr + optional reference_data.zarr)
  2. Intensity-only dataset  (intensity_data.zarr/intensity.zarr +
                              optional reference_intensity.zarr)

Fully STANDALONE and dependency-light: this single file needs only
zarr + numpy + pandas (no XRD package, no other PRISMA file, no Qt). A
collaborator can drop just this one file next to a dataset and use it in a
Jupyter notebook without installing PRISMA.

Jupyter usage
-------------
    from zarr_to_dataframe import load_dataset_dataframes
    out = load_dataset_dataframes("Processed/Sample_BEF")
    out["type"]        # "fitted" or "intensity"
    sample    = out["sample"]      # pure / measured values
    reference = out["reference"]   # reference values (None if the recipe had no reference)

CLI usage
---------
    # Dry run — print detected type, section shapes, and .head()
    python zarr_to_dataframe.py <dataset_path> --summary

    # Write one file per section
    python zarr_to_dataframe.py <dataset_path> --out-dir out/ --format parquet
    #   -> out/<name>_sample.parquet, out/<name>_reference.parquet

Requirements:
    pip install zarr numpy pandas   # pyarrow (or fastparquet) for --format parquet
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Helpful messages if the required deps are missing (this file needs only these).
try:
    import pandas as pd
except ImportError:  # pragma: no cover
    print("ERROR: pandas package not installed")
    print("Install with: pip install pandas")
    sys.exit(1)

try:
    import zarr
except ImportError:  # pragma: no cover
    print("ERROR: zarr package not installed")
    print("Install with: pip install zarr")
    sys.exit(1)


# --------------------------------------------------------------------------- #
# Low-level helpers
# --------------------------------------------------------------------------- #
def _read_zarr_array(store_path: Path) -> np.ndarray:
    """Read a zarr store (v2 or v3, whether written by zarr.save or dask.to_zarr)
    into an eager NumPy array."""
    return np.asarray(zarr.open(str(store_path), mode="r"))


def _zarr_shape(store_path: Path) -> tuple:
    """Shape of a zarr store without materializing it."""
    return tuple(zarr.open(str(store_path), mode="r").shape)


def _load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def _extract_fitted(path: Path) -> dict[str, Any]:
    """Read a fitted XRDDataset (data.zarr + metadata.json + optional reference
    stores) into eager NumPy arrays. Self-contained equivalent of the loader in
    PRISMA's tools/zarr_extractor.py, inlined here so this file stands alone.
    """
    path = Path(path)
    metadata = _load_json(path / "metadata.json")
    n_peaks = metadata.get("n_peaks")
    n_frames = metadata.get("n_frames")
    n_azimuths = metadata.get("n_azimuths")
    if None in (n_peaks, n_frames, n_azimuths):
        raise ValueError(
            "metadata.json missing required dimensions (n_peaks, n_frames, n_azimuths)"
        )
    measurement_cols = metadata.get("measurement_cols", [])
    col_idx = metadata.get("col_idx", {})

    def _opt(name):
        p = path / name
        return _read_zarr_array(p) if p.exists() else None

    return {
        "data": _read_zarr_array(path / "data.zarr"),
        "frame_numbers": _opt("frame_numbers.zarr"),
        "azimuth_angles": _opt("azimuth_angles.zarr"),
        "metadata": metadata,
        "col_idx": col_idx,
        "measurement_cols": measurement_cols,
        "n_peaks": n_peaks,
        "n_frames": n_frames,
        "n_azimuths": n_azimuths,
        "n_measurements": len(measurement_cols),
        "reference_data": _opt("reference_data.zarr"),
        "reference_cols": metadata.get("reference_cols", []),
        "reference_raw": _opt("reference_raw.zarr"),
        "reference_raw_cols": metadata.get("reference_raw_cols", []),
    }


def detect_dataset_type(path: str | os.PathLike) -> str:
    """Detect which kind of PRISMA dataset lives at ``path``.

    Returns "fitted", "intensity", or "unknown". Accepts an intensity path that
    points at either the dataset directory or the nested ``intensity_data.zarr``.
    """
    p = Path(path)

    # Intensity: either the store dir itself, or a parent containing intensity_data.zarr
    if (p / "intensity.zarr").exists():
        return "intensity"
    if (p / "intensity_data.zarr" / "intensity.zarr").exists():
        return "intensity"

    # Fitted: data.zarr present and metadata carries the peak dimension
    if (p / "data.zarr").exists():
        meta_path = p / "metadata.json"
        if meta_path.exists():
            try:
                if _load_json(meta_path).get("n_peaks") is not None:
                    return "fitted"
            except (json.JSONDecodeError, OSError):
                pass
    return "unknown"


def _resolve_intensity_store_dir(path: Path) -> Path:
    """Return the directory that directly contains ``intensity.zarr``."""
    if (path / "intensity.zarr").exists():
        return path
    if (path / "intensity_data.zarr" / "intensity.zarr").exists():
        return path / "intensity_data.zarr"
    raise FileNotFoundError(f"No intensity.zarr found under {path}")


def _azimuth_values(metadata: dict, n_azimuths: int, azimuth_angles: np.ndarray | None):
    """Best-effort azimuth angle vector of length n_azimuths.

    Prefers the stored azimuth_angles array; falls back to the recipe's
    ``azimuths[0] + i * spacing`` (mirrors XRDDataset.to_visualization_dataframe);
    finally falls back to integer indices.
    """
    if azimuth_angles is not None:
        arr = np.asarray(azimuth_angles)
        if arr.ndim == 2:  # fitted stores (n_peaks, n_azimuths) — azimuths shared across peaks
            arr = arr[0]
        if arr.shape[0] == n_azimuths:
            return arr
    params = metadata.get("params", {})
    azimuths = params.get("azimuths")
    spacing = params.get("spacing")
    if azimuths and spacing:
        return np.asarray(azimuths[0]) + np.arange(n_azimuths) * spacing
    return np.arange(n_azimuths)


# --------------------------------------------------------------------------- #
# Fitted XRDDataset → DataFrames
# --------------------------------------------------------------------------- #
def _load_fitted_dataframes(path: Path, include_raw: bool) -> dict[str, Any]:
    d = _extract_fitted(path)
    data = d["data"]  # (n_peaks, n_frames, n_azimuths, n_measurements)
    metadata = d["metadata"]
    col_idx = d["col_idx"]
    measurement_cols = d["measurement_cols"]
    n_peaks, n_frames, n_azimuths = d["n_peaks"], d["n_frames"], d["n_azimuths"]

    miller = metadata.get("peak_miller_indices", [])
    active_peaks = metadata.get("params", {}).get("active_peaks", [])
    peak_names = [pk.get("name") for pk in active_peaks] if active_peaks else []
    az_vals = _azimuth_values(metadata, n_azimuths, d.get("azimuth_angles"))

    shape = (n_peaks, n_frames, n_azimuths)
    peak_ix = np.broadcast_to(np.arange(n_peaks)[:, None, None], shape).reshape(-1)
    frame_ix = np.broadcast_to(np.arange(n_frames)[None, :, None], shape).reshape(-1)

    cols: dict[str, Any] = {"peak": peak_ix}
    if peak_names and len(peak_names) == n_peaks:
        cols["peak_name"] = np.asarray(peak_names, dtype=object)[peak_ix]
    if miller and len(miller) == n_peaks:
        cols["miller_index"] = np.asarray(miller, dtype=object)[peak_ix]
    cols["frame"] = frame_ix

    frame_numbers = d.get("frame_numbers")
    if frame_numbers is not None and np.asarray(frame_numbers).shape == (n_peaks, n_frames):
        fn = np.broadcast_to(np.asarray(frame_numbers)[:, :, None], shape).reshape(-1)
        cols["frame_number"] = fn
    cols["azimuth"] = np.broadcast_to(np.asarray(az_vals)[None, None, :], shape).reshape(-1)

    # One column per measurement, mapped BY NAME via col_idx.
    for name in measurement_cols:
        cols[name] = data[..., col_idx[name]].reshape(-1)
    sample = pd.DataFrame(cols)

    reference = _fitted_reference_df(d, metadata, n_peaks, n_azimuths, az_vals, miller, peak_names)
    reference_raw = None
    if include_raw:
        reference_raw = _fitted_reference_raw_df(d, n_peaks, n_azimuths, az_vals)

    return {
        "type": "fitted",
        "sample": sample,
        "reference": reference,
        "reference_raw": reference_raw,
        "two_theta": None,
        "azimuth_angles": d.get("azimuth_angles"),
        "frame_numbers": frame_numbers,
        "metadata": metadata,
    }


def _fitted_reference_df(d, metadata, n_peaks, n_azimuths, az_vals, miller, peak_names):
    ref = d.get("reference_data")  # (n_peaks, n_azimuths, n_ref_cols)
    if ref is None:
        return None
    ref_cols = d.get("reference_cols") or [f"col_{i}" for i in range(ref.shape[-1])]

    shape = (n_peaks, n_azimuths)
    peak_ix = np.broadcast_to(np.arange(n_peaks)[:, None], shape).reshape(-1)
    cols: dict[str, Any] = {"peak": peak_ix}
    if peak_names and len(peak_names) == n_peaks:
        cols["peak_name"] = np.asarray(peak_names, dtype=object)[peak_ix]
    if miller and len(miller) == n_peaks:
        cols["miller_index"] = np.asarray(miller, dtype=object)[peak_ix]
    cols["azimuth"] = np.broadcast_to(np.asarray(az_vals)[None, :], shape).reshape(-1)
    for i, name in enumerate(ref_cols):
        cols[name] = ref[:, :, i].reshape(-1)
    return pd.DataFrame(cols)


def _fitted_reference_raw_df(d, n_peaks, n_azimuths, az_vals):
    raw = d.get("reference_raw")  # (n_peaks, n_ref_frames, n_azimuths, n_meas)
    if raw is None:
        return None
    n_ref_frames = raw.shape[1]
    raw_cols = d.get("reference_raw_cols") or [f"col_{i}" for i in range(raw.shape[-1])]

    shape = (n_peaks, n_ref_frames, n_azimuths)
    peak_ix = np.broadcast_to(np.arange(n_peaks)[:, None, None], shape).reshape(-1)
    rf_ix = np.broadcast_to(np.arange(n_ref_frames)[None, :, None], shape).reshape(-1)
    cols: dict[str, Any] = {"peak": peak_ix, "ref_frame": rf_ix}
    cols["azimuth"] = np.broadcast_to(np.asarray(az_vals)[None, None, :], shape).reshape(-1)
    for i, name in enumerate(raw_cols):
        cols[name] = raw[..., i].reshape(-1)
    return pd.DataFrame(cols)


# --------------------------------------------------------------------------- #
# Intensity-only dataset → DataFrames
# --------------------------------------------------------------------------- #
def _load_intensity_dataframes(path: Path, include_raw: bool, frames, azimuths) -> dict[str, Any]:
    store = _resolve_intensity_store_dir(path)
    metadata = _load_json(store / "metadata.json") if (store / "metadata.json").exists() else {}

    intensity = _read_zarr_array(store / "intensity.zarr")  # (n_frames, n_azimuths, n_2theta)
    two_theta = (
        _read_zarr_array(store / "two_theta.zarr")
        if (store / "two_theta.zarr").exists()
        else np.arange(intensity.shape[2])
    )
    frame_vals_full = (
        _read_zarr_array(store / "frame_numbers.zarr")
        if (store / "frame_numbers.zarr").exists()
        else np.arange(intensity.shape[0])
    )
    az_vals_full = (
        _read_zarr_array(store / "azimuth_angles.zarr")
        if (store / "azimuth_angles.zarr").exists()
        else np.arange(intensity.shape[1])
    )

    # Optional subselect (bounds memory for large intensity cubes) — sample only.
    frame_vals, az_vals = frame_vals_full, az_vals_full
    if frames is not None:
        intensity = intensity[frames]
        frame_vals = np.asarray(frame_vals_full)[frames]
    if azimuths is not None:
        intensity = intensity[:, azimuths]
        az_vals = np.asarray(az_vals_full)[azimuths]

    # Sample = WIDE: rows = (frame, azimuth) MultiIndex, columns = 2theta values.
    n_f, n_a, n_t = intensity.shape
    idx = pd.MultiIndex.from_product(
        [np.asarray(frame_vals), np.asarray(az_vals)], names=["frame", "azimuth"]
    )
    sample = pd.DataFrame(
        intensity.reshape(n_f * n_a, n_t), index=idx, columns=np.asarray(two_theta)
    )
    sample.columns.name = "two_theta"

    reference = _intensity_reference_df(store, two_theta, az_vals_full, metadata)
    reference_raw = None
    if include_raw:
        reference_raw = _intensity_reference_raw_df(store, two_theta, az_vals_full)

    return {
        "type": "intensity",
        "sample": sample,
        "reference": reference,
        "reference_raw": reference_raw,
        "two_theta": np.asarray(two_theta),
        "azimuth_angles": np.asarray(az_vals_full),
        "frame_numbers": np.asarray(frame_vals_full),
        "metadata": metadata,
    }


def _intensity_reference_df(store: Path, two_theta, az_vals_full, metadata):
    agg_path = store / "reference_intensity.zarr"
    raw_path = store / "reference_intensity_raw.zarr"
    if agg_path.exists():
        ref = _read_zarr_array(agg_path)  # (n_azimuths, n_2theta)
    elif raw_path.exists():
        ref = np.median(_read_zarr_array(raw_path), axis=0)  # collapse ref frames
    else:
        return None
    return pd.DataFrame(
        ref,
        index=pd.Index(np.asarray(az_vals_full), name="azimuth"),
        columns=np.asarray(two_theta),
    ).rename_axis(columns="two_theta")


def _intensity_reference_raw_df(store: Path, two_theta, az_vals_full):
    raw_path = store / "reference_intensity_raw.zarr"
    if not raw_path.exists():
        return None
    raw = _read_zarr_array(raw_path)  # (n_ref_frames, n_azimuths, n_2theta)
    n_rf, n_a, n_t = raw.shape
    idx = pd.MultiIndex.from_product(
        [np.arange(n_rf), np.asarray(az_vals_full)], names=["ref_frame", "azimuth"]
    )
    return pd.DataFrame(
        raw.reshape(n_rf * n_a, n_t), index=idx, columns=np.asarray(two_theta)
    ).rename_axis(columns="two_theta")


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def load_dataset_dataframes(
    path: str | os.PathLike,
    *,
    include_raw: bool = False,
    frames=None,
    azimuths=None,
) -> dict[str, Any]:
    """Load a PRISMA dataset into separate ``sample`` and ``reference`` DataFrames.

    Args:
        path: Dataset directory (fitted) or intensity dataset directory /
            ``intensity_data.zarr``.
        include_raw: Also return per-frame raw reference values in
            ``reference_raw`` (larger; off by default).
        frames, azimuths: Optional index/slice to subselect along the frame /
            azimuth axes. Applied to the **sample** of **intensity** datasets only
            (bounds memory for large cubes); ignored for fitted datasets and for
            the reference section.

    Returns:
        dict with keys ``type``, ``sample`` (DataFrame), ``reference``
        (DataFrame | None), ``reference_raw`` (DataFrame | None), ``two_theta``,
        ``azimuth_angles``, ``frame_numbers``, ``metadata``.

    Raises:
        ValueError: if the dataset type cannot be recognized.
    """
    p = Path(path)
    kind = detect_dataset_type(p)
    if kind == "fitted":
        return _load_fitted_dataframes(p, include_raw)
    if kind == "intensity":
        return _load_intensity_dataframes(p, include_raw, frames, azimuths)
    raise ValueError(
        f"Unrecognized dataset at {p} — expected a fitted dataset (data.zarr) or an "
        f"intensity dataset (intensity_data.zarr/intensity.zarr)."
    )


def _print_summary(path: str | os.PathLike, dtype: str) -> None:
    """Human-readable metadata dump (self-contained; no zarr_extractor needed)."""
    p = Path(path)
    if dtype == "intensity":
        p = _resolve_intensity_store_dir(p)
    meta = _load_json(p / "metadata.json") if (p / "metadata.json").exists() else {}

    print("=" * 72)
    print(f"PRISMA ZARR DATASET: {p}")
    print("=" * 72)
    print(f"  type        : {dtype}")

    dims = [
        ("n_peaks", meta.get("n_peaks")),
        ("n_frames", meta.get("n_frames")),
        ("n_azimuths", meta.get("n_azimuths")),
        ("n_two_theta_points", meta.get("n_two_theta_points")),
    ]
    print("  dimensions  : " + ", ".join(f"{k}={v}" for k, v in dims if v is not None))

    if meta.get("measurement_cols"):
        print(f"  measurements: {meta['measurement_cols']}")

    params = meta.get("params", {})
    if params:
        print(
            f"  sample      : {params.get('sample')} / stage={params.get('stage')} "
            f"/ setting={params.get('setting')} / spacing={params.get('spacing')}"
        )
        for i, peak in enumerate(params.get("active_peaks", [])):
            lim = peak.get("limits", ["?", "?"])
            print(
                f"    peak[{i}] {peak.get('name')} ({peak.get('miller_index')}): "
                f"{peak.get('position')}° [{lim[0]}-{lim[1]}°]"
            )

    ref_bits = []
    for store, label in (
        ("reference_data.zarr", "reference_data"),
        ("reference_intensity.zarr", "reference_intensity"),
        ("reference_intensity_raw.zarr", "reference_intensity_raw"),
    ):
        if (p / store).exists():
            ref_bits.append(f"{label} {_zarr_shape(p / store)}")
    agg = meta.get("reference_aggregation")
    n_ref = meta.get("n_ref_frames")
    suffix = f" (aggregation={agg}, {n_ref} ref frames)" if ref_bits and agg else ""
    print("  reference   : " + ("; ".join(ref_bits) + suffix if ref_bits else "none"))

    if (p / "two_theta.zarr").exists():
        tt = _read_zarr_array(p / "two_theta.zarr")
        print(f"  two_theta   : {tt.size} pts, [{float(tt[0]):.2f}, {float(tt[-1]):.2f}]°")
    if meta.get("created"):
        print(f"  created     : {meta['created']}")
    print("=" * 72)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parse_range(spec: str | None):
    """Parse a CLI 'A:B' / 'A:B:S' range into a slice, or a single 'N' into [N]."""
    if spec is None:
        return None
    if ":" in spec:
        parts = [int(x) if x else None for x in spec.split(":")]
        return slice(*parts)
    return [int(spec)]


def _parquet_available() -> bool:
    """True if a pandas parquet engine (pyarrow or fastparquet) is importable."""
    import importlib.util

    return (
        importlib.util.find_spec("pyarrow") is not None
        or importlib.util.find_spec("fastparquet") is not None
    )


def _write_section(df, base: str, fmt: str) -> list[str]:
    """Write one DataFrame section to csv/parquet/both; return written paths."""
    written = []
    # Move any non-trivial index into columns so the file is self-describing.
    if not isinstance(df.index, pd.RangeIndex):
        df = df.reset_index()
    if fmt in ("csv", "both"):
        out = f"{base}.csv"
        df.to_csv(out, index=False)
        written.append(out)
    if fmt in ("parquet", "both"):
        out = f"{base}.parquet"
        # Parquet requires string column names (2theta columns are floats).
        df_pq = df.copy()
        df_pq.columns = [str(c) for c in df_pq.columns]
        df_pq.to_parquet(out, index=False)
        written.append(out)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export a PRISMA ZARR dataset to Pandas DataFrames "
        "(separate reference + pure/sample sections)."
    )
    parser.add_argument("path", help="Dataset directory (fitted) or intensity_data.zarr")
    parser.add_argument(
        "--out-dir", default=None, help="Write section files here (default: dry run)"
    )
    parser.add_argument(
        "--format",
        default="csv",
        choices=["csv", "parquet", "both"],
        help="Output format (default: csv). Prefer parquet for intensity datasets (wide/large).",
    )
    parser.add_argument(
        "--prefix", default=None, help="Output filename prefix (default: dataset name)"
    )
    parser.add_argument(
        "--include-raw", action="store_true", help="Also export per-frame raw reference"
    )
    parser.add_argument(
        "--frames", default=None, help="Subselect frames, e.g. '0:100' (intensity only)"
    )
    parser.add_argument(
        "--azimuths", default=None, help="Subselect azimuths, e.g. '0:36' (intensity only)"
    )
    parser.add_argument("--summary", action="store_true", help="Print metadata summary first")
    args = parser.parse_args()

    if not os.path.exists(args.path):
        print(f"ERROR: path not found: {args.path}")
        return 1

    kind = detect_dataset_type(args.path)
    print(f"Detected dataset type: {kind}")
    if kind == "unknown":
        print("ERROR: not a recognized PRISMA dataset (no data.zarr or intensity.zarr).")
        return 1

    if args.summary:
        try:
            _print_summary(args.path, kind)
        except Exception as e:  # pragma: no cover - summary is best-effort
            print(f"(summary unavailable: {e})")

    out = load_dataset_dataframes(
        args.path,
        include_raw=args.include_raw,
        frames=_parse_range(args.frames),
        azimuths=_parse_range(args.azimuths),
    )

    sections = {"sample": out["sample"], "reference": out["reference"]}
    if args.include_raw:
        sections["reference_raw"] = out["reference_raw"]

    if not args.out_dir:
        # Dry run — show shapes and a preview.
        for name, df in sections.items():
            print(f"\n=== {name} ===")
            if df is None:
                print("  (none — no reference in this dataset)")
                continue
            print(f"  shape: {df.shape}")
            with pd.option_context("display.max_columns", 12, "display.width", 120):
                print(df.head())
        print("\n(no --out-dir given — nothing written)")
        return 0

    os.makedirs(args.out_dir, exist_ok=True)
    prefix = args.prefix or Path(args.path).resolve().name
    if prefix.endswith(".zarr"):
        prefix = prefix[: -len(".zarr")]  # e.g. intensity_data.zarr -> intensity_data

    # Resolve the parquet engine up front so we never leave a partial export.
    fmt = args.format
    if fmt in ("parquet", "both") and not _parquet_available():
        if fmt == "parquet":
            print(
                "ERROR: --format parquet needs a parquet engine. Install one with "
                "'pip install pyarrow' (or fastparquet), or use --format csv."
            )
            return 1
        print("WARNING: no parquet engine found (pip install pyarrow) — writing CSV only.")
        fmt = "csv"

    for name, df in sections.items():
        if df is None:
            print(f"{name}: skipped (no reference in this dataset)")
            continue
        base = os.path.join(args.out_dir, f"{prefix}_{name}")
        for written in _write_section(df, base, fmt):
            print(f"wrote {written}  {df.shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
