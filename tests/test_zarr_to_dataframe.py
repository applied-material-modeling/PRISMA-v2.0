# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for tools/zarr_to_dataframe.py — the single ZARR → Pandas DataFrame export.

Exercises both dataset kinds (fitted XRDDataset + intensity-only), with and
without a reference, plus type detection and the CLI writer. All fixtures are
synthesized at runtime.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pandas")
import pandas as pd  # noqa: E402

# tools/ is not a package — put it on sys.path and import the script by name.
_TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))
import zarr_to_dataframe as z2df  # noqa: E402


def _powder(n_frames, n_azimuths, two_theta, base=100.0, seed=0):
    """Synthetic powder_data_list (frames × azimuths of dicts)."""
    rng = np.random.default_rng(seed)
    return [
        [
            {
                "frame": fi,
                "azimuth": -90.0 + ai * 5.0,
                "two_theta": two_theta.copy(),
                "intensity": (base + fi + ai + rng.normal(size=two_theta.size)).astype(np.float32),
            }
            for ai in range(n_azimuths)
        ]
        for fi in range(n_frames)
    ]


# --------------------------------------------------------------------------- #
# Fitted datasets
# --------------------------------------------------------------------------- #
def test_fitted_with_reference(make_dataset, tmp_path):
    n_peaks, n_frames, n_az = 2, 4, 6
    cols = ["pos", "area", "d"]
    n = n_peaks * n_frames * n_az * len(cols)
    data = np.arange(n, dtype="float32").reshape(n_peaks, n_frames, n_az, len(cols))
    ds = make_dataset(
        n_peaks=n_peaks,
        n_frames=n_frames,
        n_azimuths=n_az,
        measurement_cols=cols,
        data=data,
        finalize=True,
    )
    ds.reference_values = {
        "d": np.full((n_peaks, n_az), 2.0, dtype="float32"),
        "area": np.full((n_peaks, n_az), 500.0, dtype="float32"),
    }
    path = str(tmp_path / "fitted")
    ds.save(path)

    out = z2df.load_dataset_dataframes(path)
    assert out["type"] == "fitted"

    sample = out["sample"]
    assert sample.shape[0] == n_peaks * n_frames * n_az
    for c in cols:
        assert c in sample.columns
    assert "peak" in sample.columns and "frame" in sample.columns and "azimuth" in sample.columns

    ref = out["reference"]
    assert ref is not None
    assert ref.shape[0] == n_peaks * n_az
    # Reference columns come from reference_cols (sorted keys), mapped by name.
    assert "area" in ref.columns and "d" in ref.columns
    assert np.allclose(ref["d"].to_numpy(), 2.0)
    assert np.allclose(ref["area"].to_numpy(), 500.0)


def test_fitted_without_reference(make_dataset, tmp_path):
    ds = make_dataset(finalize=True)  # 2×4×6, cols pos/area/d, no reference_values
    path = str(tmp_path / "fitted_noref")
    ds.save(path)

    out = z2df.load_dataset_dataframes(path)
    assert out["type"] == "fitted"
    assert out["reference"] is None
    assert out["sample"].shape[0] == 2 * 4 * 6


# --------------------------------------------------------------------------- #
# Intensity datasets
# --------------------------------------------------------------------------- #
def test_intensity_with_reference(real_gsas_params, tmp_path):
    from XRD.visualization.plotting import save_intensity_data_to_zarr

    tt = np.linspace(4.0, 9.0, 20).astype(np.float32)
    n_frames, n_az = 3, 4
    sample_frames = [SimpleNamespace(frame_index=i) for i in range(n_frames)]
    save_intensity_data_to_zarr(
        _powder(n_frames, n_az, tt, base=100.0, seed=1),
        real_gsas_params,
        sample_frames,
        str(tmp_path),
        reference_powder_data_list=_powder(2, n_az, tt, base=10.0, seed=2),
    )

    # Point at the parent dir (nested intensity_data.zarr form).
    out = z2df.load_dataset_dataframes(str(tmp_path))
    assert out["type"] == "intensity"
    assert out["sample"].shape == (n_frames * n_az, tt.size)
    assert out["reference"] is not None
    assert out["reference"].shape == (n_az, tt.size)


def test_intensity_without_reference(real_gsas_params, tmp_path):
    from XRD.visualization.plotting import save_intensity_data_to_zarr

    tt = np.linspace(4.0, 9.0, 12).astype(np.float32)
    n_frames, n_az = 3, 4
    sample_frames = [SimpleNamespace(frame_index=i) for i in range(n_frames)]
    save_intensity_data_to_zarr(
        _powder(n_frames, n_az, tt),
        real_gsas_params,
        sample_frames,
        str(tmp_path),
    )

    out = z2df.load_dataset_dataframes(str(tmp_path))
    assert out["type"] == "intensity"
    assert out["reference"] is None
    assert out["sample"].shape == (n_frames * n_az, tt.size)


def test_intensity_frame_subselect(real_gsas_params, tmp_path):
    from XRD.visualization.plotting import save_intensity_data_to_zarr

    tt = np.linspace(4.0, 9.0, 10).astype(np.float32)
    n_frames, n_az = 5, 4
    sample_frames = [SimpleNamespace(frame_index=i) for i in range(n_frames)]
    save_intensity_data_to_zarr(
        _powder(n_frames, n_az, tt),
        real_gsas_params,
        sample_frames,
        str(tmp_path),
    )

    out = z2df.load_dataset_dataframes(str(tmp_path), frames=slice(0, 2))
    assert out["sample"].shape == (2 * n_az, tt.size)


# --------------------------------------------------------------------------- #
# Detection + CLI
# --------------------------------------------------------------------------- #
def test_detect_dataset_type(make_dataset, real_gsas_params, tmp_path):
    from XRD.visualization.plotting import save_intensity_data_to_zarr

    fitted = tmp_path / "fit"
    make_dataset(finalize=True).save(str(fitted))
    assert z2df.detect_dataset_type(str(fitted)) == "fitted"

    tt = np.linspace(4.0, 9.0, 8).astype(np.float32)
    idir = tmp_path / "int"
    idir.mkdir()
    save_intensity_data_to_zarr(
        _powder(2, 3, tt),
        real_gsas_params,
        [SimpleNamespace(frame_index=i) for i in range(2)],
        str(idir),
    )
    assert z2df.detect_dataset_type(str(idir)) == "intensity"
    assert z2df.detect_dataset_type(str(idir / "intensity_data.zarr")) == "intensity"

    empty = tmp_path / "empty"
    empty.mkdir()
    assert z2df.detect_dataset_type(str(empty)) == "unknown"


def test_cli_writes_files(make_dataset, tmp_path, monkeypatch):
    ds = make_dataset(finalize=True)
    ds.reference_values = {"d": np.full((2, 6), 2.0, dtype="float32")}
    dpath = tmp_path / "fit"
    ds.save(str(dpath))
    outdir = tmp_path / "out"

    monkeypatch.setattr(
        sys,
        "argv",
        ["zarr_to_dataframe.py", str(dpath), "--out-dir", str(outdir), "--format", "csv"],
    )
    assert z2df.main() == 0

    prefix = dpath.resolve().name
    sample = pd.read_csv(outdir / f"{prefix}_sample.csv")
    reference = pd.read_csv(outdir / f"{prefix}_reference.csv")
    assert len(sample) == 2 * 4 * 6
    assert len(reference) == 2 * 6


def test_unknown_dataset_raises(tmp_path):
    empty = tmp_path / "nothing"
    empty.mkdir()
    with pytest.raises(ValueError):
        z2df.load_dataset_dataframes(str(empty))
