# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for reference-intensity persistence in intensity-only datasets.

Feature: when a recipe defines a reference (refs_path), the intensity-only
``intensity_data.zarr`` should persist the integrated reference pattern in
separate sub-stores (reference_intensity.zarr + reference_intensity_raw.zarr),
mirroring how a fitted XRDDataset keeps reference_data.zarr next to data.zarr.

All fixtures are synthesized at runtime — nothing is committed as data.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest

zarr = pytest.importorskip("zarr")


def _powder(n_frames, n_azimuths, two_theta, base=100.0, seed=0):
    """Build a synthetic powder_data_list: frames × azimuths of
    {frame, azimuth, two_theta, intensity} — the structure integrate_images returns."""
    rng = np.random.default_rng(seed)
    out = []
    for fi in range(n_frames):
        frame = []
        for ai in range(n_azimuths):
            intensity = base + fi + ai + rng.normal(size=two_theta.size)
            frame.append(
                {
                    "frame": fi,
                    "azimuth": -90.0 + ai * 5.0,
                    "two_theta": two_theta.copy(),
                    "intensity": intensity.astype(np.float32),
                }
            )
        out.append(frame)
    return out


@pytest.fixture
def two_theta():
    return np.linspace(4.0, 9.0, 20).astype(np.float32)


def test_reference_stored(real_gsas_params, tmp_path, two_theta):
    """Reference sub-stores are written with the right shapes, and the aggregated
    pattern is the median across ref frames."""
    from XRD.visualization.plotting import save_intensity_data_to_zarr

    n_frames, n_az, n_ref = 3, 4, 2
    sample = _powder(n_frames, n_az, two_theta, base=100.0, seed=1)
    reference = _powder(n_ref, n_az, two_theta, base=10.0, seed=2)
    sample_frames = [SimpleNamespace(frame_index=i) for i in range(n_frames)]

    save_intensity_data_to_zarr(
        sample,
        real_gsas_params,
        sample_frames,
        str(tmp_path),
        reference_powder_data_list=reference,
    )

    zdir = tmp_path / "intensity_data.zarr"
    assert (zdir / "reference_intensity.zarr").exists()
    assert (zdir / "reference_intensity_raw.zarr").exists()

    agg = np.asarray(zarr.open(str(zdir / "reference_intensity.zarr"), mode="r"))
    raw = np.asarray(zarr.open(str(zdir / "reference_intensity_raw.zarr"), mode="r"))
    assert agg.shape == (n_az, two_theta.size)
    assert raw.shape == (n_ref, n_az, two_theta.size)
    np.testing.assert_allclose(agg, np.median(raw, axis=0), rtol=1e-5, atol=1e-4)

    meta = json.loads((zdir / "metadata.json").read_text())
    assert meta["has_reference"] is True
    assert meta["n_ref_frames"] == n_ref
    assert meta["reference_aggregation"] == "median"


def test_no_reference_backward_compat(real_gsas_params, tmp_path, two_theta):
    """Without a reference, no reference sub-store is written and the sample data
    is unchanged (old-dataset shape)."""
    from XRD.visualization.plotting import save_intensity_data_to_zarr

    n_frames, n_az = 3, 4
    sample = _powder(n_frames, n_az, two_theta)
    sample_frames = [SimpleNamespace(frame_index=i) for i in range(n_frames)]

    save_intensity_data_to_zarr(sample, real_gsas_params, sample_frames, str(tmp_path))

    zdir = tmp_path / "intensity_data.zarr"
    assert not (zdir / "reference_intensity.zarr").exists()
    assert not (zdir / "reference_intensity_raw.zarr").exists()

    meta = json.loads((zdir / "metadata.json").read_text())
    assert meta.get("has_reference", False) is False

    inten = np.asarray(zarr.open(str(zdir / "intensity.zarr"), mode="r"))
    assert inten.shape == (n_frames, n_az, two_theta.size)


def test_axis_mismatch_skips(real_gsas_params, tmp_path, two_theta):
    """A reference with a different 2θ length is skipped (warn, not raise)."""
    from XRD.visualization.plotting import save_intensity_data_to_zarr

    n_frames, n_az = 3, 4
    sample = _powder(n_frames, n_az, two_theta)
    bad_two_theta = np.linspace(4.0, 9.0, 15).astype(np.float32)  # different length
    reference = _powder(2, n_az, bad_two_theta)
    sample_frames = [SimpleNamespace(frame_index=i) for i in range(n_frames)]

    save_intensity_data_to_zarr(
        sample,
        real_gsas_params,
        sample_frames,
        str(tmp_path),
        reference_powder_data_list=reference,
    )

    zdir = tmp_path / "intensity_data.zarr"
    assert not (zdir / "reference_intensity.zarr").exists()
    meta = json.loads((zdir / "metadata.json").read_text())
    assert meta.get("has_reference", False) is False
