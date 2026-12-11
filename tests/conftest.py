# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
PRISMA Test Configuration and Fixtures
=======================================

Shared pytest fixtures for testing PRISMA components.
Provides mock data, temporary directories, and test utilities.

Usage:
    def test_dataset_creation(sample_gsas_params, tmp_path):
        dataset = XRDDataset(
            n_peaks=len(sample_gsas_params.active_peaks),
            n_frames=10,
            n_azimuths=36,
            measurement_cols=["pos", "area", "d"],
            params=sample_gsas_params,
        )
        assert dataset.n_peaks == 3
"""

from __future__ import annotations

import os
import sys

# Set testing mode BEFORE any XRD imports to bypass GSAS-II requirement
os.environ["PRISMA_TESTING"] = "1"

# =============================================================================
# GLOBAL MOCKS (Safety Net)
# =============================================================================
# We mock these dependencies globally to ensure tests runs even if:
# 1. GSAS-II is missing/broken
# 2. Scientific libs (zarr, fabio) failed to install on ARM64
# 3. Heavy modules (gsas_processing) side-effect on import
from unittest.mock import MagicMock

# Create mocks
mock_gsas_proc = MagicMock()
mock_zarr = MagicMock()
mock_fabio = MagicMock()
mock_imageio = MagicMock()
import types

mock_mpl = types.ModuleType("matplotlib")
mock_mpl.__path__ = []
mock_mpl.use = MagicMock()
mock_mpl.rcParams = {}
mock_mpl_pyplot = MagicMock()
mock_mpl.pyplot = mock_mpl_pyplot
mock_g2 = MagicMock()
mock_gsasii = MagicMock()
mock_dask = MagicMock()
mock_tqdm = MagicMock()
mock_psutil = MagicMock()
# Configure psutil mock to return valid memory for performance checks
mock_psutil.virtual_memory.return_value.total = 16 * 1024**3  # 16 GB

# Apply to sys.modules
# NOTE: We do NOT mock independent internal modules (like processing_utils)
# or the module under test (gsas_processing) to allow partial loading.
# Only mock hard external dependencies that are truly unavailable.

# Only mock matplotlib.pyplot if not available
try:
    import matplotlib.pyplot
except ImportError:
    sys.modules["matplotlib"] = mock_mpl
    sys.modules["matplotlib.pyplot"] = mock_mpl_pyplot

# =============================================================================
# GSAS-II Path Configuration (MUST run BEFORE mock fallback)
# =============================================================================
# Try to configure GSAS-II path early so integration tests can use real GSAS-II.
# This must happen before the mock fallback below, otherwise mocking GSASII
# prevents the real GSASIIpath from being imported.
# Candidate GSAS-II roots, in priority order. An explicit GSAS2DIR is honored
# first so a GSAS-II installed anywhere (e.g. the conda `gsas2main` package) is
# found, not just the two hardcoded defaults.
_GSAS_PATHS = [
    p
    for p in (
        os.environ.get("GSAS2DIR"),
        r"C:\GSAS-II",
        os.path.expanduser("~/GSAS-II"),
    )
    if p
]

_gsas_found = False
# GSAS-II may already be importable (installed as a package or placed on PYTHONPATH).
try:
    from GSASII import GSASIIpath

    _gsas_found = True
except ImportError:
    # Otherwise, try each candidate root by putting it on sys.path.
    for _path in _GSAS_PATHS:
        if not os.path.isdir(_path):
            continue
        if _path not in sys.path:
            sys.path.insert(0, _path)
        os.environ.setdefault("GSAS2DIR", _path)
        try:
            from GSASII import GSASIIpath

            _gsas_found = True
            break
        except ImportError:
            continue

# When GSAS-II is available, make its compiled binaries importable too.
if _gsas_found:
    try:
        GSASIIpath.SetBinaryPath()
        if GSASIIpath.binaryPath and GSASIIpath.binaryPath not in sys.path:
            sys.path.insert(0, GSASIIpath.binaryPath)
    except (ImportError, AttributeError):
        pass

# Only mock GSAS-II if not available after path setup
if not _gsas_found:
    try:
        import G2script
    except ImportError:
        sys.modules["G2script"] = mock_g2
        sys.modules["GSASII"] = mock_gsasii
        sys.modules["GSASII.GSASIIscriptable"] = mock_g2

# Only mock packages if they're not available in the environment.
try:
    import dask
    import dask.array

    # Force deterministic, in-process scheduling for the test suite. Without this,
    # dask 2026+ resolves .compute() through get_client(); when `distributed` is
    # absent (and therefore mocked below), that lookup returns a MagicMock whose
    # truthy `.asynchronous` makes dask raise. The synchronous scheduler skips the
    # client lookup entirely and yields identical results.
    dask.config.set(scheduler="synchronous")
except ImportError:
    sys.modules["dask"] = mock_dask
    sys.modules["dask.array"] = MagicMock()

# NOTE: dask.distributed is intentionally NOT mocked — PRISMA runs on pure MPI
# (see XRD/hpc/cluster.py) and nothing imports `distributed`. Mocking it would
# make real dask's get_client() pick up the mock and break .compute().

try:
    import tqdm
except ImportError:
    sys.modules["tqdm"] = mock_tqdm

try:
    import psutil
except ImportError:
    sys.modules["psutil"] = mock_psutil

import json
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# =============================================================================
# Test Configuration
# =============================================================================


def pytest_configure(config: pytest.Config) -> None:
    """Register custom markers and set up test environment."""
    # Ensure PRISMA_TESTING is set (backup in case conftest import order changes)
    os.environ["PRISMA_TESTING"] = "1"
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line("markers", "integration: marks tests as integration tests")


# =============================================================================
# Mock Data Classes (to avoid importing GSAS dependencies)
# =============================================================================


@dataclass
class MockPeakParams:
    """Mock PeakParams for testing without GSAS dependencies."""

    name: str
    miller_index: str
    position: float
    limits: tuple[float, float]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MockPeakParams:
        return cls(
            name=data["name"],
            miller_index=data["miller_index"],
            position=data["position"],
            limits=tuple(data["limits"]),
        )


class MockStages:
    """Mock Stages enum for testing."""

    IN = 0
    EX = 1


# =============================================================================
# Sample Data Fixtures
# =============================================================================


@pytest.fixture
def sample_peak_data() -> list[dict[str, Any]]:
    """Sample peak configuration data."""
    return [
        {
            "name": "Martensite",
            "miller_index": "211",
            "position": 6.78,
            "limits": [6.5, 7.1],
        },
        {
            "name": "Austenite",
            "miller_index": "200",
            "position": 5.92,
            "limits": [5.7, 6.1],
        },
        {
            "name": "Austenite",
            "miller_index": "220",
            "position": 8.38,
            "limits": [8.1, 8.6],
        },
    ]


@pytest.fixture
def sample_recipe_data(sample_peak_data: list[dict]) -> dict[str, Any]:
    """Complete sample recipe data for testing (matches validate_recipe requirements)."""
    return {
        "sample": "TestSample",
        "setting": "Setting1",
        "stage": "EX",
        "notes": "Test recipe for unit testing",
        "exposure": 0.5,  # Numeric value
        "images_path": "C:/Data/raw-images",
        "refs_path": "C:/Data/raw-images/Refs",
        "control_file": "integration_control.gpx",
        "mask_file": "mask.immask",
        "active_peaks": sample_peak_data,
        # Required fields for validate_recipe (uses az_start/az_end, frame_start/frame_end)
        "az_start": -90,
        "az_end": 90,
        "frame_start": 0,
        "frame_end": 100,
        "spacing": 5,
        "step": 1,
        "detector_params": {
            "pixel_size": [172.0, 172.0],
            "wavelength": 0.115079,
            "detector_size": [1475, 1679],
        },
    }


@pytest.fixture
def sample_mock_peaks(sample_peak_data: list[dict]) -> list[MockPeakParams]:
    """Sample MockPeakParams instances."""
    return [MockPeakParams.from_dict(p) for p in sample_peak_data]


# =============================================================================
# Directory Fixtures
# =============================================================================


@pytest.fixture
def temp_workspace(tmp_path: Path) -> Path:
    """Create a temporary workspace directory structure."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    # Create standard subdirectories
    (workspace / "raw-images").mkdir()
    (workspace / "raw-images" / "Refs").mkdir()
    (workspace / "Processed").mkdir()
    (workspace / "Analysis").mkdir()
    (workspace / "Params").mkdir()
    (workspace / "Params" / "recipes").mkdir()
    (workspace / "Params" / "recipes" / "processed").mkdir()
    (workspace / "Params" / "recipes" / "waiting").mkdir()

    return workspace


@pytest.fixture
def temp_recipe_file(temp_workspace: Path, sample_recipe_data: dict) -> Path:
    """Create a temporary recipe file."""
    recipe_path = temp_workspace / "recipes" / "test_recipe.json"
    recipe_path.write_text(json.dumps(sample_recipe_data, indent=2))
    return recipe_path


@pytest.fixture
def temp_config_dir(tmp_path: Path) -> Path:
    """Create a temporary config directory."""
    config_dir = tmp_path / ".prisma"
    config_dir.mkdir()
    return config_dir


@pytest.fixture
def temp_config_file(temp_config_dir: Path) -> Path:
    """Create a temporary config file with defaults."""
    config_path = temp_config_dir / "config.json"
    config_data = {
        "workspace_path": str(temp_config_dir.parent / "workspace"),
        "gsas_path": "C:/GSASII",
        "check_updates": True,
        "recent_recipes": [],
    }
    config_path.write_text(json.dumps(config_data, indent=2))
    return config_path


# =============================================================================
# Mock Image Fixtures
# =============================================================================


@pytest.fixture
def sample_image_data() -> np.ndarray:
    """Generate sample 2D diffraction image data."""
    # Create a 2048x2048 array with simulated diffraction pattern
    np.random.seed(42)  # Reproducible random data
    image = np.random.poisson(100, size=(2048, 2048)).astype(np.float32)

    # Add some structure (simulated diffraction rings)
    y, x = np.ogrid[:2048, :2048]
    center = (1024, 1024)
    r = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)

    # Add rings at specific radii
    for radius in [300, 450, 600, 800]:
        ring_mask = (r > radius - 10) & (r < radius + 10)
        image[ring_mask] += np.random.poisson(500, size=ring_mask.sum())

    return image


@pytest.fixture
def temp_tiff_file(tmp_path: Path, sample_image_data: np.ndarray) -> Path:
    """Create a temporary TIFF file with sample image data."""
    try:
        import imageio

        tiff_path = tmp_path / "test_image.tif"
        imageio.imwrite(str(tiff_path), sample_image_data.astype(np.uint16))
        return tiff_path
    except ImportError:
        pytest.skip("imageio not available")


# =============================================================================
# Mock Dataset Fixtures
# =============================================================================


@pytest.fixture
def sample_measurement_data() -> np.ndarray:
    """Generate sample 4D measurement data (peaks, frames, azimuths, measurements)."""
    np.random.seed(42)

    n_peaks = 3
    n_frames = 50
    n_azimuths = 36  # 5-degree spacing over 180 degrees
    n_measurements = 6  # pos, area, sigma, gamma, d, strain

    data = np.zeros((n_peaks, n_frames, n_azimuths, n_measurements), dtype=np.float32)

    # Fill with realistic-ish data
    for p in range(n_peaks):
        base_pos = 6.0 + p * 1.5  # Different 2-theta for each peak

        for f in range(n_frames):
            for a in range(n_azimuths):
                # Position with slight variation
                data[p, f, a, 0] = base_pos + np.random.normal(0, 0.01)
                # Area (intensity) with variation
                data[p, f, a, 1] = 1000 + np.random.normal(0, 50)
                # Sigma (width)
                data[p, f, a, 2] = 0.05 + np.random.normal(0, 0.005)
                # Gamma (asymmetry)
                data[p, f, a, 3] = 0.5 + np.random.normal(0, 0.05)
                # D-spacing
                d_value = 12398.419 / (2 * 0.115079 * np.sin(np.radians(data[p, f, a, 0] / 2)))
                data[p, f, a, 4] = d_value
                # Strain (relative to reference)
                data[p, f, a, 5] = np.random.normal(0, 0.001)

    return data


# =============================================================================
# GSAS Mock Fixtures
# =============================================================================


@pytest.fixture
def mock_gsas() -> Generator[MagicMock, None, None]:
    """Mock GSAS-II G2script module."""
    with patch.dict("sys.modules", {"G2script": MagicMock()}):
        mock = MagicMock()
        mock.G2Project.return_value = MagicMock()
        yield mock


# =============================================================================
# Utility Functions
# =============================================================================


def assert_array_almost_equal(
    actual: np.ndarray,
    expected: np.ndarray,
    decimal: int = 6,
    err_msg: str = "",
) -> None:
    """Assert two arrays are almost equal with helpful error messages."""
    np.testing.assert_array_almost_equal(
        actual,
        expected,
        decimal=decimal,
        err_msg=err_msg,
    )


def create_mock_zarr_dataset(path: Path, shape: tuple[int, ...], dtype: str = "float32") -> Path:
    """Create a mock Zarr dataset for testing."""
    try:
        import zarr

        zarr_path = path / "data.zarr"
        z = zarr.open(str(zarr_path), mode="w", shape=shape, dtype=dtype)
        z[:] = np.random.random(shape).astype(dtype)
        return zarr_path
    except ImportError:
        pytest.skip("zarr not available")


# =============================================================================
# Test Data Generation Helpers
# =============================================================================


def generate_recipe_file(
    path: Path,
    sample: str = "TestSample",
    setting: str = "Setting1",
    stage: str = "EX",
    n_peaks: int = 3,
) -> Path:
    """Generate a recipe file with specified parameters."""
    peaks = []
    for i in range(n_peaks):
        peaks.append(
            {
                "name": f"Peak{i}",
                "miller_index": f"{i+1}11",
                "position": 5.0 + i * 1.5,
                "limits": [4.5 + i * 1.5, 5.5 + i * 1.5],
            }
        )

    recipe_data = {
        "sample": sample,
        "setting": setting,
        "stage": stage,
        "notes": "Auto-generated test recipe",
        "exposure": 0.5,
        "images_path": str(path.parent / "raw-images"),
        "refs_path": str(path.parent / "raw-images" / "Refs"),
        "control_file": "control.gpx",
        "mask_file": "mask.immask",
        "active_peaks": peaks,
        "az_start": -90,
        "az_end": 90,
        "frame_start": 0,
        "frame_end": 50,
        "spacing": 5,
        "step": 1,
        "detector_params": {
            "pixel_size": [172.0, 172.0],
            "wavelength": 0.115079,
            "detector_size": [1475, 1679],
        },
    }

    path.write_text(json.dumps(recipe_data, indent=2))
    return path


# =============================================================================
# INF-1..4 — Shared test infrastructure for the M1 "true validation" test wave
# =============================================================================
# These build realistic-but-synthetic inputs at runtime (nothing is committed as
# data) so numerical/roundtrip tests can run with GSAS-II absent. See the plan
# in .claude/plans/review-and-cover-the-cozy-pancake.md.


@pytest.fixture
def real_gsas_params(tmp_path: Path) -> Any:
    """A real GSASParams (not the mock) rooted in tmp_path.

    Used by dataset roundtrip / finalize / sequence tests that need genuine
    save/load through XRD.core.io and real params serialization.
    """
    from XRD.core.data_structures import GSASParams, PeakParams, Stages

    home = tmp_path / "ws"
    home.mkdir()
    peaks = [
        PeakParams("Martensite", "211", 6.78, (6.5, 7.1)),
        PeakParams("Austenite", "200", 5.92, (5.7, 6.1)),
        PeakParams("Austenite", "220", 8.38, (8.1, 8.6)),
    ]
    return GSASParams(
        home_dir=str(home),
        images_path=str(tmp_path),
        refs_path=str(tmp_path),
        control_file="control.gpx",
        mask_file="",
        intplot_export=False,
        sample="TestSample",
        setting="Setting1",
        stage=Stages.EX,
        notes="test",
        exposure=0.5,
        active_peaks=peaks,
        azimuths=(-90, 90),
        frames=(0, 10),
        spacing=5,
        step=1,
        pixel_size=(172.0, 172.0),
        wavelength=0.115079,
        detector_size=(1475, 1679),
    )


@pytest.fixture
def make_dataset(real_gsas_params: Any) -> Any:
    """Factory: build an XRDDataset with given dims/cols and optional data.

    Usage:
        ds = make_dataset(n_peaks=2, n_frames=4, n_azimuths=6,
                          measurement_cols=["pos", "area", "d"],
                          data=<np.ndarray or None>, finalize=False)

    If ``data`` is None the dataset keeps its NaN-initialized ``_numpy_data``.
    Pass ``params=`` to override the default real_gsas_params.
    """
    from XRD.core.data_structures import XRDDataset

    def _make(
        n_peaks: int = 2,
        n_frames: int = 4,
        n_azimuths: int = 6,
        measurement_cols: list[str] | None = None,
        data: np.ndarray | None = None,
        finalize: bool = False,
        params: Any = None,
    ) -> XRDDataset:
        cols = list(measurement_cols) if measurement_cols else ["pos", "area", "d"]
        ds = XRDDataset(n_peaks, n_frames, n_azimuths, cols, params or real_gsas_params)
        if data is not None:
            arr = np.asarray(data, dtype="float32")
            expected = (n_peaks, n_frames, n_azimuths, len(cols))
            if arr.shape != expected:
                raise ValueError(f"data shape {arr.shape} != expected {expected}")
            ds._numpy_data = arr
        if finalize:
            ds.finalize()
        return ds

    return _make


@pytest.fixture
def synthetic_histogram() -> Any:
    """Factory: build one GSAS-II PWDR histogram entry as rolling/integration expect.

    Layout matches XRD/processing/rolling.py::_yobs_container —
        {"frame_index", "az_index", "hist_name",
         "hist_data": {"data": [controls_dict, [X, Yobs, Yweight, Ycalc, Ybkg, Ydiff]]}}

    Pass ``yobs=`` for an explicit intensity array, or ``peaks=[(center, amp, fwhm), ...]``
    to plant Gaussian peaks on a zero background. Yobs is index 1 of the inner list.
    """

    def _make(
        frame_index: int = 0,
        az_index: int = 0,
        n_bins: int = 50,
        x: np.ndarray | None = None,
        yobs: np.ndarray | None = None,
        peaks: list[tuple[float, float, float]] | None = None,
        hist_name: str | None = None,
    ) -> dict:
        xarr = np.linspace(4.0, 9.0, n_bins) if x is None else np.asarray(x, dtype=float)
        if yobs is None:
            y = np.zeros_like(xarr, dtype=float)
            for center, amp, fwhm in peaks or []:
                sigma = fwhm / 2.35482
                y = y + amp * np.exp(-0.5 * ((xarr - center) / sigma) ** 2)
        else:
            y = np.asarray(yobs, dtype=float)
        z = np.zeros_like(y)
        powder = [xarr, y, np.ones_like(y), z.copy(), z.copy(), z.copy()]
        return {
            "frame_index": frame_index,
            "az_index": az_index,
            "hist_name": hist_name or f"f{frame_index}_az{az_index}",
            "hist_data": {"data": [{}, powder]},
        }

    return _make


@pytest.fixture
def assert_dataset_roundtrip() -> Any:
    """Factory: save an XRDDataset to zarr, reload it, and assert full fidelity.

    Checks shape, dtype, NaN-mask (elementwise), finite values, col_idx,
    measurement_cols, and that the reloaded dataset is usable (get_peak computes).
    Returns the reloaded dataset for further per-test assertions.
    """
    from XRD.core.data_structures import XRDDataset

    def _assert(ds: Any, save_dir: Any) -> Any:
        if ds.data is None:
            ds.finalize()
        original = ds.data.compute()

        path = str(save_dir)
        ds.save(path)
        loaded = XRDDataset.load(path, ds.params)
        reloaded = loaded.data.compute()

        assert reloaded.shape == original.shape, "shape changed across roundtrip"
        assert reloaded.dtype == original.dtype, f"dtype {reloaded.dtype} != {original.dtype}"
        # NaN sentinel must survive zarr codecs exactly.
        np.testing.assert_array_equal(np.isnan(reloaded), np.isnan(original))
        finite = ~np.isnan(original)
        np.testing.assert_array_almost_equal(reloaded[finite], original[finite], decimal=5)
        assert loaded.col_idx == ds.col_idx
        assert loaded.measurement_cols == ds.measurement_cols
        # Reloaded dataset is genuinely usable, not just structurally present.
        _ = loaded.get_peak(0).compute()
        return loaded

    return _assert
