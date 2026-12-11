# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
GSAS-II Integration Tests
=========================

Real integration tests using actual GSAS-II binaries and the Dummy dataset.
These tests verify PRISMA's core XRD processing pipeline works correctly
by calling real GSAS-II functions on real diffraction data.

Test Data (Example_Data/ folder — committed to repo):
    Example_Data/
    ├── Sample_Image.tif         (single sample frame)
    ├── Reference_Image.tif      (single reference frame)
    ├── Precalibration.imctrl    (CeO2 calibrant, λ=0.1729 Å)
    └── Mask-Broken.immask       (transposed shape — fixed upstream in GSAS-II)

Run with: pytest tests/test_gsas_integration.py -v --tb=short --no-cov
Skip these tests with: pytest tests/ -v --ignore=tests/test_gsas_integration.py
"""

from __future__ import annotations

import copy
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# =============================================================================
# Test Data Paths (Dummy dataset)
# =============================================================================

DUMMY_DIR = Path(__file__).parent.parent / "Example_Data"
SAMPLE_IMAGE = DUMMY_DIR / "Sample_Image.tif"
REFERENCE_IMAGE = DUMMY_DIR / "Reference_Image.tif"
CONTROL_FILE = DUMMY_DIR / "Precalibration.imctrl"

# =============================================================================
# Skip Conditions
# =============================================================================


def _configure_gsas_path() -> bool:
    """Configure GSAS-II path if not already configured."""
    try:
        import G2script

        return True
    except ImportError:
        pass

    try:
        from GSASII import GSASIIscriptable

        return True
    except ImportError:
        pass

    gsas_dir = os.environ.get("GSAS2DIR")
    if gsas_dir and os.path.exists(gsas_dir):
        if gsas_dir not in sys.path:
            sys.path.insert(0, gsas_dir)
        try:
            from GSASII import GSASIIscriptable

            return True
        except ImportError:
            pass

    known_paths = [
        r"C:\GSAS-II",
        os.path.expanduser("~/GSAS-II"),
    ]

    for path in known_paths:
        if os.path.exists(path):
            if path not in sys.path:
                sys.path.insert(0, path)
            os.environ["GSAS2DIR"] = path
            try:
                from GSASII import GSASIIscriptable

                return True
            except ImportError:
                if path in sys.path:
                    sys.path.remove(path)

    return False


def _gsas_binaries_available() -> bool:
    """Check if GSAS-II Fortran binaries are compiled (fmask, pypowder, etc)."""
    if not _configure_gsas_path():
        return False
    try:
        from GSASII import GSASIIpath

        GSASIIpath.SetBinaryPath()
        if GSASIIpath.binaryPath and GSASIIpath.binaryPath not in sys.path:
            sys.path.insert(0, GSASIIpath.binaryPath)
        import fmask

        return True
    except (ImportError, AttributeError):
        return False


# Combined gate: requires compiled GSAS-II + Dummy dataset.
# Applied as `@requires_gsas_and_dummy` (no parens) on every real-GSAS test. It
# stacks two marks so a single definition covers all sites:
#   - `gsas`  → lets CI deselect with `-m "not gsas"` (the shell runner has no GSAS-II)
#   - `skipif`→ still skips cleanly if the marker is ever selected without GSAS present
_gsas_unavailable = not (_gsas_binaries_available() and SAMPLE_IMAGE.exists())


def requires_gsas_and_dummy(func):
    """Mark a test as requiring real GSAS-II + Dummy data (gsas marker + skipif)."""
    func = pytest.mark.gsas(func)
    func = pytest.mark.skipif(
        _gsas_unavailable,
        reason="Requires compiled GSAS-II binaries and Dummy test data",
    )(func)
    return func


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture(scope="module")
def gsas_params():
    """Create GSASParams configured for Dummy dataset (1 frame, 2 azimuthal bins)."""
    if not (_gsas_binaries_available() and SAMPLE_IMAGE.exists()):
        pytest.skip("GSAS-II binaries or Dummy data not available")

    from XRD.core.data_structures import GSASParams, PeakParams, Stages

    output_dir = tempfile.mkdtemp(prefix="prisma_test_")

    # Create temp dirs with copies of the images (GSAS-II needs a directory)
    sample_dir = os.path.join(output_dir, "samples")
    refs_dir = os.path.join(output_dir, "refs")
    os.makedirs(sample_dir)
    os.makedirs(refs_dir)
    shutil.copy2(str(SAMPLE_IMAGE), sample_dir)
    shutil.copy2(str(REFERENCE_IMAGE), refs_dir)

    test_peak = PeakParams(
        name="Martensite_211", miller_index="211", position=6.78, limits=(6.5, 7.1)
    )

    params = GSASParams(
        home_dir=output_dir,
        images_path=sample_dir,
        refs_path=refs_dir,
        control_file=str(CONTROL_FILE),
        mask_file="",
        mask_threshold_min=0,
        mask_threshold_max=1_000_000,
        intplot_export=False,
        sample="Dummy",
        setting="test",
        stage=Stages.EX,
        notes="Integration test with Dummy dataset",
        exposure="0.5",
        active_peaks=[test_peak],
        azimuths=(-90, 90),
        frames=(0, 1),
        spacing=90,  # 2 azimuthal bins
        step=1,
        pixel_size=(172.0, 172.0),
        wavelength=0.1729,
        detector_size=(1475, 1679),
    )

    yield params

    shutil.rmtree(output_dir, ignore_errors=True)


@pytest.fixture(scope="module")
def g2script():
    """Import and return the G2script/GSASIIscriptable module."""
    if not _gsas_binaries_available():
        pytest.skip("GSAS-II binaries not available")
    from GSASII import GSASIIscriptable as G2script

    G2script.SetPrintLevel("none")
    return G2script


@pytest.fixture(scope="module")
def sample_frame():
    """Return an ImageFrameInfo for the sample image."""
    if not SAMPLE_IMAGE.exists():
        pytest.skip("Dummy sample image not available")
    from XRD.core.image_loader import ImageFrameInfo

    return ImageFrameInfo(
        file_path=str(SAMPLE_IMAGE),
        frame_index=0,
        file_frame_index=0,
        is_multiframe=False,
        metadata={},
    )


@pytest.fixture(scope="module")
def reference_frame():
    """Return an ImageFrameInfo for the reference image."""
    if not REFERENCE_IMAGE.exists():
        pytest.skip("Dummy reference image not available")
    from XRD.core.image_loader import ImageFrameInfo

    return ImageFrameInfo(
        file_path=str(REFERENCE_IMAGE),
        frame_index=0,
        file_frame_index=0,
        is_multiframe=False,
        metadata={},
    )


@pytest.fixture(scope="module")
def initialized_image(g2script, gsas_params):
    """Create a GSAS-II project and initialize it with the sample image.

    Returns (project, image) tuple.
    """
    from XRD.core.gsas_processing import initialize_project

    project = g2script.G2Project(newgpx="test_init.gpx")
    image = initialize_project(project, gsas_params, str(SAMPLE_IMAGE))
    return project, image


@pytest.fixture(scope="module")
def integrated_histograms(initialized_image):
    """Integrate the sample image, returning histogram data dicts."""
    from XRD.core.gsas_processing import _do_integration

    _, image = initialized_image
    histograms = _do_integration(image, frame_index=0)
    return histograms


# =============================================================================
# Test Classes — Real GSAS-II Pipeline
# =============================================================================


class TestInitializeProject:
    """Test initialize_project() with real GSAS-II and real image."""

    @requires_gsas_and_dummy
    def test_returns_image_object(self, initialized_image) -> None:
        """initialize_project() returns a GSAS-II image object."""
        _, image = initialized_image
        assert image is not None

    @requires_gsas_and_dummy
    def test_image_has_controls(self, initialized_image) -> None:
        """Image has controls loaded from .imctrl file."""
        _, image = initialized_image
        controls = image.data.get("Image Controls", {})
        assert controls, "Image controls not loaded"
        # Verify wavelength from Precalibration.imctrl
        assert abs(controls.get("wavelength", 0) - 0.1729) < 0.001

    @requires_gsas_and_dummy
    def test_pixel_size_set(self, initialized_image) -> None:
        """Pixel size is set from params."""
        _, image = initialized_image
        controls = image.data.get("Image Controls", {})
        pixel_size = controls.get("pixelSize", [])
        assert len(pixel_size) == 2
        assert abs(pixel_size[0] - 172.0) < 0.1

    @requires_gsas_and_dummy
    def test_masks_applied(self, initialized_image) -> None:
        """Threshold masks are applied."""
        _, image = initialized_image
        masks = image.data.get("Masks", {})
        thresholds = masks.get("Thresholds", [])
        assert thresholds, "Thresholds not applied"
        # User thresholds should be [0, 1_000_000]
        assert thresholds[1][0] == 0
        assert thresholds[1][1] == 1_000_000

    @requires_gsas_and_dummy
    def test_two_theta_limits_set(self, initialized_image) -> None:
        """2θ limits are set from peak limits."""
        _, image = initialized_image
        controls = image.data.get("Image Controls", {})
        io_tth = controls.get("IOtth", [])
        assert len(io_tth) == 2
        # Limits should be peak limits ± 1: (6.5-1, 7.1+1) = (5.5, 8.1)
        assert io_tth[0] < 6.5  # lower than peak min
        assert io_tth[1] > 7.1  # higher than peak max

    @requires_gsas_and_dummy
    def test_azimuthal_bins_set(self, initialized_image) -> None:
        """Azimuthal output bins are set correctly (2 bins for 180°/90°)."""
        _, image = initialized_image
        controls = image.data.get("Image Controls", {})
        n_azimuths = controls.get("outAzimuths", 0)
        assert n_azimuths == 2, f"Expected 2 azimuthal bins, got {n_azimuths}"

    @requires_gsas_and_dummy
    def test_partial_integration_set(self, initialized_image) -> None:
        """fullIntegrate is False for partial azimuth range."""
        _, image = initialized_image
        controls = image.data.get("Image Controls", {})
        assert controls.get("fullIntegrate") is False
        lr_az = controls.get("LRazimuth", [])
        assert lr_az == (-90, 90) or lr_az == [-90, 90]


class TestDoIntegration:
    """Test _do_integration() with real image data."""

    @requires_gsas_and_dummy
    def test_returns_histogram_list(self, integrated_histograms) -> None:
        """Integration returns a list of histogram dicts."""
        assert isinstance(integrated_histograms, list)
        assert (
            len(integrated_histograms) == 2
        ), f"Expected 2 azimuthal bins, got {len(integrated_histograms)}"

    @requires_gsas_and_dummy
    def test_histogram_has_required_keys(self, integrated_histograms) -> None:
        """Each histogram dict has frame_index, az_index, hist_name, hist_data."""
        for hist in integrated_histograms:
            assert "frame_index" in hist
            assert "az_index" in hist
            assert "hist_name" in hist
            assert "hist_data" in hist

    @requires_gsas_and_dummy
    def test_histogram_name_starts_with_pwdr(self, integrated_histograms) -> None:
        """GSAS-II histogram names start with 'PWDR '."""
        for hist in integrated_histograms:
            assert hist["hist_name"].startswith(
                "PWDR "
            ), f"Unexpected histogram name: {hist['hist_name']}"

    @requires_gsas_and_dummy
    def test_azimuth_indices_are_sequential(self, integrated_histograms) -> None:
        """Azimuth indices are 0, 1, ... for each bin."""
        az_indices = [h["az_index"] for h in integrated_histograms]
        assert az_indices == [0, 1]

    @requires_gsas_and_dummy
    def test_hist_data_contains_xobs_yobs(self, integrated_histograms, g2script) -> None:
        """Histogram data can be used to extract X (2θ) and Yobs arrays."""
        hist = integrated_histograms[0]
        # Reconstruct histogram to extract data
        project = g2script.G2Project(newgpx="test_extract.gpx")
        project.data[hist["hist_name"]] = hist["hist_data"]
        histo = project.histogram(hist["hist_name"])

        two_theta = np.array(histo.getdata("X"))
        yobs = np.array(histo.getdata("Yobs"))

        assert len(two_theta) > 0, "No 2θ data"
        assert len(yobs) > 0, "No Yobs data"
        assert len(two_theta) == len(yobs)
        # 2θ should be in a reasonable range for our peak (around 2.5-9.5° from imctrl)
        assert two_theta.min() >= 0
        assert two_theta.max() <= 15


class TestFitSingleHistogram:
    """Test _fit_single_histogram() with real histogram data."""

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_returns_result_dict(self, integrated_histograms, gsas_params, g2script) -> None:
        """_fit_single_histogram returns a dict with expected keys."""
        from XRD.core.gsas_processing import _fit_single_histogram

        hist = integrated_histograms[0]
        project = g2script.G2Project(newgpx="test_fit.gpx")

        result = _fit_single_histogram(
            hist_name=hist["hist_name"],
            hist_data=copy.deepcopy(hist["hist_data"]),
            params=gsas_params,
            reference_peaks=None,
            az_index=hist["az_index"],
            frame_index=0,
            project=project,
            active_peaks=gsas_params.get_active_peak_positions(),
        )

        assert result is not None, "Fit returned None (failed)"
        assert "frame_index" in result
        assert "az_index" in result
        assert "peak_results" in result
        assert "two_theta" in result
        assert "yobs" in result
        assert "converged_peaks" in result

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_peak_position_near_expected(
        self, integrated_histograms, gsas_params, g2script
    ) -> None:
        """Fitted peak position should be near 6.78° (Martensite 211)."""
        from XRD.core.gsas_processing import _fit_single_histogram

        hist = integrated_histograms[0]
        project = g2script.G2Project(newgpx="test_fit_pos.gpx")

        result = _fit_single_histogram(
            hist_name=hist["hist_name"],
            hist_data=copy.deepcopy(hist["hist_data"]),
            params=gsas_params,
            reference_peaks=None,
            az_index=0,
            frame_index=0,
            project=project,
            active_peaks=gsas_params.get_active_peak_positions(),
        )

        assert result is not None
        assert len(result["peak_results"]) == 1

        peak_df = result["peak_results"][0]
        assert "pos" in peak_df.columns or "pos" in peak_df.index
        pos = peak_df["pos"].values[0] if "pos" in peak_df.columns else peak_df["pos"]
        # Position should be within ±0.5° of the expected 6.78°
        assert abs(pos - 6.78) < 0.5, f"Peak position {pos} too far from expected 6.78°"

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_peak_area_positive(self, integrated_histograms, gsas_params, g2script) -> None:
        """Fitted peak area should be positive."""
        from XRD.core.gsas_processing import _fit_single_histogram

        hist = integrated_histograms[0]
        project = g2script.G2Project(newgpx="test_fit_area.gpx")

        result = _fit_single_histogram(
            hist_name=hist["hist_name"],
            hist_data=copy.deepcopy(hist["hist_data"]),
            params=gsas_params,
            reference_peaks=None,
            az_index=0,
            frame_index=0,
            project=project,
            active_peaks=gsas_params.get_active_peak_positions(),
        )

        assert result is not None
        peak_df = result["peak_results"][0]
        area = peak_df["area"].values[0] if "area" in peak_df.columns else peak_df["area"]
        assert area > 0, f"Peak area should be positive, got {area}"

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_converged_peaks_have_valid_shape(
        self, integrated_histograms, gsas_params, g2script
    ) -> None:
        """Converged peak list should have [pos, area, sigma, gamma] per peak."""
        from XRD.core.gsas_processing import _fit_single_histogram

        hist = integrated_histograms[0]
        project = g2script.G2Project(newgpx="test_fit_converged.gpx")

        result = _fit_single_histogram(
            hist_name=hist["hist_name"],
            hist_data=copy.deepcopy(hist["hist_data"]),
            params=gsas_params,
            reference_peaks=None,
            az_index=0,
            frame_index=0,
            project=project,
            active_peaks=gsas_params.get_active_peak_positions(),
        )

        assert result is not None
        converged = result["converged_peaks"]
        assert len(converged) == 1, f"Expected 1 peak, got {len(converged)}"
        # Each peak is [pos, area, sigma, gamma]
        assert len(converged[0]) == 4, f"Expected 4 values per peak, got {len(converged[0])}"
        pos, area, sigma, gamma = converged[0]
        assert np.isfinite(pos)
        assert np.isfinite(area) and area > 0
        assert np.isfinite(sigma) and sigma >= 0
        assert np.isfinite(gamma) and gamma >= 0


class TestProcessFrameBatch:
    """Test process_frame_batch() with real frame data."""

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_single_frame_batch(self, gsas_params, sample_frame) -> None:
        """process_frame_batch with 1 frame returns expected structure."""
        from XRD.core.gsas_processing import process_frame_batch

        results = process_frame_batch(
            batch=[sample_frame],
            params=gsas_params,
            reference_peaks=None,
            references_d=None,
        )

        assert len(results) == 1
        result = results[0]
        assert "peaks" in result
        assert "powder" in result
        assert "frame_index" in result
        assert result["frame_index"] == 0

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_peaks_are_dataframes(self, gsas_params, sample_frame) -> None:
        """Each peak result should be a DataFrame with pos/area columns."""
        from XRD.core.gsas_processing import process_frame_batch

        results = process_frame_batch(
            batch=[sample_frame],
            params=gsas_params,
            reference_peaks=None,
        )

        result = results[0]
        assert len(result["peaks"]) == 1  # 1 active peak

        peak_df = result["peaks"][0]
        assert isinstance(peak_df, pd.DataFrame)
        assert not peak_df.empty
        assert "pos" in peak_df.columns
        assert "area" in peak_df.columns

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_two_azimuthal_bins(self, gsas_params, sample_frame) -> None:
        """With spacing=90 over 180°, each peak DataFrame should have 2 rows."""
        from XRD.core.gsas_processing import process_frame_batch

        results = process_frame_batch(
            batch=[sample_frame],
            params=gsas_params,
            reference_peaks=None,
        )

        peak_df = results[0]["peaks"][0]
        assert len(peak_df) == 2, f"Expected 2 azimuthal bins in peak DataFrame, got {len(peak_df)}"

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_powder_data_present(self, gsas_params, sample_frame) -> None:
        """Powder pattern data should be returned."""
        from XRD.core.gsas_processing import process_frame_batch

        results = process_frame_batch(
            batch=[sample_frame],
            params=gsas_params,
            reference_peaks=None,
        )

        powder = results[0]["powder"]
        assert "two_theta" in powder
        assert "avg_yobs" in powder
        assert len(powder["two_theta"]) > 0


class TestSingleFrameFit:
    """Test single-frame fitting via process_frame_batch() (the live path)."""

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_returns_dict_with_peaks(self, gsas_params, sample_frame) -> None:
        """A single-frame batch returns a per-frame dict with 'peaks'."""
        from XRD.core.gsas_processing import process_frame_batch

        results = process_frame_batch(
            batch=[sample_frame],
            params=gsas_params,
            reference_peaks=None,
        )

        assert len(results) == 1
        result = results[0]
        assert isinstance(result, dict)
        assert "peaks" in result
        assert isinstance(result["peaks"], list)
        assert len(result["peaks"]) == 1  # 1 peak

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_peak_values_physically_reasonable(self, gsas_params, sample_frame) -> None:
        """Peak values should be physically reasonable."""
        from XRD.core.gsas_processing import process_frame_batch

        results = process_frame_batch(
            batch=[sample_frame],
            params=gsas_params,
            reference_peaks=None,
        )

        peak_df = results[0]["peaks"][0]
        assert isinstance(peak_df, pd.DataFrame)

        # Position near 6.78°
        if "pos" in peak_df.columns:
            positions = peak_df["pos"].values
            for pos in positions:
                assert 5.5 < pos < 8.0, f"Peak position {pos} outside reasonable range"

        # d-spacing should be physically reasonable (Å)
        if "d" in peak_df.columns:
            d_values = peak_df["d"].values
            for d in d_values:
                if np.isfinite(d):
                    assert 0.5 < d < 5.0, f"d-spacing {d} outside reasonable range"


class TestReferenceWarmStart:
    """Test processing with reference values (warm-start)."""

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_reference_then_sample(self, gsas_params, sample_frame, reference_frame) -> None:
        """Process reference first, then use reference values for sample."""
        from XRD.core.gsas_processing import process_frame_batch

        # Process reference frame (cold start)
        ref_results = process_frame_batch(
            batch=[reference_frame],
            params=gsas_params,
            reference_peaks=None,
        )

        assert len(ref_results) == 1
        ref_result = ref_results[0]
        ref_peak_df = ref_result["peaks"][0]
        assert not ref_peak_df.empty

        # Build reference_peaks dict from reference result
        n_peaks = 1
        n_azimuths = 2
        reference_peaks = {
            "pos": np.zeros((n_peaks, n_azimuths)),
            "area": np.zeros((n_peaks, n_azimuths)),
            "sigma": np.zeros((n_peaks, n_azimuths)),
            "gamma": np.zeros((n_peaks, n_azimuths)),
        }

        for az_idx in range(min(len(ref_peak_df), n_azimuths)):
            row = ref_peak_df.iloc[az_idx]
            reference_peaks["pos"][0, az_idx] = row["pos"]
            reference_peaks["area"][0, az_idx] = row["area"]
            reference_peaks["sigma"][0, az_idx] = row.get("sigma", 1.0)
            reference_peaks["gamma"][0, az_idx] = row.get("gamma", 1.0)

        # Process sample frame with warm start
        sample_results = process_frame_batch(
            batch=[sample_frame],
            params=gsas_params,
            reference_peaks=reference_peaks,
        )

        assert len(sample_results) == 1
        sample_peak_df = sample_results[0]["peaks"][0]
        assert not sample_peak_df.empty

        # Warm-started peak should also be near expected position
        sample_pos = sample_peak_df["pos"].values[0]
        assert (
            abs(sample_pos - 6.78) < 0.5
        ), f"Warm-started peak position {sample_pos} too far from expected"


# =============================================================================
# Local Executor for end-to-end pipeline test
# =============================================================================


class LocalExecutor:
    """Sequential executor for testing — runs everything in-process."""

    def get_worker_count(self):
        return 1

    def map(self, func, iterable, *args, **kwargs):
        # Accept and ignore executor kwargs (total_frames, max_in_flight, …) so this
        # stub stays compatible with the real executor API in XRD.core.pipeline.
        return [func(item) for item in iterable]

    def scatter_map(self, func, batches, shared_data=None, **kwargs):
        if shared_data:
            return [func(batch, **shared_data) for batch in batches]
        return [func(batch) for batch in batches]

    def close(self):
        pass


# =============================================================================
# Full Pipeline Test — fit_images() end-to-end
# =============================================================================


class TestFitImagesPipeline:
    """Test the full fit_images() pipeline: reference → sample → XRDDataset."""

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_fit_images_end_to_end(self, gsas_params) -> None:
        """Full pipeline: discover refs, process refs, average, process samples, build dataset."""
        import dask.array as da

        from XRD.core.data_structures import XRDDataset
        from XRD.core.gsas_processing import fit_images

        executor = LocalExecutor()
        dataset = fit_images(gsas_params, executor, dispatch_mode="frame")
        executor.close()

        # Dataset returned
        assert isinstance(dataset, XRDDataset)

        # Correct shape: 1 peak × 1 frame × 2 azimuths
        assert dataset.n_peaks == 1
        assert dataset.n_frames == 1
        assert dataset.n_azimuths == 2

        # Data is finalized (dask array)
        assert isinstance(dataset.data, da.Array)

        # Reference values populated
        assert dataset.reference_values is not None
        assert "pos" in dataset.reference_values
        assert "area" in dataset.reference_values
        assert "d" in dataset.reference_values
        assert dataset.reference_d is not None

        # Extract peak data and verify physically reasonable values
        data_np = dataset.data.compute()
        pos_idx = dataset.col_idx.get("pos")
        area_idx = dataset.col_idx.get("area")
        d_idx = dataset.col_idx.get("d")

        assert pos_idx is not None, "pos column missing from dataset"

        # Check peak positions (peak 0, frame 0, all azimuths).
        # Skip unfilled bins (0) and suppressed/absent peaks (NaN — the documented
        # missing-data sentinel for a peak that failed presence validation).
        for az in range(2):
            pos_val = data_np[0, 0, az, pos_idx]
            if pos_val != 0 and np.isfinite(pos_val):
                assert (
                    5.5 < pos_val < 8.0
                ), f"Peak position {pos_val} at azimuth {az} outside reasonable range"

        # Check area is positive
        if area_idx is not None:
            for az in range(2):
                area_val = data_np[0, 0, az, area_idx]
                if area_val != 0 and np.isfinite(area_val):
                    assert area_val > 0, f"Peak area {area_val} should be positive"

        # Check d-spacing physically reasonable
        if d_idx is not None:
            for az in range(2):
                d_val = data_np[0, 0, az, d_idx]
                if d_val != 0 and np.isfinite(d_val):
                    assert 0.5 < d_val < 5.0, f"d-spacing {d_val} outside reasonable range"

        # Strain column exists
        assert "strain" in dataset.col_idx, "strain column not computed"
        strain_idx = dataset.col_idx["strain"]
        strain_vals = data_np[0, 0, :, strain_idx]
        # With same image for ref and sample, strain should be near zero
        for val in strain_vals:
            if val != 0 and np.isfinite(val):
                assert abs(val) < 0.05, f"Strain {val} unexpectedly large for same-image ref/sample"

        # Delta columns computed
        assert "delta d" in dataset.col_idx, "delta d not computed"
        assert "delta pos" in dataset.col_idx, "delta pos not computed"

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_fit_images_dataset_save_load(self, gsas_params) -> None:
        """Dataset from fit_images() survives zarr save/load round-trip."""
        from XRD.core.data_structures import XRDDataset
        from XRD.core.gsas_processing import fit_images

        executor = LocalExecutor()
        dataset = fit_images(gsas_params, executor, dispatch_mode="frame")
        executor.close()

        # Save
        save_dir = os.path.join(gsas_params.home_dir, "test_roundtrip")
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, "test_dataset.zarr")
        dataset.save(save_path)

        # Load
        loaded = XRDDataset.load(save_path, gsas_params)

        # Compare shapes
        assert loaded.n_peaks == dataset.n_peaks
        assert loaded.n_frames == dataset.n_frames
        assert loaded.n_azimuths == dataset.n_azimuths

        # Compare actual data
        orig_data = dataset.data.compute()
        loaded_data = loaded.data.compute()
        np.testing.assert_array_almost_equal(orig_data, loaded_data, decimal=4)


# =============================================================================
# Azimuthal-Mode Tests (integrate_batch, fit_histogram_batch, reassemble)
# =============================================================================


class TestIntegrateBatch:
    """Test integrate_batch() — Phase 1 worker for azimuthal dispatch."""

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_returns_histograms_and_no_errors(self, gsas_params, sample_frame) -> None:
        """integrate_batch returns dict with 'histograms' list and empty 'errors'."""
        from XRD.core.gsas_processing import integrate_batch

        result = integrate_batch([sample_frame], params=gsas_params)
        assert isinstance(result, dict)
        assert "histograms" in result
        assert len(result["histograms"]) == 2  # 2 azimuthal bins
        assert len(result.get("errors", [])) == 0

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_histogram_entries_have_required_keys(self, gsas_params, sample_frame) -> None:
        """Each histogram dict has frame_index, az_index, hist_name, hist_data."""
        from XRD.core.gsas_processing import integrate_batch

        result = integrate_batch([sample_frame], params=gsas_params)
        for h in result["histograms"]:
            assert "frame_index" in h
            assert "az_index" in h
            assert "hist_name" in h
            assert "hist_data" in h


class TestFitHistogramBatch:
    """Test fit_histogram_batch() — Phase 2 worker for azimuthal dispatch."""

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_cold_start_returns_results(self, gsas_params, sample_frame) -> None:
        """fit_histogram_batch with cold start returns fit results."""
        from XRD.core.gsas_processing import fit_histogram_batch, integrate_batch

        int_result = integrate_batch([sample_frame], params=gsas_params)
        fit_results = fit_histogram_batch(
            int_result["histograms"], params=gsas_params, reference_peaks=None
        )
        assert isinstance(fit_results, list)
        assert len(fit_results) == 2  # 2 histograms
        for r in fit_results:
            assert r is not None
            assert "peak_results" in r
            assert "converged_peaks" in r

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_bootstrap_chaining(self, gsas_params, sample_frame) -> None:
        """Second histogram uses converged peaks from first (bootstrap)."""
        from XRD.core.gsas_processing import fit_histogram_batch, integrate_batch

        int_result = integrate_batch([sample_frame], params=gsas_params)
        fit_results = fit_histogram_batch(
            int_result["histograms"], params=gsas_params, reference_peaks=None
        )
        # Both should converge (bootstrap chains from first to second)
        assert all(r is not None for r in fit_results)
        assert all(len(r["converged_peaks"]) == 1 for r in fit_results)


class TestReassembleFrameResultsIntegration:
    """Test _reassemble_frame_results() with real histogram data."""

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_reassembles_from_histogram_results(self, gsas_params, sample_frame) -> None:
        """Histogram-level results reassemble into frame-level results."""
        from XRD.core.gsas_processing import (
            _reassemble_frame_results,
            fit_histogram_batch,
            integrate_batch,
        )

        int_result = integrate_batch([sample_frame], params=gsas_params)
        fit_results = fit_histogram_batch(
            int_result["histograms"], params=gsas_params, reference_peaks=None
        )
        # _reassemble_frame_results expects list of batches (list of lists)
        frame_results = _reassemble_frame_results([fit_results], gsas_params)
        assert len(frame_results) == 1  # 1 frame
        result = frame_results[0]
        assert "peaks" in result
        assert "powder" in result
        assert len(result["peaks"]) == 1  # 1 peak
        assert isinstance(result["peaks"][0], pd.DataFrame)
        assert not result["peaks"][0].empty

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_reassembled_has_two_azimuth_rows(self, gsas_params, sample_frame) -> None:
        """Reassembled peak DataFrame should have 2 rows (2 azimuthal bins)."""
        from XRD.core.gsas_processing import (
            _reassemble_frame_results,
            fit_histogram_batch,
            integrate_batch,
        )

        int_result = integrate_batch([sample_frame], params=gsas_params)
        fit_results = fit_histogram_batch(
            int_result["histograms"], params=gsas_params, reference_peaks=None
        )
        frame_results = _reassemble_frame_results([fit_results], gsas_params)
        peak_df = frame_results[0]["peaks"][0]
        assert len(peak_df) == 2, f"Expected 2 azimuthal rows, got {len(peak_df)}"


class TestFitImagesAzimuthalMode:
    """Test fit_images() with azimuthal dispatch (workers > 2× frames)."""

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_azimuthal_dispatch_produces_dataset(self, gsas_params) -> None:
        """fit_images with enough workers triggers azimuthal dispatch."""
        from XRD.core.data_structures import XRDDataset
        from XRD.core.gsas_processing import fit_images

        class ThreeWorkerExecutor(LocalExecutor):
            def get_worker_count(self):
                return 3  # > 2× 1 frame → azimuthal mode

        executor = ThreeWorkerExecutor()
        dataset = fit_images(gsas_params, executor, dispatch_mode="auto")
        executor.close()

        assert isinstance(dataset, XRDDataset)
        assert dataset.n_peaks == 1
        assert dataset.n_frames == 1
        assert dataset.n_azimuths == 2

        # Verify data is populated
        data_np = dataset.data.compute()
        pos_idx = dataset.col_idx.get("pos")
        assert pos_idx is not None
        # At least one azimuth should have a non-zero position
        pos_vals = data_np[0, 0, :, pos_idx]
        assert np.any(pos_vals != 0), "No peak positions found in azimuthal mode"


# =============================================================================
# Integration-Only Pipeline + Load-or-Process
# =============================================================================


class TestIntegrateImages:
    """Test integrate_images() — pure integration, no peak fitting."""

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_returns_powder_data(self, gsas_params) -> None:
        """integrate_images returns list of powder pattern frame dicts."""
        from XRD.core.gsas_processing import integrate_images

        executor = LocalExecutor()
        results = integrate_images(gsas_params, executor)
        executor.close()

        assert isinstance(results, list)
        assert len(results) >= 1  # at least 1 frame
        # Each frame is a list of azimuthal dicts
        frame_data = results[0]
        assert isinstance(frame_data, list)
        assert len(frame_data) == 2  # 2 azimuthal bins

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_powder_data_has_arrays(self, gsas_params) -> None:
        """Each azimuthal dict has two_theta and intensity arrays."""
        from XRD.core.gsas_processing import integrate_images

        executor = LocalExecutor()
        results = integrate_images(gsas_params, executor)
        executor.close()

        for az_dict in results[0]:
            assert "two_theta" in az_dict
            assert "intensity" in az_dict
            assert len(az_dict["two_theta"]) > 0
            assert len(az_dict["intensity"]) > 0


class TestLoadOrProcessData:
    """Test load_or_process_data() — the top-level entry point."""

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_processes_when_force_reprocess(self, gsas_params) -> None:
        """load_or_process_data processes fresh when force_reprocess=True."""
        from XRD.core.data_structures import XRDDataset
        from XRD.core.gsas_processing import load_or_process_data

        executor = LocalExecutor()
        dataset = load_or_process_data(
            gsas_params, recipe_name="test_recipe", executor=executor, force_reprocess=True
        )

        assert isinstance(dataset, XRDDataset)
        assert dataset.n_peaks == 1
        assert dataset.n_frames == 1
        assert hasattr(dataset, "processing_timestamp")

    @requires_gsas_and_dummy
    @pytest.mark.slow
    def test_loads_cached_data(self, gsas_params) -> None:
        """load_or_process_data loads from cache when data exists."""
        from XRD.core.data_structures import XRDDataset
        from XRD.core.gsas_processing import load_or_process_data

        executor = LocalExecutor()

        # First call: process and save
        dataset1 = load_or_process_data(
            gsas_params, recipe_name="test_cache", executor=executor, force_reprocess=True
        )
        assert isinstance(dataset1, XRDDataset)

        # Second call: should load from cache (force_reprocess=False)
        dataset2 = load_or_process_data(
            gsas_params, recipe_name="test_cache", executor=executor, force_reprocess=False
        )
        assert isinstance(dataset2, XRDDataset)
        assert dataset2.n_peaks == dataset1.n_peaks


# =============================================================================
# Mask Handling Tests
# =============================================================================

BROKEN_MASK = DUMMY_DIR / "Mask-Broken.immask"


def _assert_mask_fit_quality(histograms, params, g2script, gpx_name):
    """Fit first histogram and assert peak values are realistic."""
    from XRD.core.gsas_processing import _fit_single_histogram

    hist = histograms[0]
    project = g2script.G2Project(newgpx=gpx_name)

    result = _fit_single_histogram(
        hist_name=hist["hist_name"],
        hist_data=copy.deepcopy(hist["hist_data"]),
        params=params,
        reference_peaks=None,
        az_index=hist["az_index"],
        frame_index=0,
        project=project,
        active_peaks=params.get_active_peak_positions(),
    )

    assert result is not None, "Fit returned None"
    assert np.any(np.array(result["yobs"]) != 0), "yobs is all zeros — mask blanked the image"

    peak_df = result["peak_results"][0]
    pos = peak_df["pos"].values[0]
    area = peak_df["area"].values[0]
    sigma = peak_df["sigma"].values[0]
    gamma = peak_df["gamma"].values[0]

    assert abs(pos - 6.78) < 0.5, f"pos={pos} too far from 6.78°"
    assert area > 0, f"area={area} should be positive"
    assert np.isfinite(sigma) and sigma >= 0, f"sigma={sigma} invalid"
    assert np.isfinite(gamma) and gamma >= 0, f"gamma={gamma} invalid"


class TestMaskHandling:
    """Test that mask loading paths work correctly and produce valid fits."""

    @requires_gsas_and_dummy
    def test_threshold_masking_works(self, initialized_image) -> None:
        """Threshold-based masking applies without error (our recommended path)."""
        _, image = initialized_image
        masks = image.data.get("Masks", {})
        thresholds = masks.get("Thresholds", [])
        assert thresholds, "Threshold masking was not applied"

    @requires_gsas_and_dummy
    def test_immask_integration_succeeds(self, g2script, gsas_params) -> None:
        """Loading a .immask file and integrating succeeds.

        Previously the Mask-Broken.immask (transposed shape) caused a crash during
        integration. Fixed upstream in GSAS-II — verify it stays working.
        """
        from XRD.core.data_structures import GSASParams, PeakParams, Stages
        from XRD.core.gsas_processing import _do_integration, initialize_project

        if not BROKEN_MASK.exists():
            pytest.skip("Mask file not available")

        output_dir = os.path.join(gsas_params.home_dir, "mask_test")
        os.makedirs(output_dir, exist_ok=True)

        mask_params = GSASParams(
            home_dir=output_dir,
            images_path=gsas_params.images_path,
            refs_path=gsas_params.refs_path,
            control_file=str(CONTROL_FILE),
            mask_file=str(BROKEN_MASK),
            intplot_export=False,
            sample="Dummy",
            setting="test",
            stage=Stages.EX,
            notes="Mask test",
            exposure="0.5",
            active_peaks=[
                PeakParams(name="Test", miller_index="211", position=6.78, limits=(6.5, 7.1))
            ],
            azimuths=(-90, 90),
            frames=(0, 1),
            spacing=90,
            step=1,
            pixel_size=(172.0, 172.0),
            wavelength=0.1729,
            detector_size=(1475, 1679),
        )

        project = g2script.G2Project(newgpx="test_broken_mask.gpx")
        image = initialize_project(project, mask_params, str(SAMPLE_IMAGE))

        histograms = _do_integration(image, frame_index=0)
        assert len(histograms) == 2

        _assert_mask_fit_quality(histograms, mask_params, g2script, "test_immask_fit.gpx")

    @requires_gsas_and_dummy
    def test_sigma_masking_path(self, g2script, gsas_params) -> None:
        """Sigma-based masking (GeneratePixelMask) runs without crashing.

        Tests the mask_sigma code path in _apply_masks().
        """
        from XRD.core.data_structures import GSASParams, PeakParams, Stages
        from XRD.core.gsas_processing import _do_integration, initialize_project

        output_dir = os.path.join(gsas_params.home_dir, "sigma_mask_test")
        os.makedirs(output_dir, exist_ok=True)

        sigma_params = GSASParams(
            home_dir=output_dir,
            images_path=gsas_params.images_path,
            refs_path=gsas_params.refs_path,
            control_file=str(CONTROL_FILE),
            mask_file="",
            mask_threshold_min=0,
            mask_threshold_max=1_000_000,
            mask_sigma=3.0,  # Enable sigma masking
            intplot_export=False,
            sample="Dummy",
            setting="test",
            stage=Stages.EX,
            notes="Sigma mask test",
            exposure="0.5",
            active_peaks=[
                PeakParams(name="Test", miller_index="211", position=6.78, limits=(6.5, 7.1))
            ],
            azimuths=(-90, 90),
            frames=(0, 1),
            spacing=90,
            step=1,
            pixel_size=(172.0, 172.0),
            wavelength=0.1729,
            detector_size=(1475, 1679),
        )

        project = g2script.G2Project(newgpx="test_sigma_mask.gpx")
        image = initialize_project(project, sigma_params, str(SAMPLE_IMAGE))

        # Integration should succeed with sigma masking
        histograms = _do_integration(image, frame_index=0)
        assert len(histograms) == 2

        _assert_mask_fit_quality(histograms, sigma_params, g2script, "test_sigma_fit.gpx")

    @requires_gsas_and_dummy
    def test_immask_plus_sigma_stacking(self, g2script, gsas_params) -> None:
        """Loading .immask then applying GeneratePixelMask on top works."""
        from XRD.core.data_structures import GSASParams, PeakParams, Stages
        from XRD.core.gsas_processing import _do_integration, initialize_project

        if not BROKEN_MASK.exists():
            pytest.skip("Mask file not available")

        output_dir = os.path.join(gsas_params.home_dir, "stacked_mask_test")
        os.makedirs(output_dir, exist_ok=True)

        stacked_params = GSASParams(
            home_dir=output_dir,
            images_path=gsas_params.images_path,
            refs_path=gsas_params.refs_path,
            control_file=str(CONTROL_FILE),
            mask_file=str(BROKEN_MASK),  # .immask loaded first
            mask_threshold_min=0,
            mask_threshold_max=1_000_000,
            mask_sigma=3.0,  # then pixel mask on top
            intplot_export=False,
            sample="Dummy",
            setting="test",
            stage=Stages.EX,
            notes="Stacked mask test",
            exposure="0.5",
            active_peaks=[
                PeakParams(name="Test", miller_index="211", position=6.78, limits=(6.5, 7.1))
            ],
            azimuths=(-90, 90),
            frames=(0, 1),
            spacing=90,
            step=1,
            pixel_size=(172.0, 172.0),
            wavelength=0.1729,
            detector_size=(1475, 1679),
        )

        project = g2script.G2Project(newgpx="test_stacked_mask.gpx")
        image = initialize_project(project, stacked_params, str(SAMPLE_IMAGE))

        # Both masks should be present
        masks = image.data.get("Masks", {})
        assert "SpotMask" in masks, "Pixel mask was not applied on top of .immask"

        histograms = _do_integration(image, frame_index=0)
        assert len(histograms) == 2

        _assert_mask_fit_quality(histograms, stacked_params, g2script, "test_stacked_fit.gpx")


# =============================================================================
# Pure Logic Tests (no GSAS-II needed)
# =============================================================================


def test_imports_work() -> None:
    """Test that module imports work without GSAS-II."""
    from XRD.core.gsas_processing import Stages, XRDDataset
    from XRD.core.image_loader import ImageLoader

    assert Stages.IN is not None
    assert XRDDataset is not None
    assert ImageLoader is not None


def test_stages_enum_values() -> None:
    """Test Stages enum has expected values."""
    from XRD.core.gsas_processing import Stages

    assert Stages.IN.value == 0
    assert Stages.EX.value == 1


class TestResolveDispatchMode:
    """Test auto/frame/azimuthal dispatch mode resolution logic."""

    def test_explicit_frame_mode(self):
        from XRD.core.gsas_processing import _resolve_dispatch_mode

        assert _resolve_dispatch_mode("frame", 100, 10) == "frame"

    def test_explicit_azimuthal_mode(self):
        from XRD.core.gsas_processing import _resolve_dispatch_mode

        assert _resolve_dispatch_mode("azimuthal", 1, 100) == "azimuthal"

    def test_auto_prefers_frame_when_workers_lte_2x_frames(self):
        """Auto → frame when workers ≤ 2× frames."""
        from XRD.core.gsas_processing import _resolve_dispatch_mode

        assert _resolve_dispatch_mode("auto", 10, 10) == "frame"  # 1:1
        assert _resolve_dispatch_mode("auto", 20, 10) == "frame"  # 2:1

    def test_auto_switches_to_azimuthal_when_workers_exceed_2x_frames(self):
        """Auto → azimuthal when workers > 2× frames."""
        from XRD.core.gsas_processing import _resolve_dispatch_mode

        assert _resolve_dispatch_mode("auto", 21, 10) == "azimuthal"  # just over 2:1
        assert _resolve_dispatch_mode("auto", 100, 5) == "azimuthal"  # 20:1

    def test_case_insensitive(self):
        from XRD.core.gsas_processing import _resolve_dispatch_mode

        assert _resolve_dispatch_mode("FRAME", 1, 1) == "frame"
        assert _resolve_dispatch_mode("  Azimuthal  ", 1, 1) == "azimuthal"
        assert _resolve_dispatch_mode("AUTO", 1, 1) == "frame"

    def test_single_frame_prefers_frame(self):
        """With 1 frame, auto should stay in frame mode unless workers > 2."""
        from XRD.core.gsas_processing import _resolve_dispatch_mode

        assert _resolve_dispatch_mode("auto", 2, 1) == "frame"
        assert _resolve_dispatch_mode("auto", 3, 1) == "azimuthal"
