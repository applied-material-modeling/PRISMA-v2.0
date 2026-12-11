# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for PRISMA Processing Pipeline
=====================================
Tests that call real PRISMA functions with real objects.
No GSAS-II binaries needed — exercises orchestration, distribution,
dataset lifecycle, and recipe conversion.
"""

import numpy as np
import pandas as pd
import pytest

from XRD.core.data_structures import (
    GSASParams,
    PeakParams,
    Stages,
    XRDDataset,
)
from XRD.core.gsas_processing import (
    _distribute_frames,
    _distribute_frames_with_peak_split,
    _distribute_histograms_for_bootstrap,
    _merge_peak_split_results,
    _reassemble_frame_results,
    subtract_datasets,
)
from XRD.core.image_loader import ImageFrameInfo, validate_frame_ordering
from XRD.core.io import load_dataset, save_dataset
from XRD.core.processing_utils import null_rejected_rows
from XRD.processing.recipes import create_gsas_params_from_recipe

# =============================================================================
# Helpers
# =============================================================================


def _make_frame_info(n: int) -> list:
    """Create n ImageFrameInfo objects with sequential indices."""
    return [
        ImageFrameInfo(
            file_path=f"frame_{i:04d}.tif",
            frame_index=i,
            file_frame_index=i,
            is_multiframe=False,
            metadata={},
        )
        for i in range(n)
    ]


def _make_params(
    tmp_path, n_peaks=2, n_frames=5, n_azimuths=6, stage=Stages.EX, measurement_cols=None
):
    """Create real GSASParams + XRDDataset for testing."""
    peaks = [
        PeakParams(name="Martensite", miller_index="211", position=6.78, limits=(6.5, 7.1)),
        PeakParams(name="Austenite", miller_index="200", position=5.92, limits=(5.7, 6.1)),
        PeakParams(name="Austenite", miller_index="220", position=8.38, limits=(8.1, 8.6)),
    ][:n_peaks]

    params = GSASParams(
        home_dir=str(tmp_path),
        images_path=str(tmp_path),
        refs_path=str(tmp_path),
        control_file="control.gpx",
        mask_file="",
        intplot_export=False,
        sample="TestSample",
        setting="Setting1",
        stage=stage,
        notes="test",
        exposure=0.5,
        active_peaks=peaks,
        azimuths=(-90, 90),
        frames=(0, n_frames),
        spacing=int(180 / n_azimuths),  # e.g. 6 azimuths → spacing=30
        step=1,
        pixel_size=(172.0, 172.0),
        wavelength=0.115079,
        detector_size=(1475, 1679),
    )

    if measurement_cols is None:
        measurement_cols = ["pos", "area", "sigma", "gamma", "d", "strain", "abs strain"]

    dataset = XRDDataset(
        n_peaks=n_peaks,
        n_frames=n_frames,
        n_azimuths=n_azimuths,
        measurement_cols=measurement_cols,
        params=params,
    )
    return params, dataset


def _populate_dataset(dataset, params, seed=42):
    """Populate dataset with deterministic synthetic data."""
    rng = np.random.RandomState(seed)
    spacing = params.spacing
    az_start = params.azimuths[0]

    for p in range(dataset.n_peaks):
        base_pos = params.active_peaks[p].position
        for f in range(dataset.n_frames):
            azimuths = [az_start + a * spacing for a in range(dataset.n_azimuths)]
            df = pd.DataFrame(
                {
                    "azimuth": azimuths,
                    "frame": f,
                    "pos": base_pos + rng.normal(0, 0.01, dataset.n_azimuths),
                    "area": 1000 + rng.normal(0, 50, dataset.n_azimuths),
                    "sigma": 5.0 + rng.normal(0, 0.5, dataset.n_azimuths),
                    "gamma": 3.0 + rng.normal(0, 0.3, dataset.n_azimuths),
                    "d": 1.5 + p * 0.2 + rng.normal(0, 0.001, dataset.n_azimuths),
                    "strain": rng.normal(0, 0.001, dataset.n_azimuths),
                    "abs strain": np.abs(rng.normal(0, 0.001, dataset.n_azimuths)),
                }
            )
            dataset.set_frame_data(p, f, df)
    return dataset


# =============================================================================
# A. Recipe → GSASParams conversion
# =============================================================================


class TestRecipeConversion:
    """Test create_gsas_params_from_recipe with real recipe dicts."""

    def test_full_recipe_converts(self, sample_recipe_data):
        """Feed a complete recipe → get correct GSASParams."""
        params = create_gsas_params_from_recipe(sample_recipe_data, validate_paths=False)

        assert params.sample == "TestSample"
        assert params.setting == "Setting1"
        assert params.stage == Stages.EX
        assert len(params.active_peaks) == 3
        assert params.active_peaks[0].name == "Martensite"
        assert params.active_peaks[0].position == 6.78
        assert params.wavelength == 0.115079
        assert params.pixel_size == (172.0, 172.0)
        assert params.detector_size == (1475, 1679)
        assert params.azimuths == (-90, 90)
        assert params.frames == (0, 100)
        assert params.spacing == 5

    def test_suppress_rejected_peaks_default_true(self, sample_recipe_data):
        """Absent from recipe → suppression on, local-Rwp gate off."""
        params = create_gsas_params_from_recipe(sample_recipe_data, validate_paths=False)
        assert params.suppress_rejected_peaks is True
        assert params.local_rwp_max is None

    def test_suppress_rejected_peaks_from_recipe(self, sample_recipe_data):
        """Recipe values round-trip (debug: keep raw + enable local-Rwp gate)."""
        sample_recipe_data["suppress_rejected_peaks"] = False
        sample_recipe_data["local_rwp_max"] = 0.6
        params = create_gsas_params_from_recipe(sample_recipe_data, validate_paths=False)
        assert params.suppress_rejected_peaks is False
        assert params.local_rwp_max == 0.6

    def test_stage_conversion_all(self, sample_recipe_data):
        """Each stage string maps to the correct Stages enum (current + legacy aliases)."""
        cases = [
            # Current names
            ("IN", Stages.IN),
            ("EX", Stages.EX),
            # Legacy aliases preserved for back-compat
            ("CONT", Stages.IN),
            ("BEF", Stages.EX),
            ("AFT", Stages.EX),
            ("DELT", Stages.EX),
        ]
        for stage_str, expected in cases:
            sample_recipe_data["stage"] = stage_str
            params = create_gsas_params_from_recipe(sample_recipe_data, validate_paths=False)
            assert params.stage == expected, f"{stage_str!r} → {params.stage}, expected {expected}"

    def test_exposure_numeric(self, sample_recipe_data):
        """Numeric exposure value converts correctly."""
        sample_recipe_data["exposure"] = 0.19
        params = create_gsas_params_from_recipe(sample_recipe_data, validate_paths=False)
        assert params.exposure == 0.19

    def test_exposure_string(self, sample_recipe_data):
        """String exposure value converts to float."""
        sample_recipe_data["exposure"] = "0.5"
        params = create_gsas_params_from_recipe(sample_recipe_data, validate_paths=False)
        assert params.exposure == 0.5

    def test_speed_setting_modified_by_exposure(self, sample_recipe_data):
        """Speed settings get exposure suffix when exposure != 1.0."""
        sample_recipe_data["setting"] = "Speed"
        sample_recipe_data["exposure"] = 0.19
        params = create_gsas_params_from_recipe(sample_recipe_data, validate_paths=False)
        assert params.setting == "Speed019"

    def test_speed_setting_unmodified_at_1s(self, sample_recipe_data):
        """Speed settings stay as-is when exposure == 1.0."""
        sample_recipe_data["setting"] = "Speed"
        sample_recipe_data["exposure"] = 1.0
        params = create_gsas_params_from_recipe(sample_recipe_data, validate_paths=False)
        assert params.setting == "Speed"

    def test_missing_active_peaks_raises(self, sample_recipe_data):
        """Missing active_peaks raises an error."""
        del sample_recipe_data["active_peaks"]
        with pytest.raises((KeyError, ValueError)):
            create_gsas_params_from_recipe(sample_recipe_data, validate_paths=False)

    def test_available_peaks_position_only(self, sample_recipe_data):
        """Available peaks as bare positions get auto-generated metadata."""
        sample_recipe_data["AVAILABLE_PEAKS"] = [5.5, 7.2, 9.1]
        params = create_gsas_params_from_recipe(sample_recipe_data, validate_paths=False)
        assert len(params.available_peaks) == 3
        assert params.available_peaks[0].position == 5.5
        assert params.available_peaks[0].name == "Unknown 1"

    def test_default_detector_params(self, sample_recipe_data):
        """Missing detector_params falls back to defaults."""
        del sample_recipe_data["detector_params"]
        params = create_gsas_params_from_recipe(sample_recipe_data, validate_paths=False)
        assert params.pixel_size == (172.0, 172.0)
        assert params.wavelength == 0.240
        assert params.detector_size == (1475, 1679)


# =============================================================================
# B. Frame distribution
# =============================================================================


class TestDistributeFrames:
    """Test frame/histogram distribution across workers."""

    def test_round_robin_10_frames_3_workers(self):
        """10 frames across 3 workers → 3 batches, all frames covered."""
        frames = _make_frame_info(10)
        batches = _distribute_frames(frames, 3)

        assert len(batches) == 3
        all_indices = [f.frame_index for batch in batches for f in batch]
        assert sorted(all_indices) == list(range(10))

    def test_more_workers_than_frames(self):
        """3 frames across 10 workers → capped at 3 batches."""
        frames = _make_frame_info(3)
        batches = _distribute_frames(frames, 10)

        assert len(batches) == 3
        all_indices = [f.frame_index for batch in batches for f in batch]
        assert sorted(all_indices) == [0, 1, 2]

    def test_empty_frames(self):
        """Empty frame list → empty result."""
        assert _distribute_frames([], 5) == []

    def test_single_worker(self):
        """Single worker gets all frames."""
        frames = _make_frame_info(5)
        batches = _distribute_frames(frames, 1)
        assert len(batches) == 1
        assert len(batches[0]) == 5


class TestDistributeFramesWithPeakSplit:
    """Test peak-split distribution when workers > frames."""

    def test_no_split_when_enough_frames(self):
        """10 frames, 3 workers, 4 peaks → no peak splitting."""
        frames = _make_frame_info(10)
        work_units, split_active = _distribute_frames_with_peak_split(frames, 3, 4)

        assert not split_active
        # All work_units should have peak_indices=None
        assert all(wu[1] is None for wu in work_units)
        # All frames covered
        all_indices = [f.frame_index for wu in work_units for f in wu[0]]
        assert sorted(all_indices) == list(range(10))

    def test_split_when_workers_exceed_frames(self):
        """3 frames, 10 workers, 4 peaks → peak splitting active."""
        frames = _make_frame_info(3)
        work_units, split_active = _distribute_frames_with_peak_split(frames, 10, 4)

        assert split_active
        # All peaks should be covered across work units
        all_peaks = set()
        for _, peak_indices in work_units:
            if peak_indices is not None:
                all_peaks.update(peak_indices)
        assert all_peaks == {0, 1, 2, 3}

        # All frames should be covered (possibly duplicated across peak groups)
        all_frames = set()
        for frame_chunk, _ in work_units:
            for f in frame_chunk:
                all_frames.add(f.frame_index)
        assert all_frames == {0, 1, 2}

    def test_single_peak_no_split(self):
        """Single peak → never split regardless of worker count."""
        frames = _make_frame_info(2)
        work_units, split_active = _distribute_frames_with_peak_split(frames, 10, 1)
        assert not split_active

    def test_empty_frames(self):
        """Empty frames → empty result."""
        work_units, split_active = _distribute_frames_with_peak_split([], 5, 3)
        assert work_units == []
        assert not split_active


class TestDistributeHistogramsForBootstrap:
    """Test histogram distribution groups by azimuth for bootstrap benefit."""

    def test_groups_by_azimuth(self):
        """Same azimuth across frames should be grouped together."""
        histograms = [
            {"az_index": 0, "frame_index": 0, "data": "h00"},
            {"az_index": 1, "frame_index": 0, "data": "h10"},
            {"az_index": 0, "frame_index": 1, "data": "h01"},
            {"az_index": 1, "frame_index": 1, "data": "h11"},
        ]

        batches = _distribute_histograms_for_bootstrap(histograms, 2)

        assert len(batches) == 2
        # All histograms covered
        all_data = [h["data"] for batch in batches for h in batch]
        assert sorted(all_data) == ["h00", "h01", "h10", "h11"]

    def test_empty_histograms(self):
        """Empty input → empty result."""
        assert _distribute_histograms_for_bootstrap([], 5) == []


# =============================================================================
# C. XRDDataset full lifecycle
# =============================================================================


class TestXRDDatasetLifecycle:
    """Test the full XRDDataset construction → populate → finalize → compute chain."""

    def test_construction(self, tmp_path):
        """Constructor creates correct shape and enters construction mode."""
        params, dataset = _make_params(tmp_path)

        assert dataset.n_peaks == 2
        assert dataset.n_frames == 5
        assert dataset.n_azimuths == 6
        assert dataset._construction_mode is True
        assert dataset._numpy_data.shape == (2, 5, 6, 7)
        assert dataset.data is None  # Not finalized yet

    def test_set_frame_data(self, tmp_path):
        """set_frame_data populates numpy arrays at correct indices."""
        params, dataset = _make_params(tmp_path, n_peaks=1, n_azimuths=6)

        azimuths = [-90, -60, -30, 0, 30, 60]
        df = pd.DataFrame(
            {
                "azimuth": azimuths,
                "frame": 0,
                "pos": [6.78, 6.79, 6.80, 6.81, 6.82, 6.83],
                "area": [1000, 1100, 1200, 1300, 1400, 1500],
                "sigma": [5.0] * 6,
                "gamma": [3.0] * 6,
                "d": [1.5] * 6,
                "strain": [0.0] * 6,
                "abs strain": [0.0] * 6,
            }
        )
        dataset.set_frame_data(0, 0, df)

        # Verify data is at correct location
        pos_idx = dataset.col_idx["pos"]
        assert dataset._numpy_data[0, 0, 0, pos_idx] == pytest.approx(6.78, abs=0.001)
        assert dataset._numpy_data[0, 0, 5, pos_idx] == pytest.approx(6.83, abs=0.001)

        area_idx = dataset.col_idx["area"]
        assert dataset._numpy_data[0, 0, 0, area_idx] == pytest.approx(1000, abs=1)
        assert dataset._numpy_data[0, 0, 3, area_idx] == pytest.approx(1300, abs=1)

    def test_finalize_converts_to_dask(self, tmp_path):
        """finalize() converts numpy to dask and locks construction mode."""
        params, dataset = _make_params(tmp_path)
        _populate_dataset(dataset, params)

        dataset.finalize()

        assert dataset._construction_mode is False
        assert dataset.data is not None
        assert hasattr(dataset.data, "compute")  # It's a dask array
        assert dataset.data.shape == (2, 5, 6, 7)

    def test_finalize_preserves_data(self, tmp_path):
        """Data survives numpy → dask conversion exactly."""
        params, dataset = _make_params(tmp_path)
        _populate_dataset(dataset, params)

        # Snapshot before finalize
        original = dataset._numpy_data.copy()

        dataset.finalize()
        computed = dataset.data.compute()

        np.testing.assert_array_almost_equal(computed, original)

    def test_calculate_delta(self, tmp_path):
        """calculate_delta computes frame-to-frame differences correctly."""
        params, dataset = _make_params(
            tmp_path, n_peaks=1, n_frames=3, n_azimuths=2, measurement_cols=["pos", "delta pos"]
        )

        # Set known values: pos increases by 0.1 per frame
        for f in range(3):
            azimuths = [-90, -60]
            df = pd.DataFrame(
                {
                    "azimuth": azimuths,
                    "frame": f,
                    "pos": [6.78 + f * 0.1, 6.78 + f * 0.1],
                    "delta pos": [0.0, 0.0],
                }
            )
            dataset.set_frame_data(0, f, df)

        dataset.calculate_delta("pos")

        delta_idx = dataset.col_idx["delta pos"]
        # Frame 0: diff with prepend=0 → value itself
        # Frame 1: 6.88 - 6.78 = 0.1
        # Frame 2: 6.98 - 6.88 = 0.1
        assert dataset._numpy_data[0, 1, 0, delta_idx] == pytest.approx(0.1, abs=0.001)
        assert dataset._numpy_data[0, 2, 0, delta_idx] == pytest.approx(0.1, abs=0.001)

    def test_calculate_strain(self, tmp_path):
        """calculate_strain computes (d - d0) / d0 correctly."""
        # spacing=90 with 2 azimuths: use -90 and 0 so they map to indices 0 and 1
        params, dataset = _make_params(
            tmp_path,
            n_peaks=1,
            n_frames=2,
            n_azimuths=2,
            measurement_cols=["d", "strain", "abs strain"],
        )

        for f in range(2):
            df = pd.DataFrame(
                {
                    "azimuth": [-90, 0],  # maps to indices 0 and 1 with spacing=90
                    "frame": f,
                    "d": [1.515, 1.530],
                    "strain": [0.0, 0.0],
                    "abs strain": [0.0, 0.0],
                }
            )
            dataset.set_frame_data(0, f, df)

        reference_d = np.array([[1.5, 1.5]])  # (1 peak, 2 azimuths)
        dataset.calculate_strain(reference_d)

        strain_idx = dataset.col_idx["strain"]
        # (1.515 - 1.5) / 1.5 = 0.01
        assert dataset._numpy_data[0, 0, 0, strain_idx] == pytest.approx(0.01, abs=0.0001)
        # (1.530 - 1.5) / 1.5 = 0.02
        assert dataset._numpy_data[0, 0, 1, strain_idx] == pytest.approx(0.02, abs=0.0001)

    def test_calculate_pct(self, tmp_path):
        """calculate_pct computes ((d - d0) / d0) * 100 correctly."""
        params, dataset = _make_params(
            tmp_path, n_peaks=1, n_frames=2, n_azimuths=2, measurement_cols=["d"]
        )

        for f in range(2):
            df = pd.DataFrame(
                {
                    "azimuth": [-90, 0],  # maps to indices 0 and 1 with spacing=90
                    "frame": f,
                    "d": [1.515, 1.530],
                }
            )
            dataset.set_frame_data(0, f, df)

        dataset.finalize()

        # Set reference_values for pct calculation
        dataset.reference_values = {"d": np.array([[1.5, 1.5]])}
        dataset.calculate_pct("d")

        pct_data = dataset.get_measurement("pct d").compute()
        # (1.515 - 1.5) / 1.5 * 100 = 1.0%
        assert pct_data[0, 0, 0] == pytest.approx(1.0, abs=0.01)
        # (1.530 - 1.5) / 1.5 * 100 = 2.0%
        assert pct_data[0, 0, 1] == pytest.approx(2.0, abs=0.01)

    def test_save_load_round_trip(self, tmp_path):
        """Full save/load cycle preserves data exactly."""
        params, dataset = _make_params(
            tmp_path, n_peaks=2, n_frames=3, n_azimuths=4, measurement_cols=["pos", "area", "d"]
        )
        _populate_dataset(dataset, params)
        dataset.finalize()

        save_path = str(tmp_path / "output")
        save_dataset(dataset, save_path)

        loaded = load_dataset(save_path, params, XRDDataset)

        assert loaded.n_peaks == dataset.n_peaks
        assert loaded.n_frames == dataset.n_frames
        assert loaded.n_azimuths == dataset.n_azimuths
        assert loaded.col_idx == dataset.col_idx

        original_data = dataset.data.compute()
        loaded_data = loaded.data.compute()
        np.testing.assert_array_almost_equal(loaded_data, original_data, decimal=5)


# =============================================================================
# D. subtract_datasets
# =============================================================================


class TestSubtractDatasets:
    """Test dataset subtraction with real XRDDataset objects."""

    def test_basic_subtraction(self, tmp_path):
        """after - before produces correct differences."""
        before_path = tmp_path / "before"
        before_path.mkdir()
        after_path = tmp_path / "after"
        after_path.mkdir()

        _, before = _make_params(
            before_path, n_peaks=1, n_frames=3, n_azimuths=2, measurement_cols=["pos", "d"]
        )
        _, after = _make_params(
            after_path,
            n_peaks=1,
            n_frames=3,
            n_azimuths=2,
            stage=Stages.EX,
            measurement_cols=["pos", "d"],
        )

        # Before: pos=6.78, d=1.50 (use azimuths that map to distinct indices)
        for f in range(3):
            df = pd.DataFrame(
                {
                    "azimuth": [-90, 0],  # spacing=90 → indices 0 and 1
                    "frame": f,
                    "pos": [6.78, 6.78],
                    "d": [1.50, 1.50],
                }
            )
            before.set_frame_data(0, f, df)

        # After: pos=6.80, d=1.52
        for f in range(3):
            df = pd.DataFrame(
                {
                    "azimuth": [-90, 0],
                    "frame": f,
                    "pos": [6.80, 6.80],
                    "d": [1.52, 1.52],
                }
            )
            after.set_frame_data(0, f, df)

        before.finalize()
        after.finalize()

        result = subtract_datasets(before, after, ["pos", "d"])

        diff_pos = result.get_measurement("diff pos").compute()
        diff_d = result.get_measurement("diff d").compute()

        # 6.80 - 6.78 = 0.02
        np.testing.assert_array_almost_equal(diff_pos[0, :, :], 0.02, decimal=4)
        # 1.52 - 1.50 = 0.02
        np.testing.assert_array_almost_equal(diff_d[0, :, :], 0.02, decimal=4)


# =============================================================================
# E. _merge_peak_split_results
# =============================================================================


class TestMergePeakSplitResults:
    """Test merging partial peak-split results into complete frames."""

    def test_two_workers_different_peaks(self):
        """Two workers processing same frame but different peaks → merged correctly."""
        # Worker 1: peaks [0, 1]
        result1 = {
            "frame_index": 0,
            "peak_indices": [0, 1],
            "peaks": [
                pd.DataFrame({"pos": [6.78], "area": [1000]}),
                pd.DataFrame({"pos": [5.92], "area": [800]}),
                pd.DataFrame(),  # peak 2 not processed
            ],
            "powder": {"two_theta": np.array([1, 2, 3])},
        }

        # Worker 2: peak [2]
        result2 = {
            "frame_index": 0,
            "peak_indices": [2],
            "peaks": [
                pd.DataFrame(),  # peak 0 not processed
                pd.DataFrame(),  # peak 1 not processed
                pd.DataFrame({"pos": [8.38], "area": [600]}),
            ],
            "powder": {},
        }

        merged = _merge_peak_split_results([result1, result2], n_peaks=3)

        assert len(merged) == 1  # One frame
        frame = merged[0]
        assert len(frame["peaks"]) == 3
        assert frame["peaks"][0].iloc[0]["pos"] == 6.78
        assert frame["peaks"][1].iloc[0]["pos"] == 5.92
        assert frame["peaks"][2].iloc[0]["pos"] == 8.38

    def test_error_results_ignored(self):
        """Error results don't crash the merge."""
        good = {
            "frame_index": 0,
            "peak_indices": None,
            "peaks": [pd.DataFrame({"pos": [6.78]})],
            "powder": {},
        }
        bad = {"error": "GSAS-II crashed", "frame_index": 1}

        merged = _merge_peak_split_results([good, bad], n_peaks=1)
        assert len(merged) == 1  # Only the good frame

    def test_multiple_frames(self):
        """Results from multiple frames are sorted by frame_index."""
        results = [
            {
                "frame_index": 2,
                "peak_indices": None,
                "peaks": [pd.DataFrame({"pos": [6.80]})],
                "powder": {},
            },
            {
                "frame_index": 0,
                "peak_indices": None,
                "peaks": [pd.DataFrame({"pos": [6.78]})],
                "powder": {},
            },
            {
                "frame_index": 1,
                "peak_indices": None,
                "peaks": [pd.DataFrame({"pos": [6.79]})],
                "powder": {},
            },
        ]

        merged = _merge_peak_split_results(results, n_peaks=1)
        assert len(merged) == 3
        # Should be sorted by frame_index
        assert merged[0]["peaks"][0].iloc[0]["pos"] == 6.78  # frame 0
        assert merged[1]["peaks"][0].iloc[0]["pos"] == 6.79  # frame 1
        assert merged[2]["peaks"][0].iloc[0]["pos"] == 6.80  # frame 2


# =============================================================================
# F. validate_frame_ordering
# =============================================================================


class TestValidateFrameOrdering:
    """Test frame ordering validation with real ImageFrameInfo objects."""

    def test_correct_order(self):
        frames = _make_frame_info(5)
        assert validate_frame_ordering(frames) is True

    def test_out_of_order(self):
        frames = _make_frame_info(5)
        frames[2], frames[3] = frames[3], frames[2]  # Swap
        assert validate_frame_ordering(frames) is False

    def test_empty_list(self):
        assert validate_frame_ordering([]) is True

    def test_single_frame(self):
        assert validate_frame_ordering(_make_frame_info(1)) is True

    def test_duplicate_indices(self):
        """Duplicate frame indices → not strictly increasing → False."""
        frames = _make_frame_info(3)
        frames[2] = ImageFrameInfo(
            file_path="dup.tif",
            frame_index=1,  # same as frames[1]
            file_frame_index=1,
            is_multiframe=False,
            metadata={},
        )
        assert validate_frame_ordering(frames) is False


# =============================================================================
# G. _reassemble_frame_results
# =============================================================================


class TestReassembleFrameResults:
    """Test reassembly of per-histogram fit results into per-frame structure."""

    def test_basic_reassembly(self, tmp_path):
        """Two frames × two azimuths reassembled correctly."""
        params, _ = _make_params(tmp_path, n_peaks=1, n_azimuths=2)

        # Simulated per-histogram results (as fit_histogram_batch would return)
        batch = [
            {
                "frame_index": 0,
                "az_index": 0,
                "peak_results": [pd.DataFrame({"pos": [6.78], "azimuth": [-90]})],
                "yobs": np.array([100.0, 200.0, 300.0]),
                "two_theta": np.array([5.0, 6.0, 7.0]),
            },
            {
                "frame_index": 0,
                "az_index": 1,
                "peak_results": [pd.DataFrame({"pos": [6.79], "azimuth": [-60]})],
                "yobs": np.array([110.0, 210.0, 310.0]),
                "two_theta": np.array([5.0, 6.0, 7.0]),
            },
            {
                "frame_index": 1,
                "az_index": 0,
                "peak_results": [pd.DataFrame({"pos": [6.80], "azimuth": [-90]})],
                "yobs": np.array([120.0, 220.0, 320.0]),
                "two_theta": np.array([5.0, 6.0, 7.0]),
            },
            {
                "frame_index": 1,
                "az_index": 1,
                "peak_results": [pd.DataFrame({"pos": [6.81], "azimuth": [-60]})],
                "yobs": np.array([130.0, 230.0, 330.0]),
                "two_theta": np.array([5.0, 6.0, 7.0]),
            },
        ]

        result = _reassemble_frame_results([batch], params)

        assert len(result) == 2  # 2 frames

        # Frame 0: 2 azimuths concatenated
        frame0 = result[0]
        assert len(frame0["peaks"]) == 1
        assert len(frame0["peaks"][0]) == 2  # 2 azimuth rows
        assert frame0["powder"]["two_theta"] is not None
        # avg_yobs should be average of the two azimuths
        expected_avg = np.mean([[100, 200, 300], [110, 210, 310]], axis=0)
        np.testing.assert_array_almost_equal(frame0["powder"]["avg_yobs"], expected_avg)

        # Frame 1
        frame1 = result[1]
        assert len(frame1["peaks"][0]) == 2

    def test_empty_results(self, tmp_path):
        """Empty fit results → empty output."""
        params, _ = _make_params(tmp_path)
        result = _reassemble_frame_results([[]], params)
        assert result == []


class TestSuppressRejectedPeaks:
    """End-to-end (no GSAS-II): a rejected peak stores the NaN missing-sentinel
    instead of junk, while diagnostics (fit_ok, wR, chi2, ESDs) are retained,
    and derived strain/deltas propagate NaN. Mirrors the pipeline fill loop."""

    COLS = [
        "pos",
        "area",
        "sigma",
        "gamma",
        "d",
        "intensity",
        "fwhm",
        "wR",
        "chi2",
        "fit_ok",
        "area_esd",
        "raw_snr",
        "local_rwp",
        "strain",
        "abs strain",
        "delta d",
        "delta area",
    ]

    def _azimuths(self, ds):
        return [ds.params.azimuths[0] + i * ds.params.spacing for i in range(ds.n_azimuths)]

    def _peak_df(self, azimuths, fit_ok):
        # One row per azimuth for a single (peak, frame). Finite "junk" in every
        # physical column; fit_ok distinguishes present (1) / rejected (0) /
        # undecidable (NaN), exactly as extract_peak_results would emit it.
        n = len(azimuths)
        return pd.DataFrame(
            {
                "pos": [6.78] * n,
                "area": [100.0] * n,
                "sigma": [50.0] * n,
                "gamma": [50.0] * n,
                "d": [1.5] * n,
                "intensity": [900.0] * n,
                "fwhm": [0.1] * n,
                "wR": [3.0] * n,
                "chi2": [1.1] * n,
                "fit_ok": list(fit_ok),
                "area_esd": [1.0] * n,
                "raw_snr": [50.0] * n,
                "local_rwp": [0.1] * n,
                "strain": [0.0] * n,
                "abs strain": [0.0] * n,
                "delta d": [0.0] * n,
                "delta area": [0.0] * n,
                "azimuth": list(azimuths),
                "frame": [0] * n,
            }
        )

    def _fill(self, ds, df, suppress):
        # Mirror pipeline.fit_images' fill loop + post-fill derived calcs.
        if suppress:
            df = null_rejected_rows(df)
        ds.set_frame_data(0, 0, df)
        ds.calculate_strain(np.array([[1.5] * ds.n_azimuths], dtype="float32"))
        ds.calculate_delta("d")
        ds.calculate_delta("area")

    def test_rejected_cell_is_nan_end_to_end(self, make_dataset):
        ds = make_dataset(1, 1, 3, self.COLS, finalize=False)
        az = self._azimuths(ds)
        # az0 present, az1 rejected (0.0), az2 undecidable (NaN → drop-when-unsure)
        self._fill(ds, self._peak_df(az, [1.0, 0.0, float("nan")]), suppress=True)

        data = ds._numpy_data[0, 0, :, :]
        ci = ds.col_idx
        # Present peak retains its physical values.
        assert data[0, ci["area"]] == 100.0
        # Rejected + undecidable cells: physical AND derived columns are NaN.
        for a in (1, 2):
            for col in (
                "pos",
                "area",
                "sigma",
                "gamma",
                "d",
                "intensity",
                "fwhm",
                "strain",
                "abs strain",
                "delta d",
                "delta area",
            ):
                assert np.isnan(data[a, ci[col]]), (a, col)
            # Diagnostics retained: the fit DID run, we just reject its values.
            assert data[a, ci["wR"]] == 3.0
            assert data[a, ci["area_esd"]] == 1.0
        # fit_ok itself preserved (0.0 rejected; NaN undecidable).
        assert data[1, ci["fit_ok"]] == 0.0
        assert np.isnan(data[2, ci["fit_ok"]])

    def test_suppression_disabled_keeps_raw(self, make_dataset):
        ds = make_dataset(1, 1, 3, self.COLS, finalize=False)
        az = self._azimuths(ds)
        # suppress=False simulates suppress_rejected_peaks=False (debug path).
        self._fill(ds, self._peak_df(az, [1.0, 0.0, float("nan")]), suppress=False)
        data = ds._numpy_data[0, 0, :, :]
        ci = ds.col_idx
        assert data[1, ci["area"]] == 100.0  # junk retained
        assert data[1, ci["fit_ok"]] == 0.0

    def test_only_fit_ok_one_survives(self, make_dataset):
        ds = make_dataset(1, 1, 3, self.COLS, finalize=False)
        az = self._azimuths(ds)
        self._fill(ds, self._peak_df(az, [1.0, 1.0, 0.0]), suppress=True)
        data = ds._numpy_data[0, 0, :, :]
        ci = ds.col_idx
        assert data[0, ci["area"]] == 100.0
        assert data[1, ci["area"]] == 100.0
        assert np.isnan(data[2, ci["area"]])
