# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for peak-split distribution, merge, and isolated peak grouping.

Tests the core mechanisms that enable --sequence mode:
- Isolated peak groups via group_peaks_by_overlap(isolate=True)
- Peak-split frame distribution when workers > frames
- Merging partial peak-split results into complete per-frame results

Author(s): William Gonzalez
Date: March 2026
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

# =============================================================================
# Mock classes (avoid GSAS dependencies)
# =============================================================================


@dataclass
class MockPeakParams:
    """Minimal mock for PeakParams."""

    name: str
    miller_index: str
    position: float
    limits: tuple


@dataclass
class MockImageFrameInfo:
    """Minimal mock for ImageFrameInfo."""

    file_path: str
    frame_index: int
    file_frame_index: int = 0
    is_multiframe: bool = False
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


def make_frames(n):
    """Create n mock ImageFrameInfo objects."""
    return [
        MockImageFrameInfo(
            file_path=f"/data/frame_{i:04d}.tif",
            frame_index=i,
        )
        for i in range(n)
    ]


# =============================================================================
# Tests for group_peaks_by_overlap with isolate parameter
# =============================================================================


class TestGroupPeaksByOverlapIsolate:
    """Test the isolate parameter on group_peaks_by_overlap."""

    def test_isolate_false_default(self):
        """Default behavior unchanged when isolate=False."""
        from XRD.core.data_structures import group_peaks_by_overlap

        # Non-overlapping peaks — should produce separate groups
        peaks = [
            MockPeakParams("P1", "111", 5.0, (4.5, 5.5)),
            MockPeakParams("P2", "200", 10.0, (9.5, 10.5)),
            MockPeakParams("P3", "211", 15.0, (14.5, 15.5)),
        ]
        groups = group_peaks_by_overlap(peaks)
        # Without reference_peaks, uses limits — all well-separated
        assert len(groups) == 3
        assert groups == [[0], [1], [2]]

    def test_isolate_true_forces_individual_groups(self):
        """isolate=True forces each peak into its own group."""
        from XRD.core.data_structures import group_peaks_by_overlap

        # Overlapping peaks that would normally be grouped together
        peaks = [
            MockPeakParams("P1", "111", 5.0, (4.0, 6.0)),
            MockPeakParams("P2", "200", 5.5, (4.5, 6.5)),  # Overlaps P1
            MockPeakParams("P3", "211", 10.0, (9.0, 11.0)),
        ]
        # Without isolate — P1 and P2 should be grouped
        groups_normal = group_peaks_by_overlap(peaks, isolate=False)
        assert len(groups_normal) == 2  # [0,1] and [2]

        # With isolate — all separate
        groups_isolated = group_peaks_by_overlap(peaks, isolate=True)
        assert groups_isolated == [[0], [1], [2]]

    def test_isolate_single_peak_unchanged(self):
        """Single peak returns [[0]] regardless of isolate."""
        from XRD.core.data_structures import group_peaks_by_overlap

        peaks = [MockPeakParams("P1", "111", 5.0, (4.5, 5.5))]
        assert group_peaks_by_overlap(peaks, isolate=True) == [[0]]
        assert group_peaks_by_overlap(peaks, isolate=False) == [[0]]

    def test_isolate_empty_peaks(self):
        """Empty peak list returns [] regardless of isolate."""
        from XRD.core.data_structures import group_peaks_by_overlap

        assert group_peaks_by_overlap([], isolate=True) == []
        assert group_peaks_by_overlap([], isolate=False) == []

    def test_isolate_many_peaks(self):
        """Isolate works for large peak counts."""
        from XRD.core.data_structures import group_peaks_by_overlap

        peaks = [MockPeakParams(f"P{i}", f"{i}00", float(i), (i - 0.5, i + 0.5)) for i in range(9)]
        groups = group_peaks_by_overlap(peaks, isolate=True)
        assert len(groups) == 9
        assert groups == [[i] for i in range(9)]


# =============================================================================
# Tests for GSASParams.isolate_peaks field
# =============================================================================


class TestGSASParamsIsolatePeaks:
    """Test the isolate_peaks field on GSASParams."""

    def test_default_is_false(self):
        """isolate_peaks defaults to False."""
        from XRD.core.data_structures import GSASParams, PeakParams, Stages

        peak = PeakParams(name="test", miller_index="111", position=5.0, limits=(4.5, 5.5))
        params = GSASParams(
            home_dir="/tmp",
            images_path="/tmp/images",
            refs_path=None,
            control_file="test.instprm",
            mask_file="test.immask",
            intplot_export=False,
            sample="test",
            setting="test",
            stage=Stages.IN,
            notes="",
            exposure=0.19,
            active_peaks=[peak],
            azimuths=(0, 360),
            frames=(0, 100),
            spacing=10,
            step=1,
            pixel_size=(172.0, 172.0),
            wavelength=0.240,
            detector_size=(1475, 1679),
        )
        assert params.isolate_peaks is False

    def test_can_set_true(self):
        """isolate_peaks can be set to True."""
        from XRD.core.data_structures import GSASParams, PeakParams, Stages

        peak = PeakParams(name="test", miller_index="111", position=5.0, limits=(4.5, 5.5))
        params = GSASParams(
            home_dir="/tmp",
            images_path="/tmp/images",
            refs_path=None,
            control_file="test.instprm",
            mask_file="test.immask",
            intplot_export=False,
            sample="test",
            setting="test",
            stage=Stages.IN,
            notes="",
            exposure=0.19,
            active_peaks=[peak],
            azimuths=(0, 360),
            frames=(0, 100),
            spacing=10,
            step=1,
            pixel_size=(172.0, 172.0),
            wavelength=0.240,
            detector_size=(1475, 1679),
            isolate_peaks=True,
        )
        assert params.isolate_peaks is True


# =============================================================================
# Tests for _distribute_frames_with_peak_split
# =============================================================================


class TestDistributeFramesWithPeakSplit:
    """Test the peak-split distribution function."""

    def test_no_split_when_workers_less_than_frames(self):
        """No peak splitting when workers <= frames."""
        from XRD.core.gsas_processing import _distribute_frames_with_peak_split

        frames = make_frames(100)
        work_units, peak_split = _distribute_frames_with_peak_split(frames, 50, 4)
        assert peak_split is False
        assert len(work_units) == 50
        # All work units have peak_indices=None
        for _, peak_indices in work_units:
            assert peak_indices is None

    def test_no_split_when_workers_equal_frames(self):
        """No peak splitting when workers == frames."""
        from XRD.core.gsas_processing import _distribute_frames_with_peak_split

        frames = make_frames(100)
        work_units, peak_split = _distribute_frames_with_peak_split(frames, 100, 4)
        assert peak_split is False

    def test_no_split_single_peak(self):
        """No peak splitting when only 1 peak (nothing to split)."""
        from XRD.core.gsas_processing import _distribute_frames_with_peak_split

        frames = make_frames(10)
        work_units, peak_split = _distribute_frames_with_peak_split(frames, 100, 1)
        assert peak_split is False

    def test_split_when_workers_exceed_frames(self):
        """Peak splitting activates when workers > frames and n_peaks > 1."""
        from XRD.core.gsas_processing import _distribute_frames_with_peak_split

        frames = make_frames(100)
        work_units, peak_split = _distribute_frames_with_peak_split(frames, 200, 4)
        assert peak_split is True
        # Should have more work units than frames
        assert len(work_units) > 100

    def test_split_creates_correct_peak_groups(self):
        """Peak groups are created correctly."""
        from XRD.core.gsas_processing import _distribute_frames_with_peak_split

        frames = make_frames(10)
        # 40 workers, 10 frames, 4 peaks → split_factor=4, each peak gets own group
        work_units, peak_split = _distribute_frames_with_peak_split(frames, 40, 4)
        assert peak_split is True

        # Collect all peak_indices used
        peak_groups_seen = set()
        for _, peak_indices in work_units:
            assert peak_indices is not None
            peak_groups_seen.add(tuple(peak_indices))

        # Each peak should appear in exactly one group
        all_peaks = set()
        for pg in peak_groups_seen:
            for p in pg:
                assert p not in all_peaks, f"Peak {p} appears in multiple groups"
                all_peaks.add(p)
        assert all_peaks == {0, 1, 2, 3}

    def test_split_all_frames_covered(self):
        """Every frame appears in work units for each peak group."""
        from XRD.core.gsas_processing import _distribute_frames_with_peak_split

        frames = make_frames(10)
        work_units, peak_split = _distribute_frames_with_peak_split(frames, 40, 4)
        assert peak_split is True

        # Collect (frame_index, peak_group) pairs
        frame_peak_pairs = set()
        for frame_chunk, peak_indices in work_units:
            for fi in frame_chunk:
                frame_peak_pairs.add((fi.frame_index, tuple(peak_indices)))

        # Every frame should appear with every peak group
        peak_groups_seen = {pg for _, pg in frame_peak_pairs}
        for pg in peak_groups_seen:
            frame_indices_for_pg = {f for f, p in frame_peak_pairs if p == pg}
            assert frame_indices_for_pg == set(
                range(10)
            ), f"Peak group {pg} missing frames: {set(range(10)) - frame_indices_for_pg}"

    def test_split_2x_workers(self):
        """Double the workers → 2 peak groups."""
        from XRD.core.gsas_processing import _distribute_frames_with_peak_split

        frames = make_frames(100)
        # 200 workers, 100 frames, 4 peaks → ceil(200/100)=2 → 2 groups of 2 peaks
        work_units, peak_split = _distribute_frames_with_peak_split(frames, 200, 4)
        assert peak_split is True

        peak_groups_seen = set()
        for _, pi in work_units:
            if pi is not None:
                peak_groups_seen.add(tuple(pi))

        assert len(peak_groups_seen) == 2

    def test_split_capped_at_n_peaks(self):
        """Split factor capped at n_peaks even with many excess workers."""
        from XRD.core.gsas_processing import _distribute_frames_with_peak_split

        frames = make_frames(10)
        # 1000 workers, 10 frames, 3 peaks → capped at 3 groups
        work_units, peak_split = _distribute_frames_with_peak_split(frames, 1000, 3)
        assert peak_split is True

        peak_groups_seen = set()
        for _, pi in work_units:
            if pi is not None:
                peak_groups_seen.add(tuple(pi))

        assert len(peak_groups_seen) == 3

    def test_empty_frames(self):
        """Empty frames list returns empty work units."""
        from XRD.core.gsas_processing import _distribute_frames_with_peak_split

        work_units, peak_split = _distribute_frames_with_peak_split([], 10, 4)
        assert peak_split is False
        assert len(work_units) == 0


# =============================================================================
# Tests for _merge_peak_split_results
# =============================================================================


class TestMergePeakSplitResults:
    """Test merging partial peak-split results."""

    def _make_result(self, frame_index, peak_indices, n_peaks=4):
        """Create a mock per-frame result dict."""
        peaks = [pd.DataFrame() for _ in range(n_peaks)]
        for pi in peak_indices:
            peaks[pi] = pd.DataFrame(
                {
                    "pos": [5.0 + pi],
                    "area": [100.0],
                    "sigma": [0.01],
                    "gamma": [0.02],
                    "azimuth": [0.0],
                    "frame": [frame_index],
                }
            )
        return {
            "peaks": peaks,
            "powder": {"two_theta": np.linspace(1, 10, 100), "avg_yobs": np.ones(100)},
            "frame_index": frame_index,
            "peak_indices": peak_indices,
        }

    def test_merge_two_groups(self):
        """Merge results from two peak groups for the same frame."""
        from XRD.core.gsas_processing import _merge_peak_split_results

        results = [
            self._make_result(0, [0, 1]),
            self._make_result(0, [2, 3]),
        ]
        merged = _merge_peak_split_results(results, 4)
        assert len(merged) == 1
        frame = merged[0]
        # All 4 peaks should have data
        for i in range(4):
            assert not frame["peaks"][i].empty, f"Peak {i} should have data"

    def test_merge_multiple_frames(self):
        """Merge results from multiple frames with peak splitting."""
        from XRD.core.gsas_processing import _merge_peak_split_results

        results = [
            self._make_result(0, [0, 1]),
            self._make_result(0, [2, 3]),
            self._make_result(1, [0, 1]),
            self._make_result(1, [2, 3]),
        ]
        merged = _merge_peak_split_results(results, 4)
        assert len(merged) == 2
        # Both frames should be complete
        for frame in merged:
            for i in range(4):
                assert not frame["peaks"][i].empty

    def test_merge_preserves_frame_order(self):
        """Merged results are sorted by frame_index."""
        from XRD.core.gsas_processing import _merge_peak_split_results

        # Submit in reverse order
        results = [
            self._make_result(2, [0, 1]),
            self._make_result(0, [0, 1]),
            self._make_result(1, [0, 1]),
            self._make_result(2, [2, 3]),
            self._make_result(0, [2, 3]),
            self._make_result(1, [2, 3]),
        ]
        merged = _merge_peak_split_results(results, 4)
        assert len(merged) == 3
        # Check frame order via peak data
        assert merged[0]["peaks"][0].iloc[0]["frame"] == 0
        assert merged[1]["peaks"][0].iloc[0]["frame"] == 1
        assert merged[2]["peaks"][0].iloc[0]["frame"] == 2

    def test_merge_powder_from_first(self):
        """Powder data taken from first contributor."""
        from XRD.core.gsas_processing import _merge_peak_split_results

        r1 = self._make_result(0, [0, 1])
        r2 = self._make_result(0, [2, 3])
        r2["powder"] = {"two_theta": np.zeros(100), "avg_yobs": np.zeros(100)}
        merged = _merge_peak_split_results([r1, r2], 4)
        # Should use r1's powder data (non-zero)
        assert np.all(merged[0]["powder"]["avg_yobs"] == 1.0)

    def test_merge_handles_none_results(self):
        """None and invalid results are skipped."""
        from XRD.core.gsas_processing import _merge_peak_split_results

        results = [
            None,
            self._make_result(0, [0, 1]),
            "error string",
            self._make_result(0, [2, 3]),
        ]
        merged = _merge_peak_split_results(results, 4)
        assert len(merged) == 1

    def test_merge_no_peak_indices(self):
        """Results without peak_indices (normal mode) are handled."""
        from XRD.core.gsas_processing import _merge_peak_split_results

        result = self._make_result(0, [0, 1, 2, 3])
        result["peak_indices"] = None
        merged = _merge_peak_split_results([result], 4)
        assert len(merged) == 1
        for i in range(4):
            assert not merged[0]["peaks"][i].empty

    def test_merge_empty_results(self):
        """Empty results list returns empty."""
        from XRD.core.gsas_processing import _merge_peak_split_results

        merged = _merge_peak_split_results([], 4)
        assert len(merged) == 0
