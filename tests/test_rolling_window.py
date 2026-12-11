# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
P0-7 · rolling-window pre-fit smoothing numerical correctness
=============================================================
XRD.processing.rolling.apply_rolling_window had **zero behavioral coverage**.
It replaces each frame's Yobs with the mean/sum over a ±window neighborhood
along the frame axis, grouped by azimuth, with shrink-at-edges and NaN-aware
means. These tests pin the exact arithmetic and the grouping guarantee.
"""

from __future__ import annotations

import numpy as np
import pytest

from XRD.processing.rolling import apply_rolling_window


def _yobs(entry):
    """Extract the (possibly rolled) Yobs array from a histogram entry."""
    return np.asarray(entry["hist_data"]["data"][1][1], dtype=float)


def _single_bin_series(synthetic_histogram, values, az_index=0):
    """One histogram per frame, each a 1-bin Yobs, for azimuth az_index."""
    return [
        synthetic_histogram(frame_index=f, az_index=az_index, yobs=[v])
        for f, v in enumerate(values)
    ]


class TestMeanMode:
    def test_center_and_edges_window_1(self, synthetic_histogram):
        hists = _single_bin_series(synthetic_histogram, [10, 20, 30, 40, 50])
        apply_rolling_window(hists, window=1, mode="mean")
        rolled = [float(_yobs(h)[0]) for h in sorted(hists, key=lambda e: e["frame_index"])]
        # ±1 window: f0=mean(10,20)=15; f1=mean(10,20,30)=20; f2=mean(20,30,40)=30;
        # f3=mean(30,40,50)=40; f4=mean(40,50)=45
        assert rolled == pytest.approx([15.0, 20.0, 30.0, 40.0, 45.0])

    def test_window_2(self, synthetic_histogram):
        hists = _single_bin_series(synthetic_histogram, [10, 20, 30, 40, 50])
        apply_rolling_window(hists, window=2, mode="mean")
        rolled = [float(_yobs(h)[0]) for h in sorted(hists, key=lambda e: e["frame_index"])]
        # f0=mean(10,20,30)=20; f2=mean(all)=30; f4=mean(30,40,50)=40
        assert rolled == pytest.approx([20.0, 25.0, 30.0, 35.0, 40.0])


class TestNaNHandling:
    def test_nan_excluded_from_mean(self, synthetic_histogram):
        hists = _single_bin_series(synthetic_histogram, [10.0, np.nan, 30.0])
        apply_rolling_window(hists, window=1, mode="mean")
        rolled = [float(_yobs(h)[0]) for h in sorted(hists, key=lambda e: e["frame_index"])]
        # f1 window = (10, nan, 30) → nan excluded → mean(10,30)=20
        assert rolled[1] == pytest.approx(20.0)
        assert rolled[0] == pytest.approx(10.0)  # (10, nan) → 10

    def test_all_nan_window_is_nan_not_zero(self, synthetic_histogram):
        hists = _single_bin_series(synthetic_histogram, [np.nan, np.nan, np.nan])
        apply_rolling_window(hists, window=1, mode="mean")
        for h in hists:
            assert np.isnan(_yobs(h)[0])


class TestSumMode:
    def test_sum_does_not_divide(self, synthetic_histogram):
        hists = _single_bin_series(synthetic_histogram, [10, 20, 30, 40, 50])
        apply_rolling_window(hists, window=1, mode="sum")
        rolled = [float(_yobs(h)[0]) for h in sorted(hists, key=lambda e: e["frame_index"])]
        # f2 sum = 20+30+40 = 90; f0 = 10+20 = 30; f4 = 40+50 = 90
        assert rolled == pytest.approx([30.0, 60.0, 90.0, 120.0, 90.0])


class TestAzimuthGrouping:
    def test_no_cross_azimuth_mixing(self, synthetic_histogram):
        az0 = _single_bin_series(synthetic_histogram, [10, 20, 30], az_index=0)
        az1 = _single_bin_series(synthetic_histogram, [100, 200, 300], az_index=1)
        combined = az0 + az1
        apply_rolling_window(combined, window=1, mode="mean")

        def val(entries, frame):
            e = next(x for x in entries if x["frame_index"] == frame)
            return float(_yobs(e)[0])

        # az0 middle = mean(10,20,30)=20; az1 middle = mean(100,200,300)=200.
        # If groups leaked into each other these would be contaminated.
        assert val(az0, 1) == pytest.approx(20.0)
        assert val(az1, 1) == pytest.approx(200.0)

    def test_multibin_yobs_rolls_per_bin(self, synthetic_histogram):
        # Two bins per frame; rolling is independent per bin.
        hists = [
            synthetic_histogram(frame_index=0, az_index=0, yobs=[10.0, 1.0]),
            synthetic_histogram(frame_index=1, az_index=0, yobs=[20.0, 3.0]),
            synthetic_histogram(frame_index=2, az_index=0, yobs=[30.0, 5.0]),
        ]
        apply_rolling_window(hists, window=1, mode="mean")
        mid = _yobs(next(h for h in hists if h["frame_index"] == 1))
        assert mid == pytest.approx([20.0, 3.0])  # per-bin mean of neighbors


class TestGuards:
    def test_window_zero_is_passthrough(self, synthetic_histogram):
        hists = _single_bin_series(synthetic_histogram, [10, 20, 30])
        result = apply_rolling_window(hists, window=0, mode="mean")
        assert result is hists
        rolled = [float(_yobs(h)[0]) for h in sorted(hists, key=lambda e: e["frame_index"])]
        assert rolled == pytest.approx([10.0, 20.0, 30.0])  # unchanged

    def test_bad_mode_raises(self, synthetic_histogram):
        hists = _single_bin_series(synthetic_histogram, [10, 20, 30])
        with pytest.raises(ValueError, match="mean.*sum|sum.*mean|mode"):
            apply_rolling_window(hists, window=1, mode="median")
