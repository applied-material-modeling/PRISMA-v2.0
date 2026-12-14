# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""Tests for _reassemble_frame_results powder averaging (ragged-length guard).

Uniform-length yobs must average exactly as before (identical); ragged yobs must
degrade gracefully instead of aborting the run (numpy 2.x raises on np.mean/np.stack
over unequal-length arrays).
"""

import numpy as np
import pandas as pd

from XRD.core.data_structures import GSASParams, PeakParams, Stages
from XRD.core.dispatch import _reassemble_frame_results


def _params():
    return GSASParams(
        home_dir=".",
        images_path=".",
        refs_path=".",
        control_file="c",
        mask_file="",
        intplot_export=False,
        sample="S",
        setting="t",
        stage=Stages.EX,
        notes="",
        exposure="0.5",
        active_peaks=[PeakParams(name="M", miller_index="211", position=6.78, limits=(6.5, 7.1))],
        azimuths=(-90, 90),
        spacing=90,
        frames=(0, 1),
        step=1,
        pixel_size=(172.0, 172.0),
        wavelength=0.1729,
        detector_size=(1475, 1679),
    )  # total_angle 180 / spacing 90 -> 2 azimuths, 1 peak


def _hist(frame, az, n):
    return {
        "frame_index": frame,
        "az_index": az,
        "peak_results": [pd.DataFrame([{"pos": 6.78, "area": 1.0}])],
        "yobs": np.ones(n, dtype=float) * (az + 1),
        "two_theta": np.linspace(5.5, 8.0, n),
    }


def test_reassemble_uniform_yobs_averages_identically():
    batch = [_hist(0, 0, 2500), _hist(0, 1, 2500)]
    res = _reassemble_frame_results([batch], _params())
    assert len(res) == 1
    pw = res[0]["powder"]
    assert "avg_yobs" in pw and len(pw["avg_yobs"]) == 2500
    expected = np.mean([np.ones(2500) * 1, np.ones(2500) * 2], axis=0)  # what np.mean gave before
    assert np.array_equal(pw["avg_yobs"], expected)


def test_reassemble_ragged_yobs_does_not_crash():
    batch = [_hist(0, 0, 2500), _hist(0, 1, 2499)]  # ragged — would raise pre-guard
    res = _reassemble_frame_results([batch], _params())  # must not raise
    assert len(res) == 1
    pw = res[0]["powder"]
    assert "avg_yobs" not in pw  # averaged powder skipped gracefully
    assert pw.get("two_theta") is not None
