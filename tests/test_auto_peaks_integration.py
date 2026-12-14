# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""Tests for automatic peak detection wired into the processing pipeline.

Covers both integration layers without needing GSAS-II:
  * Layer 1 (recipe-load): fill_active_peaks_from_recipe + validator relaxation.
  * Layer 2 (in-run):       ensure_active_peaks + pattern_from_integration.
"""
import numpy as np
import pytest

from XRD.core.auto_peaks_integration import (
    auto_peaks_enabled,
    detect_active_peaks,
    ensure_active_peaks,
    fill_active_peaks_from_recipe,
    pattern_from_integration,
    read_xy,
)
from XRD.processing.recipe_validator import RecipeValidator


def _synthetic_pattern():
    """A clean pattern with three well-separated peaks."""
    x = np.linspace(2.0, 12.0, 2500)
    y = np.full_like(x, 5.0)
    for pos, amp in [(4.76, 300.0), (6.90, 200.0), (8.45, 150.0)]:
        y += amp * np.exp(-0.5 * ((x - pos) / 0.03) ** 2)
    return x, y


def test_read_xy_roundtrip(tmp_path):
    x, y = _synthetic_pattern()
    p = tmp_path / "pat.csv"
    np.savetxt(p, np.column_stack([x, y]), delimiter=",")
    xx, yy = read_xy(str(p))
    assert xx.shape == x.shape and yy.shape == y.shape
    assert np.allclose(xx[0], x[0])


def test_detect_active_peaks_finds_planted():
    x, y = _synthetic_pattern()
    peaks = detect_active_peaks(x, y)
    positions = [p.position for p in peaks]
    for planted in (4.76, 6.90, 8.45):
        assert any(abs(pos - planted) < 0.05 for pos in positions), planted
    # PeakParams shape: name/miller/limits populated
    assert peaks[0].name.startswith("auto")
    assert len(peaks[0].limits) == 2


# ---------------------------------------------------------------- Layer 1 #


def test_layer1_fill_from_recipe(tmp_path):
    x, y = _synthetic_pattern()
    p = tmp_path / "pat.xy"
    np.savetxt(p, np.column_stack([x, y]))
    recipe = {"auto_peaks": True, "auto_peaks_pattern": str(p)}
    peaks = fill_active_peaks_from_recipe(recipe)
    assert peaks and len(peaks) >= 3


def test_layer1_guards():
    assert auto_peaks_enabled({"auto_peaks": True}) is True
    assert auto_peaks_enabled({}) is False
    # disabled -> None
    assert fill_active_peaks_from_recipe({"auto_peaks": False}) is None
    # enabled but no pattern -> None (deferred to in-run layer)
    assert fill_active_peaks_from_recipe({"auto_peaks": True}) is None


def test_layer1_bad_pattern_raises():
    # enabled with a pattern that cannot be read -> loud failure, not silent empty
    with pytest.raises((ValueError, OSError)):
        fill_active_peaks_from_recipe(
            {"auto_peaks": True, "auto_peaks_pattern": "does_not_exist.xy"}
        )


# -------------------------------------------------------------- Validator #

_BASE_RECIPE = {
    "sample": "S",
    "setting": "Cont",
    "stage": "IN",
    "control_file": "c.imctrl",
    "az_start": -180,
    "az_end": 180,
    "frame_start": 0,
    "frame_end": 10,
    "spacing": 5,
    "step": 1,
    "images_path": "imgs",
}


def test_validator_rejects_no_peaks_no_auto():
    with pytest.raises(ValueError):
        RecipeValidator(dict(_BASE_RECIPE)).validate_structure()


def test_validator_accepts_auto_peaks_without_active_peaks():
    # auto_peaks on, active_peaks omitted entirely -> structure is valid
    RecipeValidator({**_BASE_RECIPE, "auto_peaks": True}).validate_structure()


# ---------------------------------------------------------------- Layer 2 #


class _FakeParams:
    """Minimal stand-in for GSASParams for the in-run hook (no GSAS-II needed)."""

    def __init__(self, auto=True, peaks=None, options=None):
        self.active_peaks = peaks if peaks is not None else []
        self.auto_peaks = auto
        self.auto_peaks_options = options


def test_layer2_ensure_fills_when_empty():
    x, y = _synthetic_pattern()
    params = _FakeParams(auto=True)
    added = ensure_active_peaks(params, two_theta=x, intensity=y)
    assert added is True
    assert len(params.active_peaks) >= 3


def test_layer2_noop_when_peaks_present():
    x, y = _synthetic_pattern()
    params = _FakeParams(auto=True, peaks=["existing"])
    assert ensure_active_peaks(params, two_theta=x, intensity=y) is False
    assert params.active_peaks == ["existing"]


def test_layer2_noop_when_auto_off():
    x, y = _synthetic_pattern()
    params = _FakeParams(auto=False)
    assert ensure_active_peaks(params, two_theta=x, intensity=y) is False
    assert params.active_peaks == []


def test_layer2_uses_dataset_pattern():
    x, y = _synthetic_pattern()

    class _DS:
        two_theta = x
        intensity_avg = np.vstack([y, y])  # (n_frames, n_bins)

    params = _FakeParams(auto=True)
    assert ensure_active_peaks(params, dataset=_DS()) is True
    assert len(params.active_peaks) >= 3


def test_pattern_from_integration_collapses_azimuths():
    x, y = _synthetic_pattern()
    frames = [
        [{"two_theta": x, "intensity": y}, {"two_theta": x, "intensity": y}],
        [{"two_theta": x, "intensity": y}],
    ]
    tt, inten = pattern_from_integration(frames)
    assert tt is not None and tt.shape == x.shape
    assert inten.shape == x.shape
    # empty / malformed input -> (None, None)
    assert pattern_from_integration([]) == (None, None)
    assert pattern_from_integration([[{"bad": 1}]]) == (None, None)
