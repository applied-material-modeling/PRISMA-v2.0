# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""Unit tests for .immask file loading in _apply_masks (no GSAS-II needed).

Verifies the re-enabled mask-file loading: simple masks (Points/Rings/Arcs) are
applied, polygon/frame masks are dropped (GSAS-II #315), and the path is a no-op
when no mask file is set — so recipes without a mask file are unaffected.
"""

from types import SimpleNamespace

from XRD.core.gsas.project import _apply_masks


class FakeImage:
    """Minimal stand-in for a GSAS-II G2Image used by _apply_masks."""

    def __init__(self, file_masks, has_masks=True):
        self._empty = {
            "Points": [],
            "Rings": [],
            "Arcs": [],
            "Polygons": [],
            "Frames": [],
            "Thresholds": [(0, 1e9), [0, 1e9]],
        }
        self.data = {"Masks": dict(self._empty)} if has_masks else {}
        self._file_masks = file_masks  # what loadMasks() would read from the file
        self.pixel_mask_calls = 0
        self.init_calls = 0

    def initMasks(self):
        self.init_calls += 1
        self.data["Masks"] = dict(self._empty)

    def loadMasks(self, filename, ignoreThreshold=False):
        # Faithful to GSAS-II readMasks (GSASIIfiles.readMasks): it copies the
        # file's "Thresholds" into data['Masks'] UNLESS ignoreThreshold=True.
        # NOTE: the real default is ignoreThreshold=False (reads them), which its
        # own docstring wrongly claims it ignores — hence _apply_masks must pass
        # ignoreThreshold=True explicitly.
        for k, v in self._file_masks.items():
            if k != "Thresholds" or not ignoreThreshold:
                self.data["Masks"][k] = v

    def GeneratePixelMask(self, *a, **k):
        self.pixel_mask_calls += 1


def _params(mask_file="", mask_sigma=None, mask_threshold_min=None, mask_threshold_max=None):
    return SimpleNamespace(
        mask_file=mask_file,
        mask_sigma=mask_sigma,
        mask_threshold_min=mask_threshold_min,
        mask_threshold_max=mask_threshold_max,
    )


def test_mask_file_applies_simple_masks_and_drops_polygons(tmp_path):
    mf = tmp_path / "m.immask"
    mf.write_text("Points:[[126.678, 66.134, 1.0]]\n")  # content irrelevant (loadMasks mocked)
    img = FakeImage(
        {
            "Points": [[126.678, 66.134, 1.0]],
            "Rings": [[6.78, 0.1]],
            "Arcs": [[6.78, 90.0, 20.0, 0.1]],
            "Polygons": [[[1, 2], [3, 4], [5, 6]]],
            "Frames": [[[0, 0], [1, 1]]],
        }
    )
    _apply_masks(img, _params(mask_file=str(mf)))
    # Points/Rings/Arcs are the supported "simple" masks — all survive.
    assert img.data["Masks"]["Points"] == [[126.678, 66.134, 1.0]]
    assert img.data["Masks"]["Rings"] == [[6.78, 0.1]]
    assert img.data["Masks"]["Arcs"] == [[6.78, 90.0, 20.0, 0.1]]
    # Polygon/Frame masks are dropped (GSAS-II #315).
    assert img.data["Masks"]["Polygons"] == []
    assert img.data["Masks"]["Frames"] == []


def test_mask_file_thresholds_not_leaked(tmp_path):
    """A .immask Thresholds entry must NOT leak into the active mask.

    Real GSAS-II loadMasks reads the file's Thresholds when ignoreThreshold is
    False (its default), which would silently override the recipe's intensity
    thresholds. _apply_masks must call it with ignoreThreshold=True, so when the
    recipe sets no threshold the mask Thresholds stays at the no-op full range.
    This FAILS on the pre-fix code (loadMasks called without ignoreThreshold=True).
    """
    mf = tmp_path / "m.immask"
    mf.write_text("Points:[[126.678, 66.134, 1.0]]\nThresholds:[(0, 65000), [500, 40000]]\n")
    img = FakeImage(
        {
            "Points": [[126.678, 66.134, 1.0]],
            "Thresholds": [(0, 65000), [500, 40000]],  # file carries a narrowed threshold
        }
    )
    _apply_masks(img, _params(mask_file=str(mf)))  # recipe sets NO threshold
    assert img.data["Masks"]["Points"] == [[126.678, 66.134, 1.0]]  # simple mask applied
    # The file's threshold must NOT leak — Step 2 (recipe thresholds) stays in control.
    assert img.data["Masks"]["Thresholds"] == [(0, 1e9), [0, 1e9]]


def test_recipe_threshold_takes_precedence_over_file(tmp_path):
    """When the recipe sets a threshold, it governs regardless of the file."""
    mf = tmp_path / "m.immask"
    mf.write_text("Thresholds:[(0, 65000), [500, 40000]]\n")
    img = FakeImage({"Thresholds": [(0, 65000), [500, 40000]]})
    _apply_masks(img, _params(mask_file=str(mf), mask_threshold_min=10, mask_threshold_max=9000))
    assert img.data["Masks"]["Thresholds"][1] == [10, 9000]


def test_initmasks_called_when_data_has_no_masks_key(tmp_path):
    """Defensive initMasks() guard fires when the image has no 'Masks' yet."""
    mf = tmp_path / "m.immask"
    mf.write_text("Points:[[1, 2, 3]]\n")
    img = FakeImage({"Points": [[1, 2, 3]]}, has_masks=False)
    _apply_masks(img, _params(mask_file=str(mf)))
    assert img.init_calls == 1
    assert img.data["Masks"]["Points"] == [[1, 2, 3]]


def test_no_mask_file_is_noop(tmp_path):
    img = FakeImage({"Points": [[1, 2, 3]]})  # would load IF a file were set
    _apply_masks(img, _params(mask_file=""))
    assert img.data["Masks"]["Points"] == []  # nothing loaded — recipes w/o a mask are unaffected


def test_missing_mask_file_is_graceful(tmp_path):
    img = FakeImage({"Points": [[1, 2, 3]]})
    _apply_masks(img, _params(mask_file=str(tmp_path / "nope.immask")))
    assert img.data["Masks"]["Points"] == []  # file absent → skipped, no exception
