# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for the Process tab's drag-and-drop recipe-import helpers
(XRD/gui/widgets/process_tab.py).

These cover the pure, Qt-free logic behind dropping recipe files onto the tab:
``looks_like_recipe`` (structure-only validation, deliberately NOT path
validation) and ``import_recipe_files`` (copy into the workspace, with
invalid-file skipping and name-collision handling). No QApplication needed.

Runnable two ways:
    pytest tests/test_process_tab_import.py
    python tests/test_process_tab_import.py
"""

import json
import os

from XRD.gui.widgets.process_tab import import_recipe_files, looks_like_recipe


def _write(path: str, obj) -> str:
    with open(path, "w", encoding="utf-8") as f:
        if isinstance(obj, str):
            f.write(obj)
        else:
            json.dump(obj, f)
    return path


def _load(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_looks_like_recipe(tmp_path):
    good = _write(str(tmp_path / "good.json"), {"sample": "X", "active_peaks": [{"name": "a"}]})
    bad_json = _write(str(tmp_path / "bad.json"), "{not valid json")
    not_recipe = _write(str(tmp_path / "notrec.json"), {"foo": 1})

    assert looks_like_recipe(good) is True
    assert looks_like_recipe(bad_json) is False
    assert looks_like_recipe(not_recipe) is False
    assert looks_like_recipe(str(tmp_path / "missing.json")) is False


def test_looks_like_recipe_ignores_path_existence(tmp_path):
    """Recipes with unreachable (e.g. /eagle/...) data paths are still valid to stage."""
    eagle = _write(
        str(tmp_path / "eagle.json"),
        {
            "sample": "5A2",
            "images_path": "/eagle/APS_INSITU_STUDY_APP/Data/Mar2023/5A2/Images/nope",
            "active_peaks": [{"name": "FullRange", "limits": [3, 11]}],
        },
    )
    assert looks_like_recipe(eagle) is True


def test_import_copies_valid_skips_invalid(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    good = _write(str(src / "good.json"), {"active_peaks": []})
    bad = _write(str(src / "bad.json"), "{oops")
    not_recipe = _write(str(src / "notrec.json"), {"foo": 1})
    non_json = _write(str(src / "note.txt"), "hi")

    dest = str(tmp_path / "ws" / "Params" / "recipes")
    copied, invalid, collisions = import_recipe_files([good, bad, not_recipe, non_json], dest)

    assert copied == ["good.json"]
    assert set(invalid) == {bad, not_recipe, non_json}
    assert collisions == []
    assert os.path.exists(os.path.join(dest, "good.json"))


def test_import_collision_then_overwrite(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    good = _write(str(src / "good.json"), {"active_peaks": [], "v": 1})
    dest = str(tmp_path / "ws" / "Params" / "recipes")

    first, _, _ = import_recipe_files([good], dest)
    assert first == ["good.json"]

    # Re-import a *different* source with the same basename → collision, no copy.
    src2 = tmp_path / "src2"
    src2.mkdir()
    good2 = _write(str(src2 / "good.json"), {"active_peaks": [], "v": 2})
    copied2, _, collisions2 = import_recipe_files([good2], dest)
    assert copied2 == []
    assert collisions2 == ["good.json"]
    assert _load(os.path.join(dest, "good.json"))["v"] == 1

    # With overwrite=True the destination is replaced.
    copied3, _, collisions3 = import_recipe_files([good2], dest, overwrite=True)
    assert copied3 == ["good.json"]
    assert collisions3 == []
    assert _load(os.path.join(dest, "good.json"))["v"] == 2


def test_import_source_equals_dest_is_present_not_collision(tmp_path):
    dest = str(tmp_path / "Params" / "recipes")
    os.makedirs(dest)
    inplace = _write(os.path.join(dest, "already.json"), {"active_peaks": []})

    copied, invalid, collisions = import_recipe_files([inplace], dest)
    assert copied == ["already.json"]
    assert invalid == []
    assert collisions == []


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    tmp = Path(tempfile.mkdtemp())
    test_looks_like_recipe(tmp / "a")
    (tmp / "a").mkdir(parents=True, exist_ok=True)
    # Re-run each with fresh dirs for the __main__ path.
    for i, fn in enumerate(
        [
            test_looks_like_recipe,
            test_looks_like_recipe_ignores_path_existence,
            test_import_copies_valid_skips_invalid,
            test_import_collision_then_overwrite,
            test_import_source_equals_dest_is_present_not_collision,
        ]
    ):
        d = tmp / f"case{i}"
        d.mkdir(parents=True, exist_ok=True)
        fn(d)
    print("All process_tab import helper tests passed.")
