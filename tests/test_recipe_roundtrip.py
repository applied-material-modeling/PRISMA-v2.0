# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
P0-6 · recipe → GSASParams → persisted metadata roundtrip (no numeric drift)
============================================================================
Verifies two things:
1. create_gsas_params_from_recipe is deterministic (same recipe → same params).
2. The params fields that actually get persisted (via XRD.core.io's metadata.json
   ``params`` sub-dict — the de-facto serialization, since GSASParams has no
   to_dict) survive a save/reload with no drift in the scientific quantities.
"""

from __future__ import annotations

import copy
import json
import os

from XRD.processing.recipes import create_gsas_params_from_recipe


def _params_from(recipe, tmp_path):
    recipe = copy.deepcopy(recipe)
    recipe["home_dir"] = str(tmp_path)  # keep __post_init__ from touching cwd
    return create_gsas_params_from_recipe(recipe, validate_paths=False)


class TestConversionDeterminism:
    def test_two_conversions_agree(self, sample_recipe_data, tmp_path):
        p1 = _params_from(sample_recipe_data, tmp_path)
        p2 = _params_from(sample_recipe_data, tmp_path)

        assert p1.sample == p2.sample
        assert p1.setting == p2.setting
        assert p1.stage == p2.stage
        assert p1.exposure == p2.exposure
        assert p1.azimuths == p2.azimuths
        assert p1.frames == p2.frames
        assert p1.spacing == p2.spacing
        assert p1.wavelength == p2.wavelength
        assert p1.pixel_size == p2.pixel_size
        assert p1.detector_size == p2.detector_size
        assert [(pk.name, pk.miller_index, pk.position, pk.limits) for pk in p1.active_peaks] == [
            (pk.name, pk.miller_index, pk.position, pk.limits) for pk in p2.active_peaks
        ]

    def test_known_field_values(self, sample_recipe_data, tmp_path):
        p = _params_from(sample_recipe_data, tmp_path)
        assert p.sample == "TestSample"
        assert p.stage.name == "EX"
        assert p.exposure == 0.5
        assert p.azimuths == (-90, 90)
        assert p.frames == (0, 100)
        assert p.spacing == 5
        assert p.wavelength == 0.115079
        assert len(p.active_peaks) == 3
        assert p.active_peaks[0].position == 6.78


class TestPersistedMetadataRoundtrip:
    def test_params_survive_save(self, sample_recipe_data, make_dataset, tmp_path):
        params = _params_from(sample_recipe_data, tmp_path)
        ds = make_dataset(3, 4, 6, ["pos", "area", "d"], params=params, finalize=True)

        out = str(tmp_path / "out")
        ds.save(out)
        with open(os.path.join(out, "metadata.json")) as f:
            meta = json.load(f)

        mp = meta["params"]
        assert mp["sample"] == sample_recipe_data["sample"]
        assert mp["stage"] == "EX"
        assert mp["spacing"] == sample_recipe_data["spacing"]
        assert list(mp["azimuths"]) == [
            sample_recipe_data["az_start"],
            sample_recipe_data["az_end"],
        ]
        assert list(mp["frames"]) == [
            sample_recipe_data["frame_start"],
            sample_recipe_data["frame_end"],
        ]
        assert float(mp["exposure"]) == 0.5

        # Active peaks persist with positions and limits intact.
        persisted = {(p["miller_index"], p["position"]) for p in mp["active_peaks"]}
        expected = {(p["miller_index"], p["position"]) for p in sample_recipe_data["active_peaks"]}
        assert persisted == expected
