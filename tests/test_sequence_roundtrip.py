# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
P0-9 · sequence split/combine data integrity
=============================================
split_recipe_by_peaks fans a multi-peak recipe into single-peak sub-recipes;
combine_datasets reassembles the per-peak results into one multi-peak dataset.
The reassembly must preserve each peak's data, reference values, and failed
frames exactly — a silent misalignment here mislabels which strain belongs to
which reflection.
"""

from __future__ import annotations

import copy

import numpy as np

from XRD.processing.sequence_utils import combine_datasets, split_recipe_by_peaks

COLS = ["pos", "area", "d"]


class TestSplitRecipeByPeaks:
    def test_splits_into_single_peak_recipes(self, sample_recipe_data):
        subs = split_recipe_by_peaks(sample_recipe_data)
        assert len(subs) == 3
        for sub in subs:
            assert len(sub["active_peaks"]) == 1

    def test_deep_copy_isolation(self, sample_recipe_data):
        original_pos = sample_recipe_data["active_peaks"][0]["position"]
        subs = split_recipe_by_peaks(sample_recipe_data)
        subs[0]["active_peaks"][0]["position"] = 999.0
        # Mutating a sub-recipe must not touch the original or siblings.
        assert sample_recipe_data["active_peaks"][0]["position"] == original_pos
        assert subs[1]["active_peaks"][0]["position"] != 999.0

    def test_single_peak_recipe_returned_as_is(self, sample_recipe_data):
        recipe = copy.deepcopy(sample_recipe_data)
        recipe["active_peaks"] = [recipe["active_peaks"][0]]
        subs = split_recipe_by_peaks(recipe)
        assert len(subs) == 1
        assert subs[0] is recipe  # documented: <=1 peak → no copy


class TestCombineDatasets:
    def _single_peak(self, make_dataset, params, fill, n_frames=3, n_azimuths=4):
        data = np.full((1, n_frames, n_azimuths, len(COLS)), fill, dtype="float32")
        return make_dataset(1, n_frames, n_azimuths, COLS, data=data, params=params, finalize=False)

    def test_per_peak_data_preserved(self, make_dataset, real_gsas_params):
        fills = [10.0, 20.0, 30.0]
        subs = [self._single_peak(make_dataset, real_gsas_params, f) for f in fills]
        combined = combine_datasets(subs, real_gsas_params)

        assert combined.n_peaks == 3
        data = combined.data.compute()
        for i, fill in enumerate(fills):
            assert np.allclose(data[i], fill), f"peak {i} data mismatch"

    def test_reference_values_stacked_per_peak(self, make_dataset, real_gsas_params):
        subs = []
        for i, fill in enumerate([10.0, 20.0, 30.0]):
            ds = self._single_peak(make_dataset, real_gsas_params, fill)
            ds.reference_values = {"d": np.full((1, 4), float(i + 1), dtype="float32")}
            subs.append(ds)
        combined = combine_datasets(subs, real_gsas_params)

        assert combined.reference_values is not None
        ref_d = combined.reference_values["d"]
        assert ref_d.shape == (3, 4)
        for i in range(3):
            assert np.allclose(ref_d[i], float(i + 1))
        # reference_d mirrors reference_values["d"].
        np.testing.assert_array_equal(combined.reference_d, ref_d)

    def test_failed_frames_union_sorted(self, make_dataset, real_gsas_params):
        subs = [self._single_peak(make_dataset, real_gsas_params, f) for f in (10.0, 20.0, 30.0)]
        subs[0].failed_frames = [2, 0]
        subs[1].failed_frames = [1, 2]
        subs[2].failed_frames = None
        combined = combine_datasets(subs, real_gsas_params)
        assert combined.failed_frames == [0, 1, 2]

    def test_combined_dataset_survives_roundtrip(
        self, make_dataset, real_gsas_params, assert_dataset_roundtrip, tmp_path
    ):
        subs = [self._single_peak(make_dataset, real_gsas_params, f) for f in (10.0, 20.0, 30.0)]
        combined = combine_datasets(subs, real_gsas_params)
        assert_dataset_roundtrip(combined, tmp_path / "combined_rt")
