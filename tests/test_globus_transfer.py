# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Pure-logic tests for the Globus remote backend (NO network, NO globus install)
==============================================================================
Covers the deterministic path/hash logic in :mod:`XRD.hpc.globus_transfer` and
the pure argument validator :func:`XRD.hpc.globus_compute.validate_and_clamp_submit_args`.
Every assertion runs offline with neither ``globus_sdk`` nor
``globus_compute_sdk`` present.
"""

from __future__ import annotations

import os

import pytest

from XRD.hpc.globus_compute import (
    MAX_NODES,
    MAX_WALLTIME_HOURS,
    MAX_WORKERS_PER_NODE,
    MIN_NODES,
    MIN_WALLTIME_HOURS,
    MIN_WORKERS_PER_NODE,
    validate_and_clamp_submit_args,
)
from XRD.hpc.globus_transfer import (
    RECOMMENDED_SYNC_LEVEL,
    SYNC_LEVEL_CHECKSUM,
    build_transfer_items,
    compute_dataset_hash,
    describe_sync_level,
    hash_file_entries,
    normalize_relpath,
    read_manifest,
    remote_inbox,
    rewrite_recipe_paths,
    write_manifest,
)

REMOTE_HOME = "/eagle/PRISMA/workspace"


def _build_tree(root, files: dict[str, bytes]) -> None:
    """Create files (relpath -> bytes) under ``root``, making parent dirs."""
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


# --------------------------------------------------------------------------- #
# compute_dataset_hash + hash_file_entries
# --------------------------------------------------------------------------- #


class TestComputeDatasetHash:
    def test_deterministic_same_tree(self, tmp_path):
        images = tmp_path / "images"
        _build_tree(images, {"a.tif": b"1111", "sub/b.tif": b"2222"})
        h1 = compute_dataset_hash(str(images))
        h2 = compute_dataset_hash(str(images))
        assert h1 == h2

    def test_returns_16_hex_chars(self, tmp_path):
        images = tmp_path / "images"
        _build_tree(images, {"a.tif": b"x"})
        h = compute_dataset_hash(str(images))
        assert len(h) == 16
        assert all(c in "0123456789abcdef" for c in h)

    def test_matches_manual_posix_entries(self, tmp_path):
        """The walker must POSIX-normalize relpaths and include size + mtime."""
        images = tmp_path / "images"
        _build_tree(images, {"a.tif": b"1111", "sub/b.tif": b"222222"})

        manual = []
        for dirpath, _dirs, names in os.walk(images):
            for name in names:
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, images).replace(os.sep, "/")
                st = os.stat(full)
                manual.append((rel, st.st_size, st.st_mtime_ns))

        assert compute_dataset_hash(str(images)) == hash_file_entries(manual)

    def test_content_change_changes_hash(self, tmp_path):
        images = tmp_path / "images"
        f = images / "a.tif"
        _build_tree(images, {"a.tif": b"short"})
        before = compute_dataset_hash(str(images))
        # Different length -> different size -> different hash.
        f.write_bytes(b"a much longer content payload")
        after = compute_dataset_hash(str(images))
        assert before != after

    def test_missing_directory_is_stable_constant(self, tmp_path):
        missing = tmp_path / "nope"
        assert compute_dataset_hash(str(missing)) == compute_dataset_hash(str(missing))


class TestHashFileEntries:
    def test_separator_normalization_equal(self):
        """Windows-style and POSIX-style relpaths must hash identically."""
        win = [("sub\\deep\\a.tif", 10, 100)]
        posix = [("sub/deep/a.tif", 10, 100)]
        assert hash_file_entries(win) == hash_file_entries(posix)

    def test_order_independent(self):
        a = [("a", 1, 10), ("b", 2, 20)]
        b = [("b", 2, 20), ("a", 1, 10)]
        assert hash_file_entries(a) == hash_file_entries(b)

    def test_size_sensitive(self):
        assert hash_file_entries([("a", 10, 100)]) != hash_file_entries([("a", 11, 100)])

    def test_mtime_sensitive_same_size(self):
        """Same relpath and size but different mtime -> different hash.

        This is exactly the size-only collision the design guards against.
        """
        assert hash_file_entries([("a", 10, 100)]) != hash_file_entries([("a", 10, 200)])

    def test_relpath_sensitive(self):
        assert hash_file_entries([("a", 10, 100)]) != hash_file_entries([("b", 10, 100)])


def test_normalize_relpath():
    assert normalize_relpath("sub\\a.tif") == "sub/a.tif"
    assert normalize_relpath("sub/a.tif") == "sub/a.tif"
    assert normalize_relpath("a\\b\\c") == "a/b/c"


# --------------------------------------------------------------------------- #
# rewrite_recipe_paths
# --------------------------------------------------------------------------- #


def _sample_recipe() -> dict:
    return {
        "sample": "TestSample",
        "stage": "EX",
        "images_path": "C:/Data/raw-images",
        "refs_path": "C:/Data/raw-images/Refs",
        "control_file": "control.gpx",
        "mask_file": "C:/Data/masks/mask.immask",
        "home_dir": "C:/Users/me/workspace",
        "az_start": -90,
        "az_end": 90,
        "active_peaks": [{"name": "Martensite", "position": 6.78}],
    }


class TestRewriteRecipePaths:
    def test_all_path_fields_rewritten_under_inbox(self):
        recipe = _sample_recipe()
        h = "abc123def4567890"
        inbox = remote_inbox(REMOTE_HOME, h)
        out = rewrite_recipe_paths(recipe, REMOTE_HOME, h)

        assert out["images_path"] == f"{inbox}/raw-images"
        assert out["refs_path"] == f"{inbox}/Refs"
        assert out["control_file"] == f"{inbox}/control.gpx"
        assert out["mask_file"] == f"{inbox}/mask.immask"
        assert out["home_dir"] == REMOTE_HOME

    def test_non_path_fields_untouched(self):
        recipe = _sample_recipe()
        out = rewrite_recipe_paths(recipe, REMOTE_HOME, "hash0000hash0000")
        assert out["sample"] == "TestSample"
        assert out["stage"] == "EX"
        assert out["az_start"] == -90
        assert out["az_end"] == 90
        assert out["active_peaks"] == [{"name": "Martensite", "position": 6.78}]

    def test_original_not_mutated(self):
        recipe = _sample_recipe()
        rewrite_recipe_paths(recipe, REMOTE_HOME, "hash0000hash0000")
        assert recipe["images_path"] == "C:/Data/raw-images"
        assert recipe["home_dir"] == "C:/Users/me/workspace"

    def test_absent_and_none_fields_skipped(self):
        recipe = _sample_recipe()
        del recipe["mask_file"]
        recipe["refs_path"] = None
        out = rewrite_recipe_paths(recipe, REMOTE_HOME, "hash0000hash0000")
        assert "mask_file" not in out
        # None refs_path is preserved as-is (skipped), not turned into an inbox path.
        assert out["refs_path"] is None

    def test_windows_and_posix_sources_same_basename(self):
        h = "hash0000hash0000"
        inbox = remote_inbox(REMOTE_HOME, h)
        win = rewrite_recipe_paths({"control_file": "C:\\d\\ctrl.gpx"}, REMOTE_HOME, h)
        posix = rewrite_recipe_paths({"control_file": "/d/ctrl.gpx"}, REMOTE_HOME, h)
        assert win["control_file"] == f"{inbox}/ctrl.gpx"
        assert posix["control_file"] == f"{inbox}/ctrl.gpx"


# --------------------------------------------------------------------------- #
# build_transfer_items
# --------------------------------------------------------------------------- #


class TestBuildTransferItems:
    def test_maps_all_sources_to_inbox_destinations(self):
        recipe = _sample_recipe()
        h = "deadbeefdeadbeef"
        inbox = remote_inbox(REMOTE_HOME, h)
        items = build_transfer_items(recipe, h, REMOTE_HOME)

        by_source = {item["source_path"]: item for item in items}
        assert set(by_source) == {
            "C:/Data/raw-images",
            "C:/Data/raw-images/Refs",
            "control.gpx",
            "C:/Data/masks/mask.immask",
        }
        for item in items:
            assert item["destination_path"].startswith(inbox + "/")

    def test_directories_recursive_files_not(self):
        recipe = _sample_recipe()
        items = build_transfer_items(recipe, "deadbeefdeadbeef", REMOTE_HOME)
        recursive = {item["source_path"]: item["recursive"] for item in items}
        assert recursive["C:/Data/raw-images"] is True  # images dir
        assert recursive["C:/Data/raw-images/Refs"] is True  # refs dir
        assert recursive["control.gpx"] is False  # file
        assert recursive["C:/Data/masks/mask.immask"] is False  # file

    def test_destinations_match_rewritten_recipe(self):
        """TransferIn destinations must equal the recipe's rewritten paths."""
        recipe = _sample_recipe()
        h = "cafebabecafebabe"
        rewritten = rewrite_recipe_paths(recipe, REMOTE_HOME, h)
        items = build_transfer_items(recipe, h, REMOTE_HOME)
        dest_by_source = {item["source_path"]: item["destination_path"] for item in items}
        assert dest_by_source["C:/Data/raw-images"] == rewritten["images_path"]
        assert dest_by_source["control.gpx"] == rewritten["control_file"]
        assert dest_by_source["C:/Data/masks/mask.immask"] == rewritten["mask_file"]
        assert dest_by_source["C:/Data/raw-images/Refs"] == rewritten["refs_path"]

    def test_absent_fields_skipped(self):
        recipe = {"images_path": "C:/Data/imgs"}  # only images
        items = build_transfer_items(recipe, "hash0000hash0000", REMOTE_HOME)
        assert len(items) == 1
        assert items[0]["source_path"] == "C:/Data/imgs"
        assert items[0]["recursive"] is True


# --------------------------------------------------------------------------- #
# sync-level constants + advisory manifest
# --------------------------------------------------------------------------- #


def test_recommended_sync_level_is_checksum():
    assert RECOMMENDED_SYNC_LEVEL == SYNC_LEVEL_CHECKSUM == 3


def test_describe_sync_level():
    assert "checksum" in describe_sync_level(3)
    assert "unknown" in describe_sync_level(99)


class TestManifest:
    def test_missing_manifest_reads_empty(self, tmp_path):
        assert read_manifest(tmp_path / "none.json") == {}

    def test_write_then_read_roundtrip(self, tmp_path):
        path = tmp_path / "manifest.json"
        write_manifest(path, {"dataset_hash": "abc", "remote_inbox": "/eagle/x/inbox/abc"})
        data = read_manifest(path)
        assert data["abc"]["remote_inbox"] == "/eagle/x/inbox/abc"

    def test_corrupt_manifest_reads_empty(self, tmp_path):
        path = tmp_path / "manifest.json"
        path.write_text("{ not valid json", encoding="utf-8")
        assert read_manifest(path) == {}


# --------------------------------------------------------------------------- #
# validate_and_clamp_submit_args (pure; lives in globus_compute)
# --------------------------------------------------------------------------- #

VALID_HOME = "/eagle/PRISMA/workspace"


class TestValidateAndClampNumbers:
    def test_clamps_above_max(self):
        out = validate_and_clamp_submit_args("r.json", VALID_HOME, 1000, 999, 100)
        assert out["num_nodes"] == MAX_NODES == 184
        assert out["workers_per_node"] == MAX_WORKERS_PER_NODE == 128
        assert out["walltime_hours"] == MAX_WALLTIME_HOURS == 24

    def test_clamps_below_min(self):
        out = validate_and_clamp_submit_args("r.json", VALID_HOME, 0, 0, 0)
        assert out["num_nodes"] == MIN_NODES == 1
        assert out["workers_per_node"] == MIN_WORKERS_PER_NODE == 1
        assert out["walltime_hours"] == MIN_WALLTIME_HOURS == 1

    def test_in_range_values_preserved(self):
        out = validate_and_clamp_submit_args("r.json", VALID_HOME, 8, 64, 4)
        assert (out["num_nodes"], out["workers_per_node"], out["walltime_hours"]) == (8, 64, 4)

    def test_numeric_strings_coerced(self):
        out = validate_and_clamp_submit_args("r.json", VALID_HOME, "8", "64", "4")
        assert (out["num_nodes"], out["workers_per_node"], out["walltime_hours"]) == (8, 64, 4)

    def test_non_numeric_rejected(self):
        with pytest.raises(ValueError):
            validate_and_clamp_submit_args("r.json", VALID_HOME, "abc", 64, 4)


class TestValidateRecipeName:
    def test_appends_json_extension(self):
        out = validate_and_clamp_submit_args("myrecipe", VALID_HOME, 4, 64, 2)
        assert out["recipe_name"] == "myrecipe.json"

    def test_valid_name_preserved(self):
        out = validate_and_clamp_submit_args("my_recipe-01.json", VALID_HOME, 4, 64, 2)
        assert out["recipe_name"] == "my_recipe-01.json"

    @pytest.mark.parametrize(
        "bad",
        [
            "../evil.json",
            "..",
            "sub/evil.json",
            "sub\\evil.json",
            "/etc/passwd",
            "a/../b.json",
            "",
        ],
    )
    def test_traversal_and_separators_rejected(self, bad):
        with pytest.raises(ValueError):
            validate_and_clamp_submit_args(bad, VALID_HOME, 4, 64, 2)


class TestValidateHomeRoot:
    def test_home_under_root_ok(self):
        out = validate_and_clamp_submit_args("r.json", "/eagle/PRISMA/ws", 4, 64, 2)
        assert out["home"] == "/eagle/PRISMA/ws"

    def test_home_traversal_rejected(self):
        with pytest.raises(ValueError):
            validate_and_clamp_submit_args("r.json", "/eagle/PRISMA/../../etc", 4, 64, 2)

    def test_home_outside_root_rejected(self):
        with pytest.raises(ValueError):
            validate_and_clamp_submit_args("r.json", "/home/attacker/ws", 4, 64, 2)

    def test_output_dir_traversal_rejected(self):
        with pytest.raises(ValueError):
            validate_and_clamp_submit_args(
                "r.json", VALID_HOME, 4, 64, 2, output_dir="/eagle/../root"
            )

    def test_custom_allowed_root(self):
        out = validate_and_clamp_submit_args(
            "r.json", "/lus/PRISMA/ws", 4, 64, 2, allowed_root="/lus"
        )
        assert out["home"] == "/lus/PRISMA/ws"
