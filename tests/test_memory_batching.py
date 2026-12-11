# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""Tests for memory-aware integration batching (the local OOM fix).

Covers the pure helpers in ``XRD/core/dispatch.py`` (``estimate_bytes_per_frame``,
``compute_memory_budget``, ``_distribute_frames_by_memory``) and the zarr
short-write guard in ``XRD/visualization/plotting.py`` (``_verify_zarr_store``).
These are RAM/GSAS-free and run everywhere; a fork-guarded case checks that the
LocalExecutor ``max_in_flight`` throttle preserves ordered results.
"""

import sys

import pytest

from XRD.core.dispatch import (
    BASE_RESERVE_BYTES,
    _distribute_frames_by_memory,
    compute_memory_budget,
    estimate_bytes_per_frame,
)

DET = (1475, 1679)  # the 5A2 detector from the failing run
BPF = estimate_bytes_per_frame(DET)  # ~29.7 MB worst-case


# --------------------------------------------------------------------------- #
# estimate_bytes_per_frame
# --------------------------------------------------------------------------- #


def test_estimate_bytes_per_frame_math():
    assert estimate_bytes_per_frame((10, 20), dtype_bytes=8, retention_mult=1.0) == 1600
    assert estimate_bytes_per_frame((10, 20), dtype_bytes=4, retention_mult=2.0) == 1600


def test_estimate_bytes_per_frame_detector_worst_case():
    # 1475*1679*8*1.5
    assert int(1475 * 1679 * 8 * 1.5) == BPF
    assert 29_000_000 < BPF < 30_000_000


# --------------------------------------------------------------------------- #
# compute_memory_budget
# --------------------------------------------------------------------------- #


def test_budget_subtracts_parent_output_and_reserve():
    avail = 128 * 1024**3
    budget = compute_memory_budget(avail, n_frames=6750, n_azimuths=72, safety_fraction=0.7)
    parent = 6750 * 72 * 2500 * 4
    assert budget == int(avail * 0.7) - parent - BASE_RESERVE_BYTES
    assert budget > 0


def test_budget_clamps_to_zero_when_ram_too_small():
    # 4 GB machine cannot even hold the 4.86 GB parent array → budget floors at 0.
    budget = compute_memory_budget(4 * 1024**3, n_frames=6750, n_azimuths=72)
    assert budget == 0


# --------------------------------------------------------------------------- #
# _distribute_frames_by_memory — coverage / ordering invariants
# --------------------------------------------------------------------------- #


def _flatten(chunks):
    return [f for c in chunks for f in c]


@pytest.mark.parametrize("n_frames", [1, 2, 15, 422, 6750])
@pytest.mark.parametrize("budget", [0, 1, 10**7, 10**9, 10**12])
def test_chunks_cover_all_frames_in_order(n_frames, budget):
    frames = list(range(n_frames))
    chunks, eff, batch = _distribute_frames_by_memory(
        frames, n_workers=16, budget_bytes=budget, bytes_per_frame=BPF
    )
    # Every frame present exactly once, order preserved.
    assert _flatten(chunks) == frames
    # Always makes progress: >= 1 chunk, batch >= 1, no empty chunks.
    assert len(chunks) >= 1
    assert batch >= 1
    assert all(len(c) >= 1 for c in chunks)
    assert 1 <= eff <= 16


def test_empty_input():
    assert _distribute_frames_by_memory([], 8, budget_bytes=10**9, bytes_per_frame=BPF) == (
        [],
        0,
        0,
    )


def test_tiny_budget_degrades_to_single_frame_serial():
    frames = list(range(100))
    chunks, eff, batch = _distribute_frames_by_memory(
        frames, n_workers=16, budget_bytes=0, bytes_per_frame=BPF
    )
    assert batch == 1
    assert eff == 1
    assert len(chunks) == 100  # fully serialized, one frame per item


def test_force_batch_size_overrides_memory():
    frames = list(range(100))
    chunks, eff, batch = _distribute_frames_by_memory(
        frames, n_workers=16, budget_bytes=0, bytes_per_frame=BPF, force_batch_size=25
    )
    assert batch == 25
    assert [len(c) for c in chunks] == [25, 25, 25, 25]
    assert eff == 4  # ceil(100/25)


def test_peak_resident_within_budget():
    # effective_workers × batch_size frames must fit the budget (the whole point).
    frames = list(range(6750))
    for avail_gb in (16, 32, 128):
        budget = compute_memory_budget(int(avail_gb * 1024**3 * 0.9), n_frames=6750, n_azimuths=72)
        chunks, eff, batch = _distribute_frames_by_memory(
            frames, n_workers=16, budget_bytes=budget, bytes_per_frame=BPF
        )
        assert _flatten(chunks) == frames
        if budget > 0:
            # Peak resident (eff × batch × bpf) stays within budget (+1 frame rounding).
            assert eff * batch * BPF <= budget + BPF


def test_128gb_makes_many_small_chunks_not_one_per_worker():
    # Regression: the old code made exactly n_workers (16) chunks of ~422 frames.
    frames = list(range(6750))
    budget = compute_memory_budget((120 * 1024**3), n_frames=6750, n_azimuths=72)
    chunks, _eff, batch = _distribute_frames_by_memory(
        frames, n_workers=16, budget_bytes=budget, bytes_per_frame=BPF
    )
    assert len(chunks) > 16  # many small chunks, not one big chunk per worker
    assert batch < 422  # each chunk far smaller than the OOM-causing 422


# --------------------------------------------------------------------------- #
# _verify_zarr_store (short-write guard)
# --------------------------------------------------------------------------- #


def test_verify_zarr_store_happy_shape_and_sum(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("zarr")
    pytest.importorskip("dask")
    import zarr

    from XRD.visualization.plotting import _verify_zarr_store

    rng = np.random.default_rng(0)
    arr = rng.random((30, 4, 10), dtype="float32")  # non-zero, like real data
    store = str(tmp_path / "intensity.zarr")
    z = zarr.open(store, mode="w", shape=arr.shape, dtype="float32", chunks=(10, 4, 10))
    z[:] = arr

    # Full write: shape + signal sum match → returns frame count.
    assert _verify_zarr_store(store, expected_array=arr) == 30

    # Shape mismatch → corrupt/short write.
    with pytest.raises(RuntimeError):
        _verify_zarr_store(store, expected_array=np.zeros((99, 4, 10), dtype="float32"))

    # Signal mismatch (disk has less than expected, i.e. a truncation) → raises.
    with pytest.raises(RuntimeError):
        _verify_zarr_store(store, expected_array=arr * 2.0)


def test_verify_zarr_store_allzero_is_ok(tmp_path):
    # Legitimately all-zero data must NOT be flagged (regression: nchunks_initialized
    # would falsely report 0/N chunks for all-fill-value data).
    np = pytest.importorskip("numpy")
    pytest.importorskip("zarr")
    pytest.importorskip("dask")
    import zarr

    from XRD.visualization.plotting import _verify_zarr_store

    arr = np.zeros((30, 4, 10), dtype="float32")
    store = str(tmp_path / "intensity.zarr")
    z = zarr.open(store, mode="w", shape=arr.shape, dtype="float32", chunks=(10, 4, 10))
    z[:] = arr
    assert _verify_zarr_store(store, expected_array=arr) == 30


# --------------------------------------------------------------------------- #
# Executor API: max_in_flight accepted; throttle preserves order (fork only)
# --------------------------------------------------------------------------- #


def test_serial_executor_accepts_max_in_flight():
    from XRD.hpc.cluster import SerialExecutor

    ex = SerialExecutor()
    assert ex.map(abs, [-1, -2, -3], max_in_flight=1) == [1, 2, 3]
    assert ex.is_shared_memory() is True


def _double(x):
    return x * 2


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="ProcessPool 'spawn' bootstrap is unpicklable under pytest's mocked "
    "sys.modules on Windows; covered on Linux CI (fork) and isolated runs.",
)
def test_local_map_throttle_preserves_order():
    from XRD.hpc.cluster import LocalExecutor

    ex = LocalExecutor(n_workers=4)
    try:
        out = ex.map(_double, list(range(20)), max_in_flight=2)
    finally:
        ex.close()
    assert out == [i * 2 for i in range(20)]


# --------------------------------------------------------------------------- #
# Pipeline wiring: _chunk_frames_for_integration end-to-end (simulated memory)
# --------------------------------------------------------------------------- #


class _FakeExec:
    def __init__(self, shared=True, memory_fraction=None, force_batch_size=None):
        self._shared = shared
        self.memory_fraction = memory_fraction
        self.force_batch_size = force_batch_size

    def is_shared_memory(self):
        return self._shared


class _FakeParams:
    detector_size = (1475, 1679)
    spacing = 5

    def total_angle(self):
        return 360.0


def _patch_available(monkeypatch, avail_bytes):
    import types

    import psutil

    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: types.SimpleNamespace(available=avail_bytes)
    )


def test_chunker_shared_big_ram_many_small_chunks(monkeypatch):
    from XRD.core.pipeline import _chunk_frames_for_integration

    _patch_available(monkeypatch, 120 * 1024**3)
    frames = list(range(6750))
    chunks, eff = _chunk_frames_for_integration(
        frames, _FakeExec(shared=True), _FakeParams(), 16, len(frames), "sample"
    )
    assert [f for c in chunks for f in c] == frames  # full coverage, in order
    assert len(chunks) > 16  # NOT one chunk per worker (the old OOM behavior)
    assert 1 <= eff <= 16


def test_chunker_shared_tiny_ram_serializes(monkeypatch):
    from XRD.core.pipeline import _chunk_frames_for_integration

    _patch_available(monkeypatch, 2 * 1024**3)  # below parent array + reserve → budget 0
    frames = list(range(500))
    chunks, eff = _chunk_frames_for_integration(
        frames, _FakeExec(shared=True), _FakeParams(), 16, len(frames), "sample"
    )
    assert [f for c in chunks for f in c] == frames
    assert eff == 1
    assert all(len(c) == 1 for c in chunks)  # one frame at a time — bounded, still runs


def test_chunker_distributed_keeps_strided_one_per_worker(monkeypatch):
    from XRD.core.pipeline import _chunk_frames_for_integration

    # MPI path must be untouched: exactly min(n_workers, n_frames) chunks, no memory calc.
    _patch_available(monkeypatch, 1 * 1024**3)  # would force batch=1 if it were consulted
    frames = list(range(100))
    chunks, eff = _chunk_frames_for_integration(
        frames, _FakeExec(shared=False), _FakeParams(), 8, len(frames), "sample"
    )
    assert len(chunks) == 8
    assert eff == 8
    assert sorted(f for c in chunks for f in c) == frames


def test_chunker_force_batch_size(monkeypatch):
    from XRD.core.pipeline import _chunk_frames_for_integration

    _patch_available(monkeypatch, 120 * 1024**3)
    frames = list(range(100))
    chunks, eff = _chunk_frames_for_integration(
        frames,
        _FakeExec(shared=True, force_batch_size=10),
        _FakeParams(),
        16,
        len(frames),
        "sample",
    )
    assert [len(c) for c in chunks] == [10] * 10
    assert eff == 10
