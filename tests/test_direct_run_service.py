# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for the maintainer "direct" remote backend and its wiring:
- DirectComputeRunService state machine (compute-only + transfer paths, failure,
  cancel) driven with a FAKE Globus Compute executor and FAKE transfer helpers —
  no network, no globus package required;
- make_run_service transport dispatch (direct vs flow);
- the new globus_transfer.submit_transfer construction (mocked SDK/client) and
  globus_compute.cancel_pbs / probe.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from XRD.hpc.run_service import RunSpec, RunState, make_run_service


class _FakeFuture:
    def __init__(self, value):
        self._value = value

    def result(self, timeout=None):
        return self._value


class _FakeExecutor:
    """Stand-in for ``globus_compute_sdk.Executor`` (context manager).

    ``submit(fn, *a, **k)`` dispatches on the real function identity and returns a
    scripted result. ``check`` is a list consumed across successive calls.
    """

    def __init__(self, submit_result, check_results):
        self._submit_result = submit_result
        self._check_results = list(check_results)
        self._ci = 0
        self.cancelled = False
        self.calls: list[str] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, *args, **kwargs):
        from XRD.hpc import globus_compute

        self.calls.append(getattr(fn, "__name__", str(fn)))
        if fn is globus_compute.submit_pbs:
            return _FakeFuture(self._submit_result)
        if fn is globus_compute.check_pbs:
            val = self._check_results[min(self._ci, len(self._check_results) - 1)]
            self._ci += 1
            return _FakeFuture(val)
        if fn is globus_compute.cancel_pbs:
            self.cancelled = True
            return _FakeFuture({"returncode": 0})
        return _FakeFuture({"user": "x", "uid": 0, "hostname": "h", "cwd": "/", "has_qsub": True})


class _FakeConfig:
    def __init__(self, settings):
        self._settings = settings

    def get_remote_settings(self):
        return self._settings


def _write_recipe(tmp_path: Path) -> str:
    recipe = {"images_path": "/eagle/proj/imgs", "home_dir": "/eagle/proj/prisma"}
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(recipe), encoding="utf-8")
    return str(path)


def _wait_terminal(svc, handle, timeout: float = 10.0):
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        status = svc.poll(handle)
        if status.is_terminal:
            return status
        time.sleep(0.02)
    return svc.poll(handle)


def _install_fast_poll(monkeypatch):
    monkeypatch.setattr("XRD.hpc.direct_run_service._PBS_POLL_SECONDS", 0)


# --------------------------------------------------------------------------- #
# DirectComputeRunService — compute-only (no transfer)
# --------------------------------------------------------------------------- #


def test_direct_compute_only_success(monkeypatch, tmp_path):
    from XRD.hpc.direct_run_service import DirectComputeRunService

    _install_fast_poll(monkeypatch)
    fake = _FakeExecutor(
        submit_result={"job_id": "123.crux", "returncode": 0, "stdout": "123.crux", "stderr": ""},
        check_results=[{"status": "running"}, {"status": "complete", "exit_status": 0}],
    )
    monkeypatch.setattr("XRD.hpc.globus_auth.get_compute_executor", lambda endpoint_id: fake)

    # No collections -> compute-only (recipe assumed already on Crux).
    cfg = _FakeConfig(
        {"endpoint_id": "EP", "num_nodes": 1, "workers_per_node": 1, "walltime_hours": 1}
    )
    svc = DirectComputeRunService(cfg)
    spec = RunSpec(recipes=[_write_recipe(tmp_path)], home=str(tmp_path), workers=1)

    handle = svc.start(spec)
    status = _wait_terminal(svc, handle)
    assert status.state == RunState.SUCCEEDED, status.message
    assert "submit_pbs" in fake.calls and "check_pbs" in fake.calls


def test_direct_submit_failure_is_failed(monkeypatch, tmp_path):
    from XRD.hpc.direct_run_service import DirectComputeRunService

    _install_fast_poll(monkeypatch)
    fake = _FakeExecutor(
        submit_result={"job_id": "", "returncode": 1, "stdout": "", "stderr": "qsub: bad"},
        check_results=[{"status": "queued"}],
    )
    monkeypatch.setattr("XRD.hpc.globus_auth.get_compute_executor", lambda endpoint_id: fake)

    cfg = _FakeConfig(
        {"endpoint_id": "EP", "num_nodes": 1, "workers_per_node": 1, "walltime_hours": 1}
    )
    svc = DirectComputeRunService(cfg)
    spec = RunSpec(recipes=[_write_recipe(tmp_path)], home=str(tmp_path), workers=1)

    status = _wait_terminal(svc, svc.start(spec))
    assert status.state == RunState.FAILED
    assert "qsub" in status.message


def test_direct_pbs_failure_is_failed(monkeypatch, tmp_path):
    from XRD.hpc.direct_run_service import DirectComputeRunService

    _install_fast_poll(monkeypatch)
    fake = _FakeExecutor(
        submit_result={"job_id": "9.crux", "returncode": 0},
        check_results=[{"status": "running"}, {"status": "failed", "exit_status": 1}],
    )
    monkeypatch.setattr("XRD.hpc.globus_auth.get_compute_executor", lambda endpoint_id: fake)

    cfg = _FakeConfig(
        {"endpoint_id": "EP", "num_nodes": 1, "workers_per_node": 1, "walltime_hours": 1}
    )
    svc = DirectComputeRunService(cfg)
    status = _wait_terminal(
        svc, svc.start(RunSpec(recipes=[_write_recipe(tmp_path)], home=str(tmp_path)))
    )
    assert status.state == RunState.FAILED


def test_direct_missing_endpoint_raises(tmp_path):
    from XRD.hpc.direct_run_service import DirectComputeRunService

    svc = DirectComputeRunService(
        _FakeConfig({"num_nodes": 1, "workers_per_node": 1, "walltime_hours": 1})
    )
    raised = False
    try:
        svc.start(RunSpec(recipes=[_write_recipe(tmp_path)], home=str(tmp_path)))
    except RuntimeError:
        raised = True
    assert raised


# --------------------------------------------------------------------------- #
# DirectComputeRunService — with Globus Transfer staging
# --------------------------------------------------------------------------- #


def test_direct_with_transfer_success(monkeypatch, tmp_path):
    from XRD.hpc.direct_run_service import DirectComputeRunService

    _install_fast_poll(monkeypatch)
    fake = _FakeExecutor(
        submit_result={"job_id": "42.crux", "returncode": 0},
        check_results=[{"status": "complete", "exit_status": 0}],
    )
    monkeypatch.setattr("XRD.hpc.globus_auth.get_compute_executor", lambda endpoint_id: fake)

    transfers: list = []
    monkeypatch.setattr(
        "XRD.hpc.globus_transfer.submit_transfer",
        lambda src, dst, items, **k: transfers.append((src, dst, items)) or "TASK",
    )
    monkeypatch.setattr(
        "XRD.hpc.globus_transfer.wait_transfer",
        lambda task_id, **k: {"status": "SUCCEEDED", "nice_status": "OK"},
    )

    cfg = _FakeConfig(
        {
            "endpoint_id": "EP",
            "local_collection": "LOCAL",
            "dest_collection": "DEST",
            "remote_home_dir": "/eagle/proj/prisma",
            "num_nodes": 1,
            "workers_per_node": 1,
            "walltime_hours": 1,
        }
    )
    svc = DirectComputeRunService(cfg)
    status = _wait_terminal(
        svc, svc.start(RunSpec(recipes=[_write_recipe(tmp_path)], home=str(tmp_path)))
    )
    assert status.state == RunState.SUCCEEDED, status.message
    # Two transfers: stage-in (LOCAL->DEST) then results-out (DEST->LOCAL).
    assert len(transfers) == 2
    assert transfers[0][0] == "LOCAL" and transfers[0][1] == "DEST"
    assert transfers[1][0] == "DEST" and transfers[1][1] == "LOCAL"


def test_direct_transfer_in_failure_is_failed(monkeypatch, tmp_path):
    from XRD.hpc.direct_run_service import DirectComputeRunService

    _install_fast_poll(monkeypatch)
    monkeypatch.setattr("XRD.hpc.globus_transfer.submit_transfer", lambda *a, **k: "TASK")
    monkeypatch.setattr(
        "XRD.hpc.globus_transfer.wait_transfer",
        lambda task_id, **k: {"status": "FAILED", "nice_status": "PERMISSION_DENIED"},
    )
    # get_compute_executor should never be reached; make it explode if it is.
    monkeypatch.setattr(
        "XRD.hpc.globus_auth.get_compute_executor",
        lambda endpoint_id: (_ for _ in ()).throw(
            AssertionError("should not submit after transfer fail")
        ),
    )

    cfg = _FakeConfig(
        {
            "endpoint_id": "EP",
            "local_collection": "LOCAL",
            "dest_collection": "DEST",
            "remote_home_dir": "/eagle/proj/prisma",
            "num_nodes": 1,
            "workers_per_node": 1,
            "walltime_hours": 1,
        }
    )
    svc = DirectComputeRunService(cfg)
    status = _wait_terminal(
        svc, svc.start(RunSpec(recipes=[_write_recipe(tmp_path)], home=str(tmp_path)))
    )
    assert status.state == RunState.FAILED
    assert "transfer" in status.message.lower()


# --------------------------------------------------------------------------- #
# Factory dispatch
# --------------------------------------------------------------------------- #


def test_make_run_service_dispatches_direct():
    from XRD.hpc.direct_run_service import DirectComputeRunService

    svc = make_run_service("remote", _FakeConfig({"transport": "direct"}))
    assert isinstance(svc, DirectComputeRunService)


def test_make_run_service_dispatches_flow():
    from XRD.hpc.remote_run_service import RemoteRunService

    svc = make_run_service("remote", _FakeConfig({"transport": "flow"}))
    assert isinstance(svc, RemoteRunService)


def test_make_run_service_remote_defaults_direct_without_config():
    from XRD.hpc.direct_run_service import DirectComputeRunService

    assert isinstance(make_run_service("remote", None), DirectComputeRunService)


# --------------------------------------------------------------------------- #
# globus_compute helpers + globus_transfer construction
# --------------------------------------------------------------------------- #


def test_cancel_pbs_rejects_bad_job_id():
    from XRD.hpc.globus_compute import cancel_pbs

    for bad in ("", "a; rm -rf /", "job id"):
        raised = False
        try:
            cancel_pbs(bad)
        except ValueError:
            raised = True
        assert raised, bad


def test_probe_returns_expected_keys():
    from XRD.hpc.globus_compute import probe

    info = probe()
    assert set(info) == {"user", "uid", "hostname", "cwd", "has_qsub"}


def test_submit_transfer_requires_items():
    from XRD.hpc.globus_transfer import submit_transfer

    raised = False
    try:
        submit_transfer("SRC", "DST", [])
    except ValueError:
        raised = True
    assert raised


def test_submit_transfer_builds_and_submits(monkeypatch):
    from XRD.hpc import globus_transfer

    captured: dict = {}

    class _FakeTransferData:
        def __init__(self, client, src, dst, label=None, sync_level=None, verify_checksum=None):
            captured.update(
                src=src, dst=dst, sync_level=sync_level, verify_checksum=verify_checksum
            )
            self.items: list = []

        def add_item(self, source, destination, recursive=False):
            self.items.append((source, destination, recursive))

    class _FakeSDK:
        TransferData = _FakeTransferData

    class _FakeClient:
        def submit_transfer(self, transfer_data):
            captured["items"] = transfer_data.items
            return {"task_id": "T-1"}

    monkeypatch.setattr("XRD.hpc.globus_auth.require_globus_sdk", lambda: _FakeSDK)
    monkeypatch.setattr(
        "XRD.hpc.globus_auth.get_transfer_client", lambda client_id=None: _FakeClient()
    )

    task = globus_transfer.submit_transfer(
        "SRC",
        "DST",
        [{"source_path": "/a", "destination_path": "/b", "recursive": True}],
        sync_level=3,
        label="L",
    )
    assert task == "T-1"
    assert captured["src"] == "SRC" and captured["dst"] == "DST" and captured["sync_level"] == 3
    assert captured["items"] == [("/a", "/b", True)]
