# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Robustness tests: a missing/failed GSAS-II must surface as a LOUD, correctly
classified FAILURE — never a silent no-op reported as success.

These regression-guard the frozen-exe bug where every ProcessPool worker hit
``_check_gsas_available() -> sys.exit(1)`` (a ``SystemExit``/``BaseException``)
that escaped every ``except Exception`` guard and unwound the run to ``main()``'s
``finally``, leaving no error and a run mislabeled SUCCESSFUL.
"""

import concurrent.futures
import subprocess
import sys
import time

import pytest

from XRD.core import gsas
from XRD.core.exceptions import GSASProcessingError
from XRD.hpc.cluster import LocalExecutor
from XRD.hpc.local_run_service import LocalRunService
from XRD.hpc.run_service import RunSpec, RunState
from XRD.processing import batch_processor_subprocess as bps

project = gsas.project


# --------------------------------------------------------------------------- #
# C1: _check_gsas_available raises (does not sys.exit)
# --------------------------------------------------------------------------- #


def test_check_gsas_available_raises_when_missing(monkeypatch):
    """When G2script is None, raise GSASProcessingError — NOT sys.exit(1)."""
    monkeypatch.setattr(project, "G2script", None)
    assert project.is_gsas_available() is False
    with pytest.raises(GSASProcessingError):
        project._check_gsas_available()


def test_check_gsas_available_passes_when_present(monkeypatch):
    monkeypatch.setattr(project, "G2script", object())  # any non-None sentinel
    assert project.is_gsas_available() is True
    project._check_gsas_available()  # must not raise


def test_setup_worker_environment_propagates_missing_gsas(monkeypatch):
    """A worker's setup must raise (catchable) when GSAS is missing, not exit."""
    monkeypatch.setattr(project, "G2script", None)
    with pytest.raises(GSASProcessingError):
        project._setup_worker_environment(None)


# --------------------------------------------------------------------------- #
# C4: LocalExecutor.map turns a worker SystemExit into a logged None
# --------------------------------------------------------------------------- #


class _FakeFuture:
    """A minimal completed future exposing result() like concurrent.futures."""

    def __init__(self, exc=None, value=None):
        self._exc = exc
        self._value = value

    def result(self):
        if self._exc is not None:
            raise self._exc
        return self._value


class _FakeExecutor:
    """Stand-in for the ProcessPoolExecutor: submit returns preset futures."""

    def __init__(self, outcomes):
        self._outcomes = list(outcomes)

    def submit(self, func, item):
        return self._outcomes.pop(0)


def _local_executor_with(outcomes, monkeypatch):
    """Build a LocalExecutor without spawning a real pool, wired to fake futures."""
    le = LocalExecutor.__new__(LocalExecutor)  # bypass __init__ (no real pool)
    le._n_workers = len(outcomes)
    le._executor = _FakeExecutor(outcomes)
    # map() does `from concurrent.futures import FIRST_COMPLETED, wait` at call time
    # (sliding-window submission), so patch the real module. The fake futures are
    # already resolved, so report them all done in one wait() call.
    monkeypatch.setattr(concurrent.futures, "wait", lambda fs, return_when=None: (list(fs), []))
    return le


def test_localexecutor_map_survives_worker_systemexit(monkeypatch):
    """A worker SystemExit becomes a None result, not a whole-run unwind."""
    outcomes = [
        _FakeFuture(value={"ok": 1}),
        _FakeFuture(exc=SystemExit(1)),  # simulates _check_gsas_available sys.exit
        _FakeFuture(exc=RuntimeError("boom")),
    ]
    le = _local_executor_with(outcomes, monkeypatch)
    results = le.map(lambda x: x, [0, 1, 2])
    assert results[0] == {"ok": 1}
    assert results[1] is None  # SystemExit swallowed -> None, not raised
    assert results[2] is None  # ordinary Exception also -> None


def test_localexecutor_map_reraises_keyboardinterrupt(monkeypatch):
    """A genuine KeyboardInterrupt must still abort (not be swallowed)."""
    outcomes = [_FakeFuture(exc=KeyboardInterrupt())]
    le = _local_executor_with(outcomes, monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        le.map(lambda x: x, [0])


# --------------------------------------------------------------------------- #
# C3/C5: a run that reports failure (even with exit 0) is classified FAILED
# --------------------------------------------------------------------------- #


def _fake_launcher(script: str):
    def _launch(argv, show_terminal=False):
        return subprocess.Popen(
            [sys.executable, "-u", "-c", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

    return _launch


def _poll_until_terminal(svc, handle, timeout=30.0):
    deadline = time.time() + timeout
    status = svc.poll(handle)
    while not status.is_terminal and time.time() < deadline:
        time.sleep(0.02)
        status = svc.poll(handle)
    return status


def test_failed_progress_with_exit0_is_reported_failed(monkeypatch, tmp_path):
    """Exit 0 but a 'Failed' progress line must still classify the run FAILED."""
    import os

    script = (
        "import sys\n"
        'print("PRISMA_PROGRESS:r1.json:Running:1:1")\n'
        'print("PRISMA_PROGRESS:r1.json:Failed:1:1")\n'
        "sys.exit(0)\n"  # child exits 0 despite the recipe failing
    )
    monkeypatch.setattr(bps, "launch_batch_subprocess", _fake_launcher(script))

    svc = LocalRunService()
    try:
        handle = svc.start(RunSpec(recipes=["r1.json"], home=str(tmp_path)))
        status = _poll_until_terminal(svc, handle)
        assert status.state == RunState.FAILED
        # A crash log is written to logs/failed/ even though exit code was 0.
        failed_dir = os.path.join(str(tmp_path), "Params", "logs", "failed")
        assert status.detail.get("log_path")
        assert os.path.dirname(status.detail["log_path"]) == failed_dir
    finally:
        svc.close()


def test_gsas_error_with_exit0_is_reported_failed(monkeypatch, tmp_path):
    """Exit 0 but a PRISMA_ERROR line must classify the run FAILED."""
    script = (
        "import sys\n"
        'print("PRISMA_ERROR:BatchProcessor:GSASUnavailable:GSAS-II is not available")\n'
        "sys.exit(0)\n"
    )
    monkeypatch.setattr(bps, "launch_batch_subprocess", _fake_launcher(script))

    svc = LocalRunService()
    try:
        handle = svc.start(RunSpec(recipes=["r1.json"], home=str(tmp_path)))
        status = _poll_until_terminal(svc, handle)
        assert status.state == RunState.FAILED
        assert "GSAS-II is not available" in status.message
    finally:
        svc.close()
