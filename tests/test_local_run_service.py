# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for the local run backend (XRD.hpc.local_run_service) and its Qt-free
subprocess helpers (XRD.processing.batch_processor_subprocess).

These tests never touch GSAS-II and never launch the real batch processor:
``launch_batch_subprocess`` is monkeypatched to spawn a tiny ``python -c`` that
emits a few PRISMA_PROGRESS/PRISMA_ERROR lines and exits with a chosen code, so
the service's start/poll/cancel lifecycle is exercised end-to-end without any
scientific dependencies.
"""

import subprocess
import sys
import time

import pytest

from XRD.hpc.local_run_service import LocalRunService, _compute_progress
from XRD.hpc.run_service import RunSpec, RunState, RunStatus, make_run_service
from XRD.processing import batch_processor_subprocess as bps
from XRD.processing.batch_processor_subprocess import build_batch_argv, parse_ipc_line

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _fake_process(script: str) -> subprocess.Popen:
    """Spawn a real (but trivial) python subprocess running ``script``."""
    return subprocess.Popen(
        [sys.executable, "-u", "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )


def _fake_launcher(script: str):
    """Return a drop-in replacement for launch_batch_subprocess."""

    def _launch(argv, show_terminal=False):  # - signature match
        return _fake_process(script)

    return _launch


def _poll_until_terminal(svc, handle, timeout: float = 30.0) -> RunStatus:
    """Poll (non-blocking) until the status is terminal or the timeout elapses."""
    deadline = time.time() + timeout
    status = svc.poll(handle)
    while not status.is_terminal and time.time() < deadline:
        time.sleep(0.02)
        status = svc.poll(handle)
    return status


# --------------------------------------------------------------------------- #
# parse_ipc_line
# --------------------------------------------------------------------------- #


def test_parse_ipc_line_progress():
    result = parse_ipc_line("PRISMA_PROGRESS:A1.json:Running:2:5")
    assert result == {
        "kind": "progress",
        "recipe": "A1.json",
        "status": "Running",
        "current": 2,
        "total": 5,
    }


def test_parse_ipc_line_progress_tolerates_trailing_newline():
    result = parse_ipc_line("PRISMA_PROGRESS:A1.json:Done:5:5\r\n")
    assert result["kind"] == "progress"
    assert result["current"] == 5
    assert result["total"] == 5


def test_parse_ipc_line_error_with_colons_in_message():
    # The message legitimately contains colons (e.g. a Windows path) and must
    # be preserved verbatim.
    result = parse_ipc_line(
        "PRISMA_ERROR:B2.json:PathValidation:missing image: C:/data/x.tif not found"
    )
    assert result == {
        "kind": "error",
        "recipe": "B2.json",
        "type": "PathValidation",
        "message": "missing image: C:/data/x.tif not found",
    }


def test_parse_ipc_line_output_preserves_windows_path():
    result = parse_ipc_line(r"PRISMA_OUTPUT:A1.json:C:\data\Processed\A1\Intensity\run")
    assert result == {
        "kind": "output",
        "recipe": "A1.json",
        "path": r"C:\data\Processed\A1\Intensity\run",
    }


def test_parse_ipc_line_output_rejects_empty_path():
    assert parse_ipc_line("PRISMA_OUTPUT:A1.json:") is None


def test_parse_ipc_line_rejects_non_protocol_lines():
    assert parse_ipc_line("just a normal log line") is None
    assert parse_ipc_line("") is None
    # 4 fields, not 5 -> not a valid progress line.
    assert parse_ipc_line("PRISMA_PROGRESS:r:Running:3") is None
    # Non-integer current/total.
    assert parse_ipc_line("PRISMA_PROGRESS:r:Running:x:5") is None
    # 3 fields, not 4 -> not a valid error line.
    assert parse_ipc_line("PRISMA_ERROR:r:TypeOnly") is None


# --------------------------------------------------------------------------- #
# build_batch_argv
# --------------------------------------------------------------------------- #


def test_build_batch_argv_minimal_defaults():
    argv = build_batch_argv("recipes.json", "/home/ws")
    assert argv[0] == sys.executable
    assert argv[1] == "-u"
    assert argv[2].endswith("run_batch_processor.py")
    assert argv[argv.index("--recipe-list") + 1] == "recipes.json"
    assert argv[argv.index("--home") + 1] == "/home/ws"
    # No optional flags at defaults.
    for flag in ("--no-move", "--workers", "--sequence", "--output", "--dispatch"):
        assert flag not in argv


def test_build_batch_argv_workers_omitted_for_none_and_one():
    assert "--workers" not in build_batch_argv("r.json", "/h", workers=None)
    assert "--workers" not in build_batch_argv("r.json", "/h", workers=1)


def test_build_batch_argv_workers_present_when_greater_than_one():
    argv = build_batch_argv("r.json", "/h", workers=8)
    assert argv[argv.index("--workers") + 1] == "8"


def test_build_batch_argv_toggles_and_modes():
    argv = build_batch_argv(
        "r.json",
        "/h",
        no_move=True,
        sequence=True,
        output="full",
        dispatch="frame",
    )
    assert "--no-move" in argv
    assert "--sequence" in argv
    assert argv[argv.index("--output") + 1] == "full"
    assert argv[argv.index("--dispatch") + 1] == "frame"


def test_build_batch_argv_default_output_and_dispatch_omitted():
    argv = build_batch_argv("r.json", "/h", output="zarr", dispatch="auto")
    assert "--output" not in argv
    assert "--dispatch" not in argv


def test_build_batch_argv_frozen_uses_run_batch_subcommand(monkeypatch):
    # In the frozen exe, sys.executable is PRISMA.exe (not python) and
    # run_batch_processor.py is not bundled, so we re-exec the exe's hidden
    # --run-batch sub-command instead of launching a script with -u.
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    argv = build_batch_argv("recipes.json", "/home/ws", workers=8, output="intensity")

    assert argv[0] == sys.executable
    assert argv[1] == "--run-batch"
    assert "-u" not in argv
    assert not any(a.endswith("run_batch_processor.py") for a in argv)
    # Common flags still present and correct.
    assert argv[argv.index("--recipe-list") + 1] == "recipes.json"
    assert argv[argv.index("--home") + 1] == "/home/ws"
    assert argv[argv.index("--workers") + 1] == "8"
    assert argv[argv.index("--output") + 1] == "intensity"


def test_launch_batch_subprocess_env_and_cwd(monkeypatch):
    """Child is launched unbuffered; cwd is the repo root only when not frozen."""
    captured: dict = {}

    class _DummyPopen:
        def __init__(self, argv, **kwargs):
            captured["argv"] = argv
            captured["kwargs"] = kwargs
            self.pid = 4321

    monkeypatch.setattr(bps.subprocess, "Popen", _DummyPopen)

    # Source mode: PYTHONUNBUFFERED set, stderr merged, cwd == repo root.
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    bps.launch_batch_subprocess(["ignored"])
    assert captured["kwargs"]["env"]["PYTHONUNBUFFERED"] == "1"
    assert captured["kwargs"]["stderr"] is bps.subprocess.STDOUT
    assert "cwd" in captured["kwargs"]

    # Frozen mode: still unbuffered, but cwd is inherited (not forced into bundle).
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    bps.launch_batch_subprocess(["ignored"])
    assert captured["kwargs"]["env"]["PYTHONUNBUFFERED"] == "1"
    assert "cwd" not in captured["kwargs"]


# --------------------------------------------------------------------------- #
# _compute_progress
# --------------------------------------------------------------------------- #


def test_compute_progress_unknown_when_empty():
    assert _compute_progress({}) == -1.0


def test_compute_progress_sums_current_over_total():
    # (1+2) / (2+2) = 0.75
    assert _compute_progress({"a": (1, 2), "b": (2, 2)}) == pytest.approx(0.75)


# --------------------------------------------------------------------------- #
# LocalRunService lifecycle
# --------------------------------------------------------------------------- #


def test_start_rejects_invalid_spec(tmp_path):
    svc = LocalRunService()
    try:
        with pytest.raises(ValueError):
            svc.start(RunSpec(recipes=[], home=str(tmp_path)))  # no recipes
    finally:
        svc.close()


def test_run_succeeds_and_progress_reaches_one(monkeypatch, tmp_path):
    script = (
        "import sys\n"
        'print("PRISMA_PROGRESS:r1.json:Starting:1:2")\n'
        'print("PRISMA_PROGRESS:r1.json:Done:1:2")\n'
        'print("PRISMA_PROGRESS:r2.json:Done:2:2")\n'
        "sys.exit(0)\n"
    )
    monkeypatch.setattr(bps, "launch_batch_subprocess", _fake_launcher(script))

    svc = LocalRunService()
    try:
        handle = svc.start(RunSpec(recipes=["r1.json", "r2.json"], home=str(tmp_path)))
        assert handle.backend == "local"
        status = _poll_until_terminal(svc, handle)
        assert status.state == RunState.SUCCEEDED
        assert status.progress == 1.0
        assert status.is_terminal
    finally:
        svc.close()


def test_run_nonzero_exit_reports_failed_with_error_message(monkeypatch, tmp_path):
    script = (
        "import sys\n"
        'print("PRISMA_PROGRESS:r1.json:Running:1:1")\n'
        'print("PRISMA_ERROR:r1.json:PathValidation:missing image: C:/x.tif")\n'
        "sys.exit(1)\n"
    )
    monkeypatch.setattr(bps, "launch_batch_subprocess", _fake_launcher(script))

    svc = LocalRunService()
    try:
        handle = svc.start(RunSpec(recipes=["r1.json"], home=str(tmp_path)))
        status = _poll_until_terminal(svc, handle)
        assert status.state == RunState.FAILED
        assert "missing image" in status.message
        assert status.detail.get("error", {}).get("type") == "PathValidation"
    finally:
        svc.close()


def test_success_writes_log_and_surfaces_output_link(monkeypatch, tmp_path):
    """A clean run logs to logs/successful/ and surfaces the results path."""
    import os

    out_dir = str(tmp_path / "Processed" / "A1" / "Intensity" / "run")
    script = (
        "import sys\n"
        'print("PRISMA_PROGRESS:r1.json:Running:1:1")\n'
        f'print(r"PRISMA_OUTPUT:r1.json:{out_dir}")\n'
        'print("PRISMA_PROGRESS:r1.json:Done:1:1")\n'
        "sys.exit(0)\n"
    )
    monkeypatch.setattr(bps, "launch_batch_subprocess", _fake_launcher(script))

    svc = LocalRunService()
    try:
        handle = svc.start(RunSpec(recipes=["r1.json"], home=str(tmp_path)))
        status = _poll_until_terminal(svc, handle)

        assert status.state == RunState.SUCCEEDED
        # Results path surfaced for the GUI "Open results" link.
        assert status.detail.get("output_path") == out_dir
        assert status.detail.get("output_paths") == [out_dir]
        assert out_dir in status.message

        # A success log lands under <home>/Params/logs/successful/.
        succ_dir = os.path.join(str(tmp_path), "Params", "logs", "successful")
        log_path = status.detail.get("log_path")
        assert log_path and os.path.isfile(log_path)
        assert os.path.dirname(log_path) == succ_dir
        # Failed subfolder must not exist for a clean run.
        assert not os.path.isdir(os.path.join(str(tmp_path), "Params", "logs", "failed"))
        with open(log_path, encoding="utf-8") as f:
            body = f.read()
        assert "SUCCESSFUL" in body
        assert out_dir in body  # results path recorded in the header
    finally:
        svc.close()


def test_crash_writes_log_to_failed_subfolder_and_poll_points_to_it(monkeypatch, tmp_path):
    """A non-zero exit (even with no PRISMA_ERROR) saves the full output to a log."""
    import glob
    import os

    script = (
        "import sys\n"
        'print("PRISMA_PROGRESS:r1.json:Running:1:1")\n'
        'print("boom: an uncaught diagnostic line")\n'
        'print("Traceback (most recent call last):")\n'
        "sys.exit(2)\n"
    )
    monkeypatch.setattr(bps, "launch_batch_subprocess", _fake_launcher(script))

    svc = LocalRunService()
    try:
        handle = svc.start(RunSpec(recipes=["r1.json"], home=str(tmp_path)))
        status = _poll_until_terminal(svc, handle)

        assert status.state == RunState.FAILED
        assert "exited with code 2" in status.message
        log_path = status.detail.get("log_path")
        assert log_path and os.path.isfile(log_path)
        assert "Full log:" in status.message

        # Log lands under <home>/Params/logs/failed/ and carries the real output.
        failed_dir = os.path.join(str(tmp_path), "Params", "logs", "failed")
        assert os.path.dirname(log_path) == failed_dir
        assert glob.glob(os.path.join(failed_dir, "batch_run_*.log"))
        with open(log_path, encoding="utf-8") as f:
            body = f.read()
        assert "boom: an uncaught diagnostic line" in body
        assert "Exit code:   2" in body
    finally:
        svc.close()


def test_cancel_marks_run_cancelled(monkeypatch, tmp_path):
    # A long-lived child that produces no output until killed.
    script = "import time\ntime.sleep(60)\n"
    monkeypatch.setattr(bps, "launch_batch_subprocess", _fake_launcher(script))

    svc = LocalRunService()
    try:
        handle = svc.start(RunSpec(recipes=["r1.json"], home=str(tmp_path)))
        assert svc.poll(handle).state == RunState.RUNNING
        svc.cancel(handle)
        status = _poll_until_terminal(svc, handle, timeout=10.0)
        assert status.state == RunState.CANCELLED
    finally:
        svc.close()


def test_fetch_results_is_none(monkeypatch, tmp_path):
    script = "import sys\nsys.exit(0)\n"
    monkeypatch.setattr(bps, "launch_batch_subprocess", _fake_launcher(script))

    svc = LocalRunService()
    try:
        handle = svc.start(RunSpec(recipes=["r1.json"], home=str(tmp_path)))
        _poll_until_terminal(svc, handle)
        assert svc.fetch_results(handle) is None
    finally:
        svc.close()


def test_poll_unknown_handle_returns_failed():
    from XRD.hpc.run_service import RunHandle

    svc = LocalRunService()
    try:
        status = svc.poll(RunHandle(backend="local", run_id="does-not-exist", started_at=0.0))
        assert status.state == RunState.FAILED
    finally:
        svc.close()


# --------------------------------------------------------------------------- #
# Factory wiring
# --------------------------------------------------------------------------- #


def test_make_run_service_returns_local_backend():
    svc = make_run_service("local")
    try:
        assert type(svc).__name__ == "LocalRunService"
    finally:
        svc.close()
