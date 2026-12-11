# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for the run-service facade (XRD/hpc/run_service.py).

Validates the backend-agnostic contract that the Process tab and both the local
and remote backends build against: RunSpec validation, the RunStatus/RunState
vocabulary, the scripted StubRunService, and the make_run_service factory.

Runnable two ways:
    pytest tests/test_run_service.py
    python tests/test_run_service.py      # no pytest required (asserts + summary)
"""

from XRD.hpc.run_service import (
    TERMINAL_STATES,
    RunHandle,
    RunPhase,
    RunService,
    RunSpec,
    RunState,
    RunStatus,
    StubRunService,
    is_terminal,
    make_run_service,
)


class _Clock:
    """Deterministic, injectable time source for the stub backend."""

    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


# --------------------------------------------------------------------------- #
# RunSpec
# --------------------------------------------------------------------------- #


def test_runspec_valid_has_no_errors():
    spec = RunSpec(recipes=["a.json"], home="/work", workers=4)
    assert spec.validate() == []


def test_runspec_flags_each_problem():
    errors = RunSpec(
        recipes=[],
        home="",
        workers=0,
        dispatch="bogus",
        output="nope",
        num_nodes=0,
    ).validate()
    # one per: recipes, home, dispatch, output, workers, num_nodes
    assert len(errors) == 6, errors


def test_runspec_remote_allocation_flag():
    assert not RunSpec(recipes=["a"], home="h").is_remote_allocation_set
    full = RunSpec(recipes=["a"], home="h", num_nodes=4, workers_per_node=64, walltime_hours=2)
    assert full.is_remote_allocation_set


# --------------------------------------------------------------------------- #
# RunState / RunStatus vocabulary
# --------------------------------------------------------------------------- #


def test_terminal_states():
    assert is_terminal(RunState.SUCCEEDED)
    assert is_terminal(RunState.FAILED)
    assert is_terminal(RunState.CANCELLED)
    assert not is_terminal(RunState.RUNNING)
    assert not is_terminal(RunState.QUEUED)
    assert {RunState.SUCCEEDED, RunState.FAILED, RunState.CANCELLED} == TERMINAL_STATES


def test_runstatus_is_terminal_property():
    assert RunStatus(RunState.SUCCEEDED).is_terminal
    assert not RunStatus(RunState.RUNNING).is_terminal


# --------------------------------------------------------------------------- #
# StubRunService
# --------------------------------------------------------------------------- #


def test_stub_walks_timeline_to_success():
    clock = _Clock(0.0)
    svc = StubRunService(duration=10.0, time_source=clock)
    handle = svc.start(RunSpec(recipes=["a.json"], home="/work"))
    assert isinstance(handle, RunHandle)
    assert handle.backend == "stub"

    # t=0 -> first phase (transfer in), running
    s0 = svc.poll(handle)
    assert s0.state == RunState.RUNNING
    assert s0.phase == RunPhase.TRANSFER_IN

    # mid-run -> a running phase with a fractional progress
    clock.t = 6.0
    s_mid = svc.poll(handle)
    assert s_mid.state == RunState.RUNNING
    assert 0.0 < s_mid.progress < 1.0
    assert not s_mid.is_terminal

    # past duration -> succeeded, progress clamped to 1.0
    clock.t = 20.0
    s_end = svc.poll(handle)
    assert s_end.state == RunState.SUCCEEDED
    assert s_end.phase == RunPhase.DONE
    assert s_end.progress == 1.0
    assert s_end.is_terminal


def test_stub_zero_duration_completes_immediately():
    svc = StubRunService(duration=0.0)
    handle = svc.start(RunSpec(recipes=["a.json"], home="/work"))
    assert svc.poll(handle).state == RunState.SUCCEEDED


def test_stub_cancel_is_terminal():
    clock = _Clock(0.0)
    svc = StubRunService(duration=100.0, time_source=clock)
    handle = svc.start(RunSpec(recipes=["a.json"], home="/work"))
    svc.cancel(handle)
    status = svc.poll(handle)
    assert status.state == RunState.CANCELLED
    assert status.is_terminal


def test_stub_unknown_handle_fails_gracefully():
    svc = StubRunService()
    bogus = RunHandle(backend="stub", run_id="does-not-exist", started_at=0.0)
    assert svc.poll(bogus).state == RunState.FAILED


def test_stub_satisfies_runservice_protocol():
    # RunService is @runtime_checkable
    assert isinstance(StubRunService(), RunService)


# --------------------------------------------------------------------------- #
# make_run_service factory
# --------------------------------------------------------------------------- #


def test_factory_stub():
    assert isinstance(make_run_service("stub"), StubRunService)


def test_factory_case_insensitive_and_default():
    assert isinstance(make_run_service("STUB"), StubRunService)


def test_factory_unknown_mode_raises_valueerror():
    raised = False
    try:
        make_run_service("bogus")
    except ValueError:
        raised = True
    assert raised


def test_factory_builds_real_backends():
    # The local (M1) and remote (M3/M4) backends now exist and must construct
    # cleanly against the facade. make_run_service returns a RunService-shaped
    # object for each (RunService is @runtime_checkable, so this checks the
    # required methods are present).
    for mode in ("local", "remote"):
        svc = make_run_service(mode)
        assert isinstance(svc, RunService), f"{mode} backend must satisfy RunService"


if __name__ == "__main__":
    # Plain-script mode: run every test_* function, report a summary.
    import traceback

    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    failed = 0
    for fn in tests:
        try:
            fn()
        except Exception:  # - smoke runner surfaces all failures
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
        else:
            passed += 1
            print(f"ok   {fn.__name__}")
    print(f"\n{passed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)
