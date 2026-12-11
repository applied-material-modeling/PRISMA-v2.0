# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Run Service Facade
==================
A single, backend-agnostic contract for launching and monitoring a PRISMA batch
run — whether it executes locally (multi-core workstation) or remotely on the
Crux supercomputer (via Globus). The GUI Process tab and any CLI front-end talk
ONLY to this facade; they never import subprocess, MPI, or Globus directly.

The facade is deliberately small and free of heavy dependencies so it can be
frozen first and built against in parallel:

    spec   = RunSpec(recipes=[...], home=..., workers=8)          # what to run
    svc    = make_run_service("local", config)                    # pick a backend
    handle = svc.start(spec)                                       # fire-and-return
    while not (status := svc.poll(handle)).is_terminal:           # non-blocking poll
        show(status)
    results_dir = svc.fetch_results(handle)                       # local dir (or None)
    svc.close()

Backends (implemented in later milestones) satisfy the ``RunService`` Protocol:
- ``LocalRunService``  (M1) — XRD.hpc.local_run_service
- ``RemoteRunService`` (M4) — XRD.hpc.remote_run_service

``StubRunService`` is provided here so the GUI and tests can run a realistic,
scripted run before any real backend exists.

Author(s): William Gonzalez
Version: 1.2.0
"""

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

# --------------------------------------------------------------------------- #
# Vocabulary: run states and phases (shared by every backend and the GUI)
# --------------------------------------------------------------------------- #


class RunState:
    """Coarse lifecycle state of a run. ``state`` on :class:`RunStatus`."""

    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


#: States after which no further work happens (poll may stop).
TERMINAL_STATES = frozenset({RunState.SUCCEEDED, RunState.FAILED, RunState.CANCELLED})


def is_terminal(state: str) -> bool:
    """True if ``state`` is a terminal run state."""
    return state in TERMINAL_STATES


class RunPhase:
    """Fine-grained step within a run — informational, for progress display.

    Local runs mostly move through ``PROCESSING``; remote runs walk the full
    Transfer → submit → PBS → Transfer sequence. Backends may emit any string;
    these constants keep the common ones consistent across the codebase.
    """

    STARTING = "starting"
    # local
    PROCESSING = "processing"
    # remote (Globus Flow)
    TRANSFER_IN = "transfer_in"
    SUBMIT = "submit"
    PBS_QUEUED = "pbs_queued"
    PBS_RUNNING = "pbs_running"
    TRANSFER_OUT = "transfer_out"
    DONE = "done"


# --------------------------------------------------------------------------- #
# Data carried across the facade boundary
# --------------------------------------------------------------------------- #


@dataclass
class RunSpec:
    """Everything needed to launch a run, independent of backend.

    Mirrors the ``batch_processor`` CLI surface. ``recipes`` are local recipe
    JSON paths already on disk; the remote backend rewrites their internal paths
    and transfers data before launching.

    The ``num_nodes`` / ``workers_per_node`` / ``walltime_hours`` fields are the
    remote allocation (from the Process-tab sliders) and are ``None`` for local
    runs. ``workers`` is the local ProcessPool size and is ignored remotely.
    """

    recipes: list[str]
    home: str
    workers: int = 1
    dispatch: str = "auto"  # auto | frame | azimuthal
    sequence: bool = False
    output: str = "zarr"  # zarr | intensity | full
    move_recipes: bool = True
    # remote-only allocation (None on local runs)
    num_nodes: int | None = None
    workers_per_node: int | None = None
    walltime_hours: int | None = None

    #: Allowed values, matching batch_processor's argparse choices.
    _DISPATCH_CHOICES = ("auto", "frame", "azimuthal")
    _OUTPUT_CHOICES = ("zarr", "intensity", "full")

    def validate(self) -> list[str]:
        """Return a list of human-readable problems (empty == valid).

        Non-raising so a GUI can surface issues inline before a run starts.
        """
        errors: list[str] = []
        if not self.recipes:
            errors.append("No recipes selected.")
        if not self.home:
            errors.append("No workspace/home directory set.")
        if self.dispatch not in self._DISPATCH_CHOICES:
            errors.append(
                f"dispatch must be one of {self._DISPATCH_CHOICES}, got {self.dispatch!r}."
            )
        if self.output not in self._OUTPUT_CHOICES:
            errors.append(f"output must be one of {self._OUTPUT_CHOICES}, got {self.output!r}.")
        if self.workers < 1:
            errors.append(f"workers must be >= 1, got {self.workers}.")
        # Remote allocation, when present, must be positive.
        for name in ("num_nodes", "workers_per_node", "walltime_hours"):
            val = getattr(self, name)
            if val is not None and val < 1:
                errors.append(f"{name} must be >= 1, got {val}.")
        return errors

    @property
    def is_remote_allocation_set(self) -> bool:
        """True if all three remote allocation knobs are provided."""
        return None not in (self.num_nodes, self.workers_per_node, self.walltime_hours)


@dataclass
class RunHandle:
    """Opaque reference to a started run, returned by ``start`` and passed back
    to ``poll`` / ``cancel`` / ``fetch_results``.

    ``run_id`` is a subprocess token (local) or a Globus Flow run id (remote).
    ``detail`` carries backend-private bookkeeping (e.g. pid, output dir).
    """

    backend: str  # "local" | "remote" | "stub"
    run_id: str
    started_at: float
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunStatus:
    """A non-blocking snapshot of a run's progress.

    ``progress`` is a fraction in ``[0.0, 1.0]``, or ``-1.0`` when unknown.
    ``detail`` carries raw backend payload (job id, per-recipe status, error).
    """

    state: str
    phase: str = RunPhase.STARTING
    progress: float = -1.0
    message: str = ""
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def is_terminal(self) -> bool:
        return is_terminal(self.state)


# --------------------------------------------------------------------------- #
# The contract
# --------------------------------------------------------------------------- #


@runtime_checkable
class RunService(Protocol):
    """Backend contract for launching + monitoring a run.

    Implementations MUST be non-blocking in ``poll`` (return a snapshot, never
    wait) so a GUI thread stays responsive.
    """

    def start(self, spec: RunSpec) -> RunHandle:
        """Launch the run described by ``spec`` and return immediately."""
        ...

    def poll(self, handle: RunHandle) -> RunStatus:
        """Return the current status snapshot without blocking."""
        ...

    def cancel(self, handle: RunHandle) -> None:
        """Request cancellation of a running job (best-effort, idempotent)."""
        ...

    def fetch_results(self, handle: RunHandle) -> str | None:
        """Return the local directory holding results, or ``None`` if results
        already live in place (local runs) or are not yet available."""
        ...

    def close(self) -> None:
        """Release any resources held by the service (idempotent)."""
        ...


# --------------------------------------------------------------------------- #
# Stub backend — scripted, dependency-free; unblocks GUI + tests on day 1
# --------------------------------------------------------------------------- #

#: (start_fraction, state, phase, message). ``poll`` selects the last entry whose
#: start_fraction <= elapsed/duration. Ends on SUCCEEDED at fraction 1.0.
DEFAULT_STUB_TIMELINE: tuple[tuple[float, str, str, str], ...] = (
    (0.00, RunState.RUNNING, RunPhase.TRANSFER_IN, "Staging data…"),
    (0.20, RunState.RUNNING, RunPhase.SUBMIT, "Submitting job…"),
    (0.35, RunState.RUNNING, RunPhase.PBS_QUEUED, "Queued on Crux…"),
    (0.55, RunState.RUNNING, RunPhase.PBS_RUNNING, "Refining…"),
    (0.85, RunState.RUNNING, RunPhase.TRANSFER_OUT, "Retrieving results…"),
    (1.00, RunState.SUCCEEDED, RunPhase.DONE, "Complete."),
)


class StubRunService:
    """A fake backend that walks a scripted timeline over ``duration`` seconds.

    Useful for building/testing the GUI and the facade before real backends
    exist. Time is injectable for deterministic unit tests.
    """

    def __init__(
        self,
        timeline: tuple[tuple[float, str, str, str], ...] | None = None,
        duration: float = 6.0,
        time_source: Any = time.time,
    ) -> None:
        self._timeline = timeline or DEFAULT_STUB_TIMELINE
        self._duration = float(duration)
        self._now = time_source
        self._runs: dict[str, dict[str, Any]] = {}

    def start(self, spec: RunSpec) -> RunHandle:
        run_id = uuid.uuid4().hex
        started = self._now()
        self._runs[run_id] = {"started_at": started, "cancelled": False, "spec": spec}
        return RunHandle(backend="stub", run_id=run_id, started_at=started)

    def poll(self, handle: RunHandle) -> RunStatus:
        st = self._runs.get(handle.run_id)
        if st is None:
            return RunStatus(RunState.FAILED, RunPhase.DONE, -1.0, "Unknown run id.")
        if st["cancelled"]:
            return RunStatus(RunState.CANCELLED, RunPhase.DONE, -1.0, "Cancelled.")

        frac = (
            1.0
            if self._duration <= 0
            else min(1.0, (self._now() - st["started_at"]) / self._duration)
        )
        entry = self._timeline[0]
        for candidate in self._timeline:
            if frac >= candidate[0]:
                entry = candidate
            else:
                break
        _, state, phase, message = entry
        return RunStatus(state=state, phase=phase, progress=frac, message=message)

    def cancel(self, handle: RunHandle) -> None:
        st = self._runs.get(handle.run_id)
        if st is not None:
            st["cancelled"] = True

    def fetch_results(self, handle: RunHandle) -> str | None:
        return None

    def close(self) -> None:
        self._runs.clear()


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #


def make_run_service(mode: str, config: Any = None) -> RunService:
    """Return a :class:`RunService` for ``mode``.

    Args:
        mode: ``"local"``, ``"remote"``, or ``"stub"``. ``"remote"`` further
            dispatches on ``config.get_remote_settings()["transport"]``:
            ``"direct"`` (maintainer single-user endpoint, default) →
            ``DirectComputeRunService``; ``"flow"`` → ``RemoteRunService``.
        config: A ``ConfigManager`` (or None); passed to the real backends.

    Backends are imported lazily so this module carries no heavy dependencies
    and stays importable even before the local/remote backends are built.
    """
    normalized = (mode or "local").lower()

    if normalized == "stub":
        return StubRunService()

    if normalized == "local":
        try:
            from XRD.hpc.local_run_service import LocalRunService
        except ImportError as exc:  # backend not built yet (pre-M1)
            raise NotImplementedError(
                "Local run backend (XRD.hpc.local_run_service) is not available yet."
            ) from exc
        return LocalRunService(config)

    if normalized == "remote":
        # Dispatch on transport: "direct" (maintainer single-user endpoint, the
        # default) vs "flow" (shared, non-account beta path via the deployed Globus
        # Flow + multi-user endpoint).
        transport = "direct"
        if config is not None:
            try:
                transport = (config.get_remote_settings() or {}).get("transport", "direct")
            except Exception:
                transport = "direct"
        if transport == "flow":
            from XRD.hpc.remote_run_service import RemoteRunService

            return RemoteRunService(config)
        from XRD.hpc.direct_run_service import DirectComputeRunService

        return DirectComputeRunService(config)

    raise ValueError(f"Unknown run mode {mode!r} (expected 'local', 'remote', or 'stub').")


__all__ = [
    "RunState",
    "RunPhase",
    "TERMINAL_STATES",
    "is_terminal",
    "RunSpec",
    "RunHandle",
    "RunStatus",
    "RunService",
    "StubRunService",
    "make_run_service",
]
