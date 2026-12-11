# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Direct Compute Run Service — maintainer single-user endpoint (no Flow, no MEP)
=============================================================================
The fast, ALCF-independent remote backend. :class:`DirectComputeRunService`
implements the ``RunService`` facade by driving a Globus Compute endpoint the
**maintainer owns** directly with ``globus_compute_sdk.Executor`` — so every call
runs as the maintainer's own identity (which owns the endpoint and the
collections) and the Flow-identity / multi-user-endpoint auth gate never applies.
This is the path to "actually having Crux endpoint usage" today; the shared,
non-account **beta** path uses the Flow-based :class:`RemoteRunService` instead
(selected by the ``remote_transport`` config, see ``make_run_service``).

State machine (runs on a background thread; ``poll`` returns a snapshot):

    transfer_in  → Globus Transfer  local GCP → Crux dest (sync_level=checksum)
    submit       → Executor.submit(submit_pbs, …) → job_id
    poll         → Executor.submit(check_pbs, job_id) every ~30 s
    transfer_out → Globus Transfer  Crux Processed/ → local workspace

Transfer is skipped (compute-only) when the local/dest collections or remote home
are not configured — then the recipe is assumed already valid on Crux. Bulk data
never crosses Globus Compute (10 MB cap); it moves only via Transfer.

Threading mirrors :class:`XRD.hpc.local_run_service.LocalRunService`: a daemon
worker thread updates a lock-guarded :class:`RunStatus`; ``poll`` never blocks;
``cancel`` sets a cooperative flag and the worker cancels the transfer/PBS job on
its own thread. Globus imports are lazy, so this module imports with no Globus
package installed.

Author(s): William Gonzalez
Version: 1.2.0
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
import uuid
from typing import Any, cast

from XRD.hpc.run_service import RunHandle, RunPhase, RunSpec, RunState, RunStatus

#: How often to poll ``check_pbs`` while the PBS job runs (seconds).
_PBS_POLL_SECONDS = 30
#: Bound on how long a single Compute call may take before we give up.
_SUBMIT_TIMEOUT = 600
_CHECK_TIMEOUT = 180


class DirectComputeRunService:
    """Run PRISMA batch jobs on a maintainer-owned single-user Compute endpoint.

    Args:
        config: A ``ConfigManager`` (or any object exposing ``get_remote_settings()``)
            supplying ``endpoint_id`` and, for staging, the collection UUIDs +
            remote home + allocation defaults.
    """

    def __init__(self, config: Any = None) -> None:
        self.config = config
        self._runs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # RunService contract
    # ------------------------------------------------------------------ #

    def start(self, spec: RunSpec) -> RunHandle:
        """Validate, then launch the transfer→submit→poll→transfer state machine.

        Returns immediately with a :class:`RunHandle`; progress is observed via
        :meth:`poll`.

        Raises:
            ValueError: if ``spec`` is invalid / has no recipes.
            RuntimeError: if no Compute endpoint id is configured.
        """
        problems = spec.validate()
        if problems:
            raise ValueError("Invalid run spec: " + "; ".join(problems))
        if not spec.recipes:
            raise ValueError("Remote run requires at least one recipe.")

        settings = self.config.get_remote_settings() if self.config is not None else {}
        endpoint_id = settings.get("endpoint_id")
        if not endpoint_id:
            raise RuntimeError(
                "Remote (direct) run is not configured: missing Globus Compute endpoint ID. "
                "Paste your endpoint UUID into PRISMA Settings (Remote / Globus), then retry."
            )

        run_id = uuid.uuid4().hex
        local_results_dir = os.path.join(spec.home, "Processed") if spec.home else None
        state: dict[str, Any] = {
            "status": RunStatus(RunState.QUEUED, RunPhase.STARTING, -1.0, "Queued."),
            "stop": False,
            "job_id": None,
            "transfer_task": None,
            "local_results_dir": local_results_dir,
        }
        with self._lock:
            self._runs[run_id] = state

        thread = threading.Thread(
            target=self._run,
            args=(run_id, spec, settings, endpoint_id),
            name=f"prisma-direct-{run_id[:8]}",
            daemon=True,
        )
        state["thread"] = thread
        thread.start()

        return RunHandle(
            backend="remote",
            run_id=run_id,
            started_at=time.time(),
            detail={
                "transport": "direct",
                "endpoint_id": endpoint_id,
                "local_results_dir": local_results_dir,
                "num_recipes": len(spec.recipes),
            },
        )

    def poll(self, handle: RunHandle) -> RunStatus:
        """Return the latest status snapshot (non-blocking)."""
        with self._lock:
            st = self._runs.get(handle.run_id)
            if st is None:
                return RunStatus(RunState.FAILED, RunPhase.DONE, -1.0, "Unknown run id.")
            return cast(RunStatus, st["status"])

    def cancel(self, handle: RunHandle) -> None:
        """Request cancellation; the worker cancels the transfer/PBS job itself."""
        with self._lock:
            st = self._runs.get(handle.run_id)
            if st is not None:
                st["stop"] = True

    def fetch_results(self, handle: RunHandle) -> str | None:
        """Return the local directory the result transfer delivered to (or None)."""
        return handle.detail.get("local_results_dir")

    def close(self) -> None:
        """No forced cleanup — worker threads are daemon and self-contained."""
        return None

    # ------------------------------------------------------------------ #
    # Worker-thread helpers
    # ------------------------------------------------------------------ #

    def _set(self, run_id: str, status: RunStatus) -> None:
        with self._lock:
            st = self._runs.get(run_id)
            if st is not None:
                st["status"] = status

    def _stopped(self, run_id: str) -> bool:
        with self._lock:
            st = self._runs.get(run_id)
            return bool(st and st["stop"])

    def _record(self, run_id: str, key: str, value: Any) -> None:
        with self._lock:
            st = self._runs.get(run_id)
            if st is not None:
                st[key] = value

    def _finish_cancelled(self, run_id: str, transfer_task: str | None = None) -> None:
        if transfer_task:
            from XRD.hpc import globus_transfer

            with contextlib.suppress(Exception):
                globus_transfer.cancel_transfer(transfer_task)
        self._set(run_id, RunStatus(RunState.CANCELLED, RunPhase.DONE, -1.0, "Cancelled."))

    def _interruptible_sleep(self, run_id: str, seconds: float) -> None:
        slept = 0.0
        while slept < seconds and not self._stopped(run_id):
            time.sleep(0.5)
            slept += 0.5

    def _run(self, run_id: str, spec: RunSpec, settings: dict, endpoint_id: str) -> None:
        """The transfer→submit→poll→transfer state machine (background thread)."""
        from XRD.hpc import globus_compute, globus_transfer
        from XRD.hpc.globus_auth import get_compute_executor

        try:
            recipe_path = spec.recipes[0]
            with open(recipe_path, encoding="utf-8") as handle:
                recipe = json.load(handle)
            recipe_name = os.path.basename(recipe_path)

            # Transfer runs only when the local/dest collections + remote home are
            # all configured; the truthiness guards below double as type narrowing
            # (str | None -> str) for the Transfer call args.
            local_collection: str | None = settings.get("local_collection")
            dest_collection: str | None = settings.get("dest_collection")
            remote_home: str | None = settings.get("remote_home_dir")

            # (1) Stage inputs in (or run compute-only against data already on Crux).
            if local_collection and dest_collection and remote_home:
                dataset_hash = globus_transfer.compute_dataset_hash(
                    recipe.get("images_path") or recipe.get("image_folder") or ""
                )
                rewritten = globus_transfer.rewrite_recipe_paths(recipe, remote_home, dataset_hash)
                items_in = globus_transfer.build_transfer_items(recipe, dataset_hash, remote_home)
                home = remote_home
                if items_in:
                    if self._stopped(run_id):
                        return self._finish_cancelled(run_id)
                    self._set(
                        run_id,
                        RunStatus(
                            RunState.RUNNING, RunPhase.TRANSFER_IN, 0.05, "Staging data to Crux…"
                        ),
                    )
                    task_id = globus_transfer.submit_transfer(
                        local_collection,
                        dest_collection,
                        items_in,
                        sync_level=globus_transfer.RECOMMENDED_SYNC_LEVEL,
                        label=f"PRISMA in: {recipe_name}",
                    )
                    self._record(run_id, "transfer_task", task_id)
                    res = globus_transfer.wait_transfer(
                        task_id, should_continue=lambda: not self._stopped(run_id)
                    )
                    if self._stopped(run_id):
                        return self._finish_cancelled(run_id, transfer_task=task_id)
                    if res.get("status") != globus_transfer.TRANSFER_SUCCEEDED:
                        return self._set(
                            run_id,
                            RunStatus(
                                RunState.FAILED,
                                RunPhase.TRANSFER_IN,
                                -1.0,
                                f"Input transfer {res.get('status')}: {res.get('nice_status')}",
                                {"transfer": res},
                            ),
                        )
            else:
                rewritten = recipe  # assume already Crux-valid (compute-only)
                home = remote_home or recipe.get("home_dir") or ""

            # (2) Submit the PBS job via the endpoint.
            if self._stopped(run_id):
                return self._finish_cancelled(run_id)
            self._set(
                run_id, RunStatus(RunState.RUNNING, RunPhase.SUBMIT, 0.2, "Submitting PBS job…")
            )
            num_nodes = spec.num_nodes if spec.num_nodes is not None else settings.get("num_nodes")
            workers_per_node = (
                spec.workers_per_node
                if spec.workers_per_node is not None
                else settings.get("workers_per_node")
            )
            walltime_hours = (
                spec.walltime_hours
                if spec.walltime_hours is not None
                else settings.get("walltime_hours")
            )

            with get_compute_executor(endpoint_id) as executor:
                submit_future = executor.submit(
                    globus_compute.submit_pbs,
                    json.dumps(rewritten),
                    home,
                    num_nodes,
                    workers_per_node,
                    walltime_hours,
                    dispatch=spec.dispatch,
                    sequence=spec.sequence,
                    output=spec.output,
                    move_recipes=spec.move_recipes,
                    recipe_name=recipe_name,
                )
                submit_res = submit_future.result(timeout=_SUBMIT_TIMEOUT)
                if submit_res.get("returncode", 1) != 0 or not submit_res.get("job_id"):
                    detail = submit_res.get("stderr") or submit_res.get("stdout") or "unknown error"
                    return self._set(
                        run_id,
                        RunStatus(
                            RunState.FAILED,
                            RunPhase.SUBMIT,
                            -1.0,
                            f"qsub failed: {detail}",
                            {"submit": submit_res},
                        ),
                    )
                job_id = submit_res["job_id"]
                self._record(run_id, "job_id", job_id)
                self._set(
                    run_id,
                    RunStatus(
                        RunState.RUNNING,
                        RunPhase.PBS_QUEUED,
                        0.3,
                        f"PBS job {job_id} queued.",
                        {"job_id": job_id},
                    ),
                )

                # (3) Poll the PBS job to a terminal state.
                terminal = None
                while True:
                    if self._stopped(run_id):
                        with contextlib.suppress(Exception):
                            executor.submit(globus_compute.cancel_pbs, job_id).result(
                                timeout=_CHECK_TIMEOUT
                            )
                        return self._finish_cancelled(run_id)

                    check = executor.submit(globus_compute.check_pbs, job_id).result(
                        timeout=_CHECK_TIMEOUT
                    )
                    status = check.get("status")
                    if status == "running":
                        self._set(
                            run_id,
                            RunStatus(
                                RunState.RUNNING,
                                RunPhase.PBS_RUNNING,
                                0.55,
                                f"PBS job {job_id} running.",
                                {"job_id": job_id, "check": check},
                            ),
                        )
                    elif status == "queued":
                        self._set(
                            run_id,
                            RunStatus(
                                RunState.RUNNING,
                                RunPhase.PBS_QUEUED,
                                0.35,
                                f"PBS job {job_id} queued.",
                                {"job_id": job_id},
                            ),
                        )
                    if status in ("complete", "failed"):
                        terminal = status
                        break
                    self._interruptible_sleep(run_id, _PBS_POLL_SECONDS)

                if terminal == "failed":
                    return self._set(
                        run_id,
                        RunStatus(
                            RunState.FAILED,
                            RunPhase.PBS_RUNNING,
                            -1.0,
                            f"PBS job {job_id} failed.",
                            {"job_id": job_id},
                        ),
                    )

            # (4) Bring results back.
            local_results_dir = os.path.join(spec.home, "Processed") if spec.home else None
            if local_collection and dest_collection and remote_home and local_results_dir:
                if self._stopped(run_id):
                    return self._finish_cancelled(run_id)
                self._set(
                    run_id,
                    RunStatus(RunState.RUNNING, RunPhase.TRANSFER_OUT, 0.85, "Retrieving results…"),
                )
                items_out = [
                    {
                        "source_path": f"{str(remote_home).rstrip('/')}/Processed",
                        "destination_path": local_results_dir.replace("\\", "/"),
                        "recursive": True,
                    }
                ]
                task_id = globus_transfer.submit_transfer(
                    dest_collection,
                    local_collection,
                    items_out,
                    sync_level=globus_transfer.SYNC_LEVEL_MTIME,
                    label=f"PRISMA out: {recipe_name}",
                )
                self._record(run_id, "transfer_task", task_id)
                res = globus_transfer.wait_transfer(
                    task_id, should_continue=lambda: not self._stopped(run_id)
                )
                if self._stopped(run_id):
                    return self._finish_cancelled(run_id, transfer_task=task_id)
                if res.get("status") != globus_transfer.TRANSFER_SUCCEEDED:
                    return self._set(
                        run_id,
                        RunStatus(
                            RunState.FAILED,
                            RunPhase.TRANSFER_OUT,
                            -1.0,
                            f"Result transfer {res.get('status')}",
                            {"transfer": res},
                        ),
                    )

            self._set(
                run_id,
                RunStatus(
                    RunState.SUCCEEDED,
                    RunPhase.DONE,
                    1.0,
                    f"Run complete (PBS {job_id}).",
                    {"job_id": job_id},
                ),
            )
        except Exception as exc:  # surface any backend failure as a terminal status
            self._set(
                run_id, RunStatus(RunState.FAILED, RunPhase.DONE, -1.0, f"Direct run error: {exc}")
            )


__all__ = ["DirectComputeRunService"]
