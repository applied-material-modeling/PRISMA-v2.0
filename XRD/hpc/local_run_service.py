# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Local Run Service
=================
The local backend behind the :class:`XRD.hpc.run_service.RunService` facade. It
launches ``run_batch_processor.py`` as a hidden subprocess on the workstation and
tracks its progress by parsing the batch processor's stdout IPC protocol in a
background reader thread.

Design notes:
- Qt-FREE: uses only the standard library (``subprocess``, ``threading``,
  ``uuid``, ``time``) plus the Qt-free subprocess helpers. The GUI polls this
  through the facade and never blocks on it.
- ``poll`` is a NON-BLOCKING snapshot: the reader thread keeps a thread-safe
  view of the latest per-recipe progress / last error, and ``poll`` reads that
  under a lock without ever waiting on the child process.

Author(s): William Gonzalez
Version: 1.2.0
"""

import contextlib
import os
import tempfile
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from typing import Any

from XRD.core.logging_config import get_logger
from XRD.hpc.run_service import (
    RunHandle,
    RunPhase,
    RunSpec,
    RunState,
    RunStatus,
)
from XRD.processing import batch_processor_subprocess as bps

logger = get_logger(__name__)

#: Cap on buffered child output lines held in memory for the crash log. A batch
#: run's console output is normally small; this only bounds pathological cases.
#: When exceeded the oldest lines are dropped (a truncation note is written to
#: the head of the crash log).
_MAX_BUFFERED_LINES = 100_000


class _RunRecord:
    """Mutable, lock-guarded bookkeeping for a single local run.

    All mutable fields are read/written under :attr:`lock`; the child process
    handle and the reader thread are set once at start and then only observed.
    """

    def __init__(
        self, process: Any, recipe_list_file: str, home: str = "", run_id: str = ""
    ) -> None:
        self.process = process
        self.recipe_list_file = recipe_list_file
        self.home = home  # workspace root; crash logs land under <home>/Params/logs/
        self.run_id = run_id
        self.thread: threading.Thread | None = None
        self.lock = threading.Lock()

        # --- lock-guarded state updated by the reader thread ---
        # recipe -> (current, total) latest progress seen for that recipe.
        self.recipe_progress: dict[str, tuple[int, int]] = {}
        self.last_recipe: str | None = None
        self.last_status: str | None = None
        self.last_error: dict | None = None
        # True once any recipe reports a terminal Failed/Error status, so a run is
        # classified FAILED even if the child somehow exits 0 (belt-and-suspenders).
        self.had_recipe_failure: bool = False
        self.cancelled: bool = False
        self.finished: bool = False
        self.returncode: int | None = None

        # Full child output (stdout+stderr merged), kept in memory and flushed to
        # a log file ONLY if the run crashes (see _read_output). ``total_lines``
        # tracks how many lines were seen so a truncation note can be emitted when
        # the bounded buffer overflowed.
        self.output_lines: deque[str] = deque(maxlen=_MAX_BUFFERED_LINES)
        self.total_lines: int = 0
        self.log_path: str | None = None
        # Result locations reported by the child via PRISMA_OUTPUT (one per recipe).
        self.output_paths: list[str] = []


def _compute_progress(recipe_progress: dict[str, tuple[int, int]]) -> float:
    """Overall fraction from per-recipe (current, total) pairs.

    Returns ``sum(current) / sum(total)`` clamped to ``[0, 1]``, or ``-1.0`` when
    no totals are known yet.
    """
    if not recipe_progress:
        return -1.0
    total = sum(t for (_c, t) in recipe_progress.values())
    if total <= 0:
        return -1.0
    current = sum(c for (c, _t) in recipe_progress.values())
    return max(0.0, min(1.0, current / total))


def _write_run_log(
    home: str,
    lines: list[str],
    dropped: int,
    run_id: str,
    returncode: int | None,
    success: bool,
    output_paths: list[str],
) -> str | None:
    """Write the buffered child output to a run log; return its path (or None).

    Logs are organized by outcome under ``<home>/Params/logs/``:
    ``successful/`` for clean runs and ``failed/`` for crashes. Falls back to a
    ``prisma_logs`` folder in the system temp dir if the workspace is not
    writable. Cancelled runs are not logged (this function is simply not called).
    """
    from XRD.utils.path_manager import get_logs_path

    outcome = "successful" if success else "failed"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Keep the name short (Windows MAX_PATH): batch_run_<ts>_<8-hex>.log
    filename = f"batch_run_{timestamp}_{(run_id or 'unknown')[:8]}.log"

    header_lines = [
        f"PRISMA batch run — {outcome.upper()}",
        f"Timestamp:   {datetime.now().isoformat(timespec='seconds')}",
        f"Run ID:      {run_id}",
        f"Exit code:   {returncode}",
    ]
    for path in output_paths:
        header_lines.append(f"Results:     {path}")
    if dropped > 0:
        header_lines.append(
            f"NOTE: output truncated — {dropped} earlier line(s) dropped "
            f"(buffer cap {_MAX_BUFFERED_LINES})."
        )
    header_lines.append("=" * 70)
    content = "\n".join(header_lines) + "\n" + "\n".join(lines) + "\n"

    candidates: list[str] = []
    if home:
        candidates.append(os.path.join(get_logs_path(home), outcome))
    candidates.append(os.path.join(tempfile.gettempdir(), "prisma_logs", outcome))

    for directory in candidates:
        try:
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, filename)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return path
        except Exception as exc:  # pragma: no cover - defensive (disk/permission)
            logger.debug("Could not write run log to %s: %s", directory, exc)
            continue
    return None


class LocalRunService:
    """Local (workstation) backend implementing the ``RunService`` protocol.

    Runs are launched as isolated subprocesses; progress is scraped from the
    batch processor's stdout IPC protocol by a daemon reader thread per run.
    State is keyed by ``run_id`` so multiple handles can coexist.
    """

    def __init__(self, config: Any = None) -> None:
        self._config = config
        self._runs: dict[str, _RunRecord] = {}

    # ------------------------------------------------------------------ #
    # RunService protocol
    # ------------------------------------------------------------------ #

    def start(self, spec: RunSpec) -> RunHandle:
        """Validate ``spec``, launch the subprocess, and start monitoring it."""
        errors = spec.validate()
        if errors:
            raise ValueError("Invalid RunSpec: " + "; ".join(errors))

        recipe_list_file = bps.create_recipe_list_file(spec.recipes)
        argv = bps.build_batch_argv(
            recipe_list_file,
            spec.home,
            workers=spec.workers,
            no_move=not spec.move_recipes,
            sequence=spec.sequence,
            output=spec.output,
            dispatch=spec.dispatch,
        )

        logger.info("Launching local batch run (%d recipe(s))", len(spec.recipes))
        process = bps.launch_batch_subprocess(argv, show_terminal=False)

        run_id = uuid.uuid4().hex
        record = _RunRecord(
            process=process,
            recipe_list_file=recipe_list_file,
            home=spec.home,
            run_id=run_id,
        )
        self._runs[run_id] = record

        thread = threading.Thread(
            target=self._read_output,
            args=(record,),
            name=f"prisma-local-run-{run_id[:8]}",
            daemon=True,
        )
        record.thread = thread
        thread.start()

        return RunHandle(
            backend="local",
            run_id=run_id,
            started_at=time.time(),
            detail={"pid": process.pid, "recipe_list_file": recipe_list_file},
        )

    def poll(self, handle: RunHandle) -> RunStatus:
        """Return a non-blocking snapshot of the run's current status."""
        record = self._runs.get(handle.run_id)
        if record is None:
            return RunStatus(RunState.FAILED, RunPhase.DONE, -1.0, "Unknown run id.")

        with record.lock:
            cancelled = record.cancelled
            finished = record.finished
            returncode = record.returncode
            recipe_progress = dict(record.recipe_progress)
            last_error = dict(record.last_error) if record.last_error else None
            last_recipe = record.last_recipe
            last_status = record.last_status
            log_path = record.log_path
            output_paths = list(record.output_paths)
            had_recipe_failure = record.had_recipe_failure

        detail: dict[str, Any] = {"pid": record.process.pid}
        if recipe_progress:
            detail["recipes"] = recipe_progress
        if last_error:
            detail["error"] = last_error

        if cancelled:
            return RunStatus(RunState.CANCELLED, RunPhase.DONE, -1.0, "Run cancelled.", detail)

        progress = _compute_progress(recipe_progress)

        # The reader thread reaps the process and sets ``finished`` only after
        # draining every line, so terminal snapshots include the final output.
        if finished:
            if log_path:
                detail["log_path"] = log_path
            if output_paths:
                detail["output_paths"] = output_paths
                detail["output_path"] = output_paths[-1]

            if returncode == 0 and not had_recipe_failure and last_error is None:
                if output_paths:
                    message = f"Run completed. Results: {output_paths[-1]}"
                else:
                    message = "Run completed."
                return RunStatus(RunState.SUCCEEDED, RunPhase.DONE, 1.0, message, detail)

            if last_error:
                base = last_error["message"]
            elif had_recipe_failure:
                base = "One or more recipes failed during processing."
            else:
                base = f"Batch processor exited with code {returncode}."
            message = f"{base} Full log: {log_path}" if log_path else base
            return RunStatus(RunState.FAILED, RunPhase.DONE, progress, message, detail)

        # Still running (process alive, or exited but reader still draining).
        if last_error:
            message = f"Error: {last_error['message']}"
        elif last_recipe:
            message = f"Processing {last_recipe} ({last_status})"
        else:
            message = "Starting…"
        return RunStatus(RunState.RUNNING, RunPhase.PROCESSING, progress, message, detail)

    def cancel(self, handle: RunHandle) -> None:
        """Kill the run's process tree and mark it cancelled (idempotent)."""
        record = self._runs.get(handle.run_id)
        if record is None:
            return
        bps.kill_process_tree(record.process)
        with record.lock:
            record.cancelled = True

    def fetch_results(self, handle: RunHandle) -> str | None:
        """Local runs write outputs in place under ``spec.home``; nothing to fetch."""
        return None

    def close(self) -> None:
        """Best-effort cleanup: kill any live processes and join reader threads."""
        for record in list(self._runs.values()):
            try:
                if record.process.poll() is None:
                    bps.kill_process_tree(record.process)
            except Exception:
                pass
            thread = record.thread
            if thread is not None:
                thread.join(timeout=2.0)

    # ------------------------------------------------------------------ #
    # Internal: stdout reader thread
    # ------------------------------------------------------------------ #

    def _read_output(self, record: _RunRecord) -> None:
        """Consume the subprocess stdout, updating ``record`` under its lock.

        Runs in a daemon thread. Blocks on ``readline`` (fine off the GUI/poll
        thread); when the pipe reaches EOF the child has exited, so we reap it
        and mark the record finished with its return code.
        """
        process = record.process
        stdout = process.stdout
        try:
            if stdout is not None:
                for line in stdout:
                    parsed = bps.parse_ipc_line(line)
                    with record.lock:
                        # Buffer EVERY line (not just IPC) so a crash log can carry
                        # the real error (traceback / argparse usage / etc.).
                        record.total_lines += 1
                        record.output_lines.append(line.rstrip("\r\n"))
                        if parsed is None:
                            continue
                        if parsed["kind"] == "progress":
                            record.recipe_progress[parsed["recipe"]] = (
                                parsed["current"],
                                parsed["total"],
                            )
                            record.last_recipe = parsed["recipe"]
                            record.last_status = parsed["status"]
                            if parsed["status"] in ("Failed", "Error"):
                                record.had_recipe_failure = True
                        elif parsed["kind"] == "error":
                            record.last_error = parsed
                        elif parsed["kind"] == "output":
                            record.output_paths.append(parsed["path"])
        except Exception as e:  # pragma: no cover - defensive
            logger.debug("Reader thread error: %s", e)
        finally:
            try:
                returncode = process.wait()
            except Exception:  # pragma: no cover - defensive
                returncode = process.poll()
            if stdout is not None:
                with contextlib.suppress(Exception):
                    stdout.close()

            # Snapshot buffered output + error state, then write a log for any
            # completed run (into logs/successful or logs/failed). A user-cancelled
            # run (killed child) is not a completed run and writes nothing.
            with record.lock:
                had_error = record.last_error is not None
                had_recipe_failure = record.had_recipe_failure
                was_cancelled = record.cancelled
                buffered = list(record.output_lines)
                output_paths = list(record.output_paths)
                dropped = record.total_lines - len(buffered)

            log_path = None
            if not was_cancelled and returncode is not None:
                success = (returncode == 0) and not had_error and not had_recipe_failure
                log_path = _write_run_log(
                    record.home,
                    buffered,
                    dropped,
                    record.run_id,
                    returncode,
                    success,
                    output_paths,
                )

            # Set terminal fields together so poll() never sees ``finished`` without
            # the crash log path already resolved.
            with record.lock:
                record.returncode = returncode
                record.log_path = log_path
                record.finished = True


__all__ = ["LocalRunService"]
