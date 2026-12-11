# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Batch Processor Subprocess Helpers
==================================
Qt-free utilities for launching ``run_batch_processor.py`` in a separate process
and talking to it over its line-based stdout IPC protocol. Used by
:class:`XRD.hpc.local_run_service.LocalRunService`; this module holds NO GUI code
so the service layer stays importable without a Qt runtime.

Responsibilities:
- Write a temporary recipe-list JSON file for the subprocess.
- Build the ``python run_batch_processor.py ...`` argv from run options.
- Launch the subprocess hidden, with stdout captured (line-buffered).
- Kill the whole process tree (subprocess + any worker children).
- Parse the still-live ``PRISMA_PROGRESS`` / ``PRISMA_ERROR`` IPC lines.

The IPC protocol (emitted by ``batch_processor.py``):
    PRISMA_PROGRESS:<recipe>:<status>:<current>:<total>
    PRISMA_ERROR:<recipe>:<type>:<message>          (message may contain colons)

Author(s): William Gonzalez
Version: 1.2.0
"""

import contextlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from XRD.core.logging_config import get_logger

# Module logger
logger = get_logger(__name__)

#: Repo root — three levels up from this file (XRD/processing/<this>.py).
_REPO_ROOT = Path(__file__).parent.parent.parent


def create_recipe_list_file(recipe_files: list[str]) -> str:
    """Write a temporary JSON file listing the recipe paths for the subprocess.

    Args:
        recipe_files: Absolute paths to recipe JSON files.

    Returns:
        Path to the temporary ``{"recipes": [...]}`` JSON file.
    """
    fd, temp_path = tempfile.mkstemp(suffix=".json", prefix="prisma_recipes_")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"recipes": list(recipe_files)}, f, indent=2)
    return temp_path


def build_batch_argv(
    recipe_list_file: str,
    home: str,
    workers: int | None = None,
    no_move: bool = False,
    sequence: bool = False,
    output: str = "zarr",
    dispatch: str = "auto",
) -> list[str]:
    """Build the argv to launch ``run_batch_processor.py`` as a subprocess.

    Mirrors the ``batch_processor`` CLI. Flags that match the CLI defaults are
    omitted so the command line stays minimal.

    Args:
        recipe_list_file: Path to the recipe-list JSON (see
            :func:`create_recipe_list_file`).
        home: Workspace/home directory (``--home``).
        workers: Local worker count. Added as ``--workers N`` only when > 1;
            ``None``/``1`` means serial and is left off.
        no_move: If True, add ``--no-move`` (keep recipes in place).
        sequence: If True, add ``--sequence`` (isolate peaks).
        output: Output mode; added as ``--output`` only when not ``"zarr"``.
        dispatch: Dispatch mode; added as ``--dispatch`` only when not ``"auto"``.

    Returns:
        The argv list, starting with ``sys.executable``.

    Frozen exe vs source checkout:
        In a PyInstaller build ``sys.executable`` is ``PRISMA.exe`` (not python) and
        ``run_batch_processor.py`` is not bundled, so ``PRISMA.exe -u <script>`` would
        fall through to the launcher's argparse and exit 2. When frozen we instead
        re-exec the exe's hidden batch sub-command (``PRISMA.exe --run-batch …``,
        dispatched in ``run_prisma.py``). The ``-u`` flag is python-only, so it is
        dropped in frozen mode; :func:`launch_batch_subprocess` sets
        ``PYTHONUNBUFFERED=1`` instead to keep the IPC stream real-time.
    """
    if getattr(sys, "frozen", False):
        # Frozen: re-enter this same exe in batch mode (see run_prisma._dispatch).
        argv: list[str] = [sys.executable, "--run-batch"]
    else:
        # Source checkout: launch the dev wrapper script with a real interpreter.
        batch_script = _REPO_ROOT / "run_batch_processor.py"
        argv = [
            sys.executable,
            "-u",  # unbuffered — critical for real-time IPC line capture
            str(batch_script),
        ]

    argv += [
        "--recipe-list",
        str(recipe_list_file),
        "--home",
        str(home),
    ]

    if no_move:
        argv.append("--no-move")
    if workers and workers > 1:
        argv.extend(["--workers", str(workers)])
    if sequence:
        argv.append("--sequence")
    if output != "zarr":
        argv.extend(["--output", output])
    if dispatch != "auto":
        argv.extend(["--dispatch", dispatch])

    return argv


def launch_batch_subprocess(argv: list[str], show_terminal: bool = False) -> subprocess.Popen:
    """Launch the batch processor subprocess with stdout captured.

    The process is run hidden (no console window on Windows) with ``stderr``
    merged into ``stdout`` so a single reader can consume the IPC stream.

    Args:
        argv: Command line (see :func:`build_batch_argv`).
        show_terminal: Reserved for a future visible-console mode. Kept simple:
            the process is always launched with captured, line-buffered output
            because the IPC protocol depends on reading stdout.

    Returns:
        The running :class:`subprocess.Popen` (text mode, line-buffered).
    """
    # Force unbuffered child output so the IPC lines arrive in real time. The
    # source path also passes ``-u``; the frozen exe cannot take ``-u`` (it is a
    # python-only flag), so PYTHONUNBUFFERED is what keeps the frozen child's
    # stdout line-flushed. Inherit the parent environment so the child (and its
    # spawned workers) find GSAS-II / GSAS2DIR exactly as the GUI did.
    child_env = {**os.environ, "PYTHONUNBUFFERED": "1"}

    popen_kwargs: dict = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "bufsize": 1,  # line-buffered
        "env": child_env,
    }

    # Source checkout: run from the repo root so the child can import ``XRD`` and
    # find ``run_batch_processor.py``. Frozen: the exe locates its bundled modules
    # via the frozen importer (not cwd), and ``_REPO_ROOT`` points inside the
    # bundle — so inherit the parent's working directory instead.
    if not getattr(sys, "frozen", False):
        popen_kwargs["cwd"] = str(_REPO_ROOT)

    # Windows: hide the console window of the child process.
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

    try:
        return subprocess.Popen(argv, **popen_kwargs)
    except Exception as e:
        logger.error("Failed to launch batch subprocess: %s", e)
        raise


def kill_process_tree(process: subprocess.Popen) -> None:
    """Kill a subprocess and all of its child processes (e.g. local workers).

    Uses ``psutil`` for a recursive kill when available, falling back to a plain
    ``process.kill()`` if ``psutil`` is missing or misbehaves.

    Args:
        process: The :class:`subprocess.Popen` to terminate.
    """
    try:
        import psutil

        try:
            parent = psutil.Process(process.pid)
        except psutil.NoSuchProcess:
            return  # already gone

        # Kill children first, then the parent.
        for child in parent.children(recursive=True):
            with contextlib.suppress(psutil.NoSuchProcess):
                child.kill()
        with contextlib.suppress(psutil.NoSuchProcess):
            parent.kill()
    except Exception:
        # psutil unavailable/mocked or any unexpected failure — best-effort kill.
        with contextlib.suppress(Exception):
            process.kill()


def parse_ipc_line(line: str) -> dict | None:
    """Parse one line of the batch processor's stdout IPC protocol.

    Recognizes three message kinds emitted by ``batch_processor.py``:

    - ``PRISMA_PROGRESS:<recipe>:<status>:<current>:<total>`` (exactly 5 fields;
      ``current``/``total`` are integers).
    - ``PRISMA_ERROR:<recipe>:<type>:<message>`` (4 fields; the message may
      itself contain colons and is preserved verbatim).
    - ``PRISMA_OUTPUT:<recipe>:<path>`` (3 fields; the path may contain colons,
      e.g. a Windows drive, and is preserved verbatim).

    Args:
        line: A single stdout line (trailing newline tolerated).

    Returns:
        For progress: ``{"kind": "progress", "recipe", "status", "current":
        int, "total": int}``. For error: ``{"kind": "error", "recipe", "type",
        "message"}``. For output: ``{"kind": "output", "recipe", "path"}``.
        ``None`` if the line is not a recognized IPC message.
    """
    if not line:
        return None
    line = line.rstrip("\r\n")

    if line.startswith("PRISMA_PROGRESS:"):
        # 5 fixed fields: prefix, recipe, status, current, total.
        parts = line.split(":", 4)
        if len(parts) != 5:
            return None
        _, recipe, status, current_s, total_s = parts
        try:
            current = int(current_s)
            total = int(total_s)
        except ValueError:
            return None
        return {
            "kind": "progress",
            "recipe": recipe,
            "status": status,
            "current": current,
            "total": total,
        }

    if line.startswith("PRISMA_ERROR:"):
        # 4 fields; keep colons in the message via maxsplit.
        parts = line.split(":", 3)
        if len(parts) != 4:
            return None
        _, recipe, err_type, message = parts
        return {
            "kind": "error",
            "recipe": recipe,
            "type": err_type,
            "message": message,
        }

    if line.startswith("PRISMA_OUTPUT:"):
        # 3 fields; keep colons in the path (Windows drive) via maxsplit.
        parts = line.split(":", 2)
        if len(parts) != 3:
            return None
        _, recipe, path = parts
        if not path:
            return None
        return {
            "kind": "output",
            "recipe": recipe,
            "path": path,
        }

    return None


__all__ = [
    "create_recipe_list_file",
    "build_batch_argv",
    "launch_batch_subprocess",
    "kill_process_tree",
    "parse_ipc_line",
]
