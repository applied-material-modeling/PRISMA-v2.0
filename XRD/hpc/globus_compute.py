# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Globus Compute — the registered endpoint functions (+ maintainer registration)
==============================================================================
The two functions the PRISMA Flow invokes on the Crux multi-user Compute
endpoint (MEP): :func:`submit_pbs` (reproduce a non-interactive ``qsub``) and
:func:`check_pbs` (poll ``qstat``). Both return in ~1 second and stay far under
the Globus Compute 10 MB payload/result cap — they are control-plane only; bulk
data always moves via Globus **Transfer** (see ``globus_transfer.py``).

Security model
--------------
These bodies execute **on the endpoint, mapped to the maintainer's Crux UID**, so
they treat every argument as untrusted input from a beta user:

- :func:`validate_and_clamp_submit_args` (pure, unit-tested) clamps the
  allocation knobs to Crux's real limits, derives a filesystem-safe recipe name
  (no separators, no ``..``), and rejects any ``home``/``output`` path that would
  escape the allowed remote root.
- :func:`submit_pbs` builds an argument **list** and calls
  ``subprocess.run(argv, shell=False)`` — untrusted values are never interpolated
  into a shell string, and ``dispatch``/``output`` are whitelisted before they
  enter the ``qsub -v`` list (whose values become environment variables in the
  PBS job).

The MEP's ``allowed_functions`` further pins execution to exactly these two
registered UUIDs, so even a compromised Flow cannot run arbitrary code.

Author(s): William Gonzalez
Version: 1.2.0
"""

from __future__ import annotations

import json
import posixpath
import re
import subprocess  # argv-only calls, shell=False, inputs validated/whitelisted
from typing import Any, cast

# --------------------------------------------------------------------------- #
# Crux allocation limits (mirror scripts/submit_crux.sh) and safe choices
# --------------------------------------------------------------------------- #
MIN_NODES, MAX_NODES = 1, 184  # workq-route supports 1-184 nodes
MIN_WORKERS_PER_NODE, MAX_WORKERS_PER_NODE = 1, 128  # Crux nodes have 128 cores
MIN_WALLTIME_HOURS, MAX_WALLTIME_HOURS = 1, 24  # up to 24h walltime

DISPATCH_CHOICES = ("auto", "frame", "azimuthal")
OUTPUT_CHOICES = ("zarr", "intensity", "full")

#: Untrusted paths must resolve to somewhere under this root on Crux. ``/eagle``
#: is the project filesystem; the maintainer may pass a tighter root (e.g.
#: ``/eagle/<proj>``) via ``allowed_root``.
DEFAULT_ALLOWED_REMOTE_ROOT = "/eagle"

#: PBS script the endpoint's ``qsub`` submits. Resolved on the endpoint relative
#: to the maintainer's PRISMA checkout (the Flow may pass an absolute override).
DEFAULT_PBS_SCRIPT = "scripts/submit_crux_production.pbs"

#: Legal PBS job-id characters (e.g. ``1234567.cruxhost``). Defense-in-depth even
#: though ``check_pbs`` uses ``shell=False``.
_JOB_ID_RE = re.compile(r"^[A-Za-z0-9._\-\[\]]+$")
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


# --------------------------------------------------------------------------- #
# Pure validation helpers
# --------------------------------------------------------------------------- #


def _clamp_int(value: Any, low: int, high: int, name: str) -> int:
    """Coerce ``value`` to int and clamp it into ``[low, high]``.

    Raises :class:`ValueError` only when the value cannot be interpreted as an
    integer at all (out-of-range values are clamped, not rejected).
    """
    try:
        ivalue = int(value)
    except (TypeError, ValueError):
        try:
            ivalue = int(float(value))
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be an integer, got {value!r}") from None
    return max(low, min(high, ivalue))


def _safe_recipe_name(name: Any) -> str:
    """Derive a filesystem-safe ``*.json`` recipe name or raise :class:`ValueError`.

    Rejects anything with path separators, ``..``, or characters outside
    ``[A-Za-z0-9._-]`` so the name can never traverse out of the recipes
    directory on the endpoint. Ensures a ``.json`` suffix.
    """
    if not name or not isinstance(name, str):
        raise ValueError(f"recipe name must be a non-empty string, got {name!r}")
    if "/" in name or "\\" in name or ".." in name:
        raise ValueError(f"recipe name must not contain path separators or '..': {name!r}")
    # Guard against absolute/drive-qualified names and stray components.
    if name != posixpath.basename(name):
        raise ValueError(f"recipe name must be a bare filename: {name!r}")
    if not _SAFE_NAME_RE.match(name):
        raise ValueError(f"recipe name must contain only letters, digits, '.', '_', '-': {name!r}")
    return cast(str, name if name.endswith(".json") else f"{name}.json")


def _ensure_under_root(path: Any, root: str, label: str) -> str:
    """Return the normalized ``path`` after confirming it stays under ``root``.

    Uses POSIX normalization (the endpoint is Linux) so ``..`` segments are
    collapsed before the containment check — ``/eagle/p/../../etc`` is rejected.
    """
    if not path or not isinstance(path, str):
        raise ValueError(f"{label} must be a non-empty string, got {path!r}")
    norm = posixpath.normpath(path)
    norm_root = posixpath.normpath(root)
    if norm != norm_root and not norm.startswith(norm_root + "/"):
        raise ValueError(f"{label} {path!r} escapes the allowed remote root {root!r}")
    return cast(str, norm)


def _validate_choice(value: Any, choices: tuple[str, ...], label: str) -> str:
    """Return ``value`` if it is in ``choices``, else raise :class:`ValueError`."""
    if value not in choices:
        raise ValueError(f"{label} must be one of {choices}, got {value!r}")
    return cast(str, value)


def validate_and_clamp_submit_args(
    recipe_name: Any,
    home: Any,
    num_nodes: Any,
    workers_per_node: Any,
    walltime_hours: Any,
    allowed_root: str = DEFAULT_ALLOWED_REMOTE_ROOT,
    output_dir: Any = None,
) -> dict:
    """Validate + clamp the untrusted submit arguments (PURE — no ``qsub``).

    - ``num_nodes`` -> clamped to ``[1, 184]``,
    - ``workers_per_node`` -> clamped to ``[1, 128]``,
    - ``walltime_hours`` -> clamped to ``[1, 24]``,
      (all coerced to ``int``; a non-numeric value raises),
    - ``recipe_name`` -> sanitized to a bare ``*.json`` name (separators/``..``
      rejected),
    - ``home`` and ``output_dir`` (if given) -> must stay under ``allowed_root``
      (traversal rejected).

    Args:
        recipe_name: Proposed recipe filename (beta-supplied; untrusted).
        home: Remote workspace root for this run.
        num_nodes, workers_per_node, walltime_hours: Allocation knobs.
        allowed_root: Remote root the paths must stay within.
        output_dir: Optional explicit output directory to also containment-check.

    Returns:
        A dict of the cleaned values:
        ``{recipe_name, home, num_nodes, workers_per_node, walltime_hours,
        output_dir}`` (``output_dir`` is ``None`` when not supplied).

    Raises:
        ValueError: on non-numeric allocation, unsafe recipe name, or path
            traversal.
    """
    cleaned = {
        "recipe_name": _safe_recipe_name(recipe_name),
        "home": _ensure_under_root(home, allowed_root, "home"),
        "num_nodes": _clamp_int(num_nodes, MIN_NODES, MAX_NODES, "num_nodes"),
        "workers_per_node": _clamp_int(
            workers_per_node, MIN_WORKERS_PER_NODE, MAX_WORKERS_PER_NODE, "workers_per_node"
        ),
        "walltime_hours": _clamp_int(
            walltime_hours, MIN_WALLTIME_HOURS, MAX_WALLTIME_HOURS, "walltime_hours"
        ),
        "output_dir": (
            _ensure_under_root(output_dir, allowed_root, "output_dir") if output_dir else None
        ),
    }
    return cleaned


# --------------------------------------------------------------------------- #
# Endpoint functions (execute on Crux, mapped to the maintainer UID)
# --------------------------------------------------------------------------- #


def submit_pbs(
    recipe_str: str,
    home: str,
    num_nodes: int,
    workers_per_node: int,
    walltime_hours: int,
    dispatch: str = "auto",
    sequence: bool = False,
    output: str = "zarr",
    move_recipes: bool = True,
    recipe_name: str = "recipe.json",
    pbs_script: str = DEFAULT_PBS_SCRIPT,
    allowed_root: str = DEFAULT_ALLOWED_REMOTE_ROOT,
) -> dict:
    """Reproduce ``scripts/submit_crux.sh``'s ``qsub`` non-interactively (shell=False).

    Runs ON the endpoint. Validates/clamps every argument, writes the recipe JSON
    into ``<home>/Params/recipes/<safe_name>.json``, then submits::

        qsub -v WORKERS_PER_NODE=..,NO_MOVE_RECIPES=..,RECIPE_FILE=..,\\
                DISPATCH_MODE=..,SEQUENCE_MODE=..,OUTPUT_MODE=.. \\
             -l select=<N>:system=crux -l walltime=HH:00:00 <pbs_script>

    Security: the argument vector is a list (never a shell string), the recipe
    name is sanitized, ``home`` is containment-checked, and ``dispatch``/``output``
    are whitelisted before entering the ``-v`` list (those values become PBS job
    environment variables). ``sequence``/``move_recipes`` are coerced to the exact
    ``"true"``/``"false"`` tokens the PBS script expects.

    Args:
        recipe_str: The (already path-rewritten) recipe as a JSON string.
        home: Remote workspace root (contains ``Params/recipes``).
        num_nodes, workers_per_node, walltime_hours: Allocation (clamped).
        dispatch: ``auto`` | ``frame`` | ``azimuthal``.
        sequence: Sequential single-peak processing.
        output: ``zarr`` | ``intensity`` | ``full``.
        move_recipes: When ``False``, passes ``NO_MOVE_RECIPES=true``.
        recipe_name: Desired recipe filename (sanitized).
        pbs_script: PBS script path resolved on the endpoint.
        allowed_root: Remote root ``home`` must stay under.

    Returns:
        ``{"job_id", "run_dir", "recipe_path", "returncode", "stdout", "stderr"}``.
    """
    args = validate_and_clamp_submit_args(
        recipe_name, home, num_nodes, workers_per_node, walltime_hours, allowed_root
    )
    dispatch = _validate_choice(dispatch, DISPATCH_CHOICES, "dispatch")
    output = _validate_choice(output, OUTPUT_CHOICES, "output")

    # Validate the recipe parses as JSON before persisting it (reject garbage).
    try:
        json.loads(recipe_str)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"recipe_str is not valid JSON: {exc}") from exc

    import os  # local import keeps the endpoint body self-contained

    recipes_dir = posixpath.join(args["home"], "Params", "recipes")
    os.makedirs(recipes_dir, exist_ok=True)
    recipe_path = posixpath.join(recipes_dir, args["recipe_name"])
    with open(recipe_path, "w", encoding="utf-8") as handle:
        handle.write(recipe_str)

    no_move = "true" if not move_recipes else "false"
    sequence_flag = "true" if sequence else "false"
    walltime_pbs = f"{args['walltime_hours']:02d}:00:00"

    # Every token below is validated/clamped/whitelisted, so the -v list cannot
    # inject extra variables or shell metacharacters.
    var_list = (
        f"WORKERS_PER_NODE={args['workers_per_node']},"
        f"NO_MOVE_RECIPES={no_move},"
        f"RECIPE_FILE={args['recipe_name']},"
        f"DISPATCH_MODE={dispatch},"
        f"SEQUENCE_MODE={sequence_flag},"
        f"OUTPUT_MODE={output}"
    )
    argv = [
        "qsub",
        "-v",
        var_list,
        "-l",
        f"select={args['num_nodes']}:system=crux",
        "-l",
        f"walltime={walltime_pbs}",
        pbs_script,
    ]

    # argv list + shell=False + validated/whitelisted inputs (no shell injection).
    result = subprocess.run(argv, shell=False, capture_output=True, text=True, check=False)
    return {
        "job_id": result.stdout.strip(),
        "run_dir": args["home"],
        "recipe_path": recipe_path,
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }


def _parse_qstat(text: str) -> dict[str, str]:
    """Parse ``qstat -f`` key/value output into a flat dict (best-effort)."""
    fields: dict[str, str] = {}
    current_key: str | None = None
    for raw in text.splitlines():
        if not raw.strip():
            continue
        # Continuation lines are indented with no ' = '.
        if raw.startswith(("\t", "    ")) and " = " not in raw and current_key:
            fields[current_key] += raw.strip()
            continue
        if " = " in raw:
            key, _, value = raw.partition(" = ")
            current_key = key.strip()
            fields[current_key] = value.strip()
    return fields


def _clean_pbs_path(value: str) -> str:
    """Strip the leading ``host:`` from a PBS ``Output_Path``/``Error_Path``."""
    return value.split(":", 1)[1] if ":" in value else value


def check_pbs(job_id: str) -> dict:
    """Poll ``qstat -x -f <job_id>`` and map PBS state to a coarse status.

    Runs ON the endpoint. ``-x`` includes finished jobs so we can distinguish
    completion from failure via ``Exit_status``.

    State mapping:
    - ``Q``/``H`` -> ``queued``; a not-yet-registered job id is also ``queued``,
    - ``R``/``E``/``B``/``S`` -> ``running``,
    - ``F``/``C`` -> ``complete`` if ``Exit_status == 0`` else ``failed``,
    - a non-zero ``Exit_status`` anywhere -> ``failed``.

    Args:
        job_id: PBS job id returned by :func:`submit_pbs`.

    Returns:
        ``{"status", "job_state", "exit_status", "out_paths"}`` where ``status``
        is ``queued`` | ``running`` | ``complete`` | ``failed`` and ``out_paths``
        lists the PBS stdout/stderr paths (informational).

    Raises:
        ValueError: if ``job_id`` contains unexpected characters.
    """
    if not job_id or not _JOB_ID_RE.match(str(job_id)):
        raise ValueError(f"invalid PBS job id: {job_id!r}")

    # argv list + shell=False + job_id validated above (no shell injection).
    result = subprocess.run(
        ["qstat", "-x", "-f", str(job_id)],
        shell=False,
        capture_output=True,
        text=True,
        check=False,
    )
    combined = f"{result.stdout}\n{result.stderr}"

    # PBS hasn't registered the job yet (or it aged out of history): treat as queued.
    if "Unknown Job Id" in combined or "job not found" in combined.lower():
        return {"status": "queued", "job_state": None, "exit_status": None, "out_paths": []}

    fields = _parse_qstat(result.stdout)
    job_state = fields.get("job_state")
    exit_raw = fields.get("Exit_status")
    exit_status = None
    if exit_raw is not None:
        try:
            exit_status = int(exit_raw)
        except ValueError:
            exit_status = None

    out_paths = [
        _clean_pbs_path(fields[key]) for key in ("Output_Path", "Error_Path") if fields.get(key)
    ]

    if job_state in ("Q", "H") or job_state is None:
        status = "queued"
    elif job_state in ("R", "E", "B", "S"):
        status = "running"
    elif job_state in ("F", "C"):
        status = "complete" if (exit_status in (None, 0)) else "failed"
    else:
        status = "running"

    # A recorded non-zero exit code is authoritative regardless of state letter.
    if exit_status not in (None, 0):
        status = "failed"

    return {
        "status": status,
        "job_state": job_state,
        "exit_status": exit_status,
        "out_paths": out_paths,
    }


def cancel_pbs(job_id: str) -> dict:
    """Cancel a PBS job via ``qdel`` (argv list, shell=False). Runs on the endpoint.

    Used by the direct backend's ``cancel()`` so a stopped run also kills the
    queued/running PBS job (not just client-side polling).

    Args:
        job_id: PBS job id returned by :func:`submit_pbs`.

    Returns:
        ``{"job_id", "returncode", "stdout", "stderr"}``.

    Raises:
        ValueError: if ``job_id`` contains unexpected characters.
    """
    if not job_id or not _JOB_ID_RE.match(str(job_id)):
        raise ValueError(f"invalid PBS job id: {job_id!r}")

    # argv list + shell=False + job_id validated above (no shell injection).
    result = subprocess.run(
        ["qdel", str(job_id)], shell=False, capture_output=True, text=True, check=False
    )
    return {
        "job_id": str(job_id),
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }


def probe() -> dict:
    """Return identity/host info from the endpoint — a smoke-test helper.

    Submitted by ``scripts/globus_smoke.py`` to confirm that a function actually
    executes on Crux (and, under an MEP, as the mapped maintainer UID), and that
    ``qsub`` is on PATH there. Self-contained (only stdlib) so it always ships by
    value regardless of what is installed on the endpoint.

    Returns:
        ``{"user", "uid", "hostname", "cwd", "has_qsub"}``.
    """
    import getpass
    import os
    import shutil
    import socket

    try:
        uid = os.getuid()  # POSIX only (Crux is Linux)
    except AttributeError:
        uid = None
    return {
        "user": getpass.getuser(),
        "uid": uid,
        "hostname": socket.gethostname(),
        "cwd": os.getcwd(),
        "has_qsub": shutil.which("qsub") is not None,
    }


# --------------------------------------------------------------------------- #
# Maintainer tool — register the two functions on Globus Compute
# --------------------------------------------------------------------------- #


def register_functions() -> dict:
    """Register :func:`submit_pbs` and :func:`check_pbs`; return their UUIDs.

    MAINTAINER-ONLY. Lazily imports ``globus_compute_sdk`` (the ``deploy`` extra);
    the returned UUIDs go into the MEP's ``allowed_functions`` and into the Flow's
    ``SetConstants`` (``submit_fn_id`` / ``check_fn_id``). See
    ``scripts/deploy_globus.md``.

    Returns:
        ``{"submit_pbs": <uuid>, "check_pbs": <uuid>}``.

    Raises:
        ImportError: if ``globus-compute-sdk`` is not installed (message points
            at the ``deploy`` extra).
    """
    from XRD.hpc.globus_auth import get_compute_client

    client = get_compute_client()
    submit_id = client.register_function(submit_pbs)
    check_id = client.register_function(check_pbs)
    ids = {"submit_pbs": submit_id, "check_pbs": check_id}
    print("Registered PRISMA Globus Compute functions:")
    for name, uuid in ids.items():
        print(f"  {name}: {uuid}")
    print("Add BOTH UUIDs to the MEP allowed_functions and the Flow SetConstants.")
    return ids


__all__ = [
    "MIN_NODES",
    "MAX_NODES",
    "MIN_WORKERS_PER_NODE",
    "MAX_WORKERS_PER_NODE",
    "MIN_WALLTIME_HOURS",
    "MAX_WALLTIME_HOURS",
    "DISPATCH_CHOICES",
    "OUTPUT_CHOICES",
    "DEFAULT_ALLOWED_REMOTE_ROOT",
    "DEFAULT_PBS_SCRIPT",
    "validate_and_clamp_submit_args",
    "submit_pbs",
    "check_pbs",
    "cancel_pbs",
    "probe",
    "register_functions",
]
