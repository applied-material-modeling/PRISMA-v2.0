# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Globus Transfer — data staging (pure planning + direct-mode transfer ops)
=========================================================================
The planning helpers (hashing, path rewrite, item building, manifest) are pure,
deterministic, and unit-testable: they compute *what* to move and *where* it
should land on Crux. Two transports consume them: a Globus **Transfer** action
inside the Flow (see ``globus_flows.py``), and — for the maintainer "direct"
backend — the networked ``submit_transfer`` / ``poll_transfer`` / ``wait_transfer``
/ ``cancel_transfer`` at the bottom (globus_sdk imported lazily). Bulk data always
moves via Transfer, never through Globus Compute (which caps payload + result at
10 MB — control-plane only).

Responsibilities
----------------
- :func:`compute_dataset_hash` — a stable, content-inclusive fingerprint of an
  image directory. Used to name a unique remote *inbox* so re-runs of the same
  data reuse the same destination and Globus can skip already-synced files.
- :func:`rewrite_recipe_paths` — rewrite a recipe's local path fields to point at
  the remote inbox (so the recipe is valid *on Crux* after transfer).
- :func:`build_transfer_items` — the list of ``{source, destination, recursive}``
  items the Transfer action consumes, mapping local paths → the remote inbox.
- Sync-level constants + :func:`describe_sync_level` — the recommended Globus
  Transfer ``sync_level`` and the tradeoffs.
- :func:`read_manifest` / :func:`write_manifest` — a purely *advisory* local
  cache in ``~/.prisma``. Globus's own ``sync_level`` is the source of truth for
  skip decisions; the manifest is a UX convenience only.

The recipe PATH fields handled here match the schema in
``XRD/processing/recipe_validator.py``:
``images_path`` (dir), ``refs_path`` (dir), ``control_file`` (file),
``mask_file`` (file), and ``home_dir`` (workspace root).

Author(s): William Gonzalez
Version: 1.2.0
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, cast

# --------------------------------------------------------------------------- #
# Sync-level vocabulary (mirrors Globus Transfer's ``sync_level``)
# --------------------------------------------------------------------------- #
# Globus decides whether to (re)transfer each file by comparing source and
# destination at the chosen level. Higher = safer but slower.
SYNC_LEVEL_EXISTS = 0  # transfer only if the destination file is absent
SYNC_LEVEL_SIZE = 1  # ...also if sizes differ
SYNC_LEVEL_MTIME = 2  # ...also if the source is newer (mtime)
SYNC_LEVEL_CHECKSUM = 3  # ...also if checksums differ (most robust)

#: Default for PRISMA image staging. Detector images are effectively immutable,
#: so a checksum comparison never re-moves unchanged data yet is guaranteed
#: correct even if two different acquisitions share a size AND an mtime. The
#: tradeoff: level 3 reads every byte on both ends to checksum, so the *first*
#: transfer is not faster — but subsequent re-runs of the same dataset skip
#: cleanly and safely. For very large, known-immutable sets a site may drop to
#: level 1 (size) to save checksum I/O; PRISMA prefers correctness by default.
RECOMMENDED_SYNC_LEVEL = SYNC_LEVEL_CHECKSUM

_SYNC_LEVEL_DESCRIPTIONS = {
    SYNC_LEVEL_EXISTS: "exists — copy only files missing at the destination",
    SYNC_LEVEL_SIZE: "size — also copy when file sizes differ",
    SYNC_LEVEL_MTIME: "mtime — also copy when the source is newer",
    SYNC_LEVEL_CHECKSUM: "checksum — also copy when checksums differ (safest)",
}

#: Advisory local manifest location. NOT authoritative for skip decisions.
DEFAULT_MANIFEST_PATH = Path.home() / ".prisma" / "transfer_manifest.json"

#: Recipe fields that are directories (transferred recursively).
_DIR_FIELDS = ("images_path", "refs_path")
#: Recipe fields that are single files.
_FILE_FIELDS = ("control_file", "mask_file")


def describe_sync_level(level: int) -> str:
    """Return a human-readable description of a Globus Transfer ``sync_level``.

    Args:
        level: One of :data:`SYNC_LEVEL_EXISTS` (0) .. :data:`SYNC_LEVEL_CHECKSUM` (3).

    Returns:
        A short description; ``"unknown sync level <n>"`` for out-of-range input.
    """
    return _SYNC_LEVEL_DESCRIPTIONS.get(int(level), f"unknown sync level {level}")


# --------------------------------------------------------------------------- #
# Path helpers — cross-platform, remote paths are ALWAYS POSIX ("/")
# --------------------------------------------------------------------------- #


def normalize_relpath(relpath: str) -> str:
    """Normalize a relative path to POSIX separators.

    Windows and POSIX walkers produce ``sub\\a.tif`` vs ``sub/a.tif`` for the
    same tree. Collapsing to ``/`` guarantees :func:`compute_dataset_hash` yields
    the *same* hash for the same content regardless of the OS that computed it.
    """
    return relpath.replace("\\", "/")


def _basename(path: str) -> str:
    """Return the final path component, splitting on BOTH ``/`` and ``\\``.

    ``os.path.basename`` only understands the host OS separator, so a Windows
    recipe path processed on POSIX (or vice-versa) would not split correctly.
    This makes basename extraction independent of the running OS.
    """
    stripped = path.rstrip("/\\")
    parts = re.split(r"[\\/]", stripped)
    return parts[-1] if parts else stripped


def remote_inbox(remote_home: str, dataset_hash: str) -> str:
    """The remote inbox directory for a dataset: ``<remote_home>/inbox/<hash>``.

    Shared by :func:`rewrite_recipe_paths` and :func:`build_transfer_items` so
    the rewritten recipe and the transfer destinations always agree.
    """
    return f"{remote_home.rstrip('/')}/inbox/{dataset_hash}"


# --------------------------------------------------------------------------- #
# Dataset fingerprint
# --------------------------------------------------------------------------- #


def hash_file_entries(entries: Any) -> str:
    """Hash an iterable of ``(relpath, size, mtime)`` tuples deterministically.

    This is the pure core of :func:`compute_dataset_hash`, exposed so the
    hashing contract can be unit-tested independently of the filesystem:

    - relpaths are POSIX-normalized (``\\`` -> ``/``) so separator style never
      changes the result,
    - entries are sorted so directory-walk order never changes the result,
    - ``size`` AND ``mtime`` both participate, so two files that share a size
      but differ in content (hence mtime) do not collide.

    Args:
        entries: iterable of ``(relpath: str, size: int, mtime: int)``.

    Returns:
        The first 16 hex chars of the SHA-256 digest.
    """
    normalized = sorted(
        (normalize_relpath(str(rel)), int(size), int(mtime)) for rel, size, mtime in entries
    )
    digest = hashlib.sha256()
    for rel, size, mtime in normalized:
        digest.update(f"{rel}\x00{size}\x00{mtime}\n".encode())
    return digest.hexdigest()[:16]


def compute_dataset_hash(images_path: str) -> str:
    """Compute a stable, content-inclusive fingerprint of an image directory.

    Walks every file under ``images_path`` and records, for each, its
    POSIX-normalized path relative to ``images_path``, its size, and its
    modification time (nanoseconds). The SHA-256 over the *sorted* tuples is
    truncated to 16 hex chars.

    Why size AND mtime AND relpath:
    - size-only would collide when a file is edited to the same length,
    - mtime catches same-size edits,
    - relpath ties the fingerprint to the tree layout, not just file contents,
    - POSIX-normalizing relpaths makes Windows and POSIX agree on the same tree.

    A missing or empty directory hashes the empty entry set (a constant), which
    is fine: callers validate path existence separately before staging.

    Args:
        images_path: Local path to the image directory (or a single file).

    Returns:
        16-character hex fingerprint.
    """
    base = Path(images_path)
    entries: list[tuple[str, int, int]] = []

    if base.is_dir():
        for path in base.rglob("*"):
            if path.is_file():
                rel = path.relative_to(base).as_posix()
                stat = path.stat()
                entries.append((rel, stat.st_size, stat.st_mtime_ns))
    elif base.is_file():
        stat = base.stat()
        entries.append((base.name, stat.st_size, stat.st_mtime_ns))

    return hash_file_entries(entries)


# --------------------------------------------------------------------------- #
# Recipe path rewriting (local -> remote inbox)
# --------------------------------------------------------------------------- #


def rewrite_recipe_paths(recipe: dict, remote_home: str, dataset_hash: str) -> dict:
    """Return a deep copy of ``recipe`` with local paths pointed at the remote inbox.

    Every present path field is rewritten to sit under
    ``<remote_home>/inbox/<dataset_hash>/`` (preserving each field's basename),
    and ``home_dir`` is set to ``remote_home`` so outputs land in the maintainer's
    Crux workspace. Fields that are absent, ``None``, or empty are skipped (the
    original recipe is never mutated).

    Args:
        recipe: The recipe dict (as loaded from a recipe JSON file).
        remote_home: Remote workspace root on Crux, e.g. ``/eagle/<proj>/prisma``.
        dataset_hash: Fingerprint from :func:`compute_dataset_hash`.

    Returns:
        A new recipe dict valid *on Crux* after the matching transfer completes.
    """
    import copy

    out = copy.deepcopy(recipe)
    inbox = remote_inbox(remote_home, dataset_hash)

    for field in (*_DIR_FIELDS, *_FILE_FIELDS):
        value = out.get(field)
        if not value:  # skip absent / None / ""
            continue
        out[field] = f"{inbox}/{_basename(str(value))}"

    out["home_dir"] = remote_home
    return out


def build_transfer_items(recipe: dict, dataset_hash: str, remote_home: str) -> list[dict]:
    """Build the Transfer action's item list mapping local sources -> remote inbox.

    Each item is ``{"source_path", "destination_path", "recursive"}``:
    - ``images_path`` and ``refs_path`` are directories -> ``recursive=True``,
    - ``control_file`` and ``mask_file`` are single files -> ``recursive=False``.

    Sources are the recipe's *local* path values as-is (Globus resolves them
    against the source collection root); destinations are the remote inbox paths
    that :func:`rewrite_recipe_paths` will have written into the recipe, so the
    transferred layout and the rewritten recipe always agree. Absent/empty fields
    are skipped.

    Args:
        recipe: The (original, local) recipe dict.
        dataset_hash: Fingerprint from :func:`compute_dataset_hash`.
        remote_home: Remote workspace root on Crux.

    Returns:
        A list of transfer-item dicts (possibly empty).
    """
    inbox = remote_inbox(remote_home, dataset_hash)
    items: list[dict] = []

    for field in _DIR_FIELDS:
        value = recipe.get(field)
        if not value:
            continue
        items.append(
            {
                "source_path": str(value),
                "destination_path": f"{inbox}/{_basename(str(value))}",
                "recursive": True,
            }
        )

    for field in _FILE_FIELDS:
        value = recipe.get(field)
        if not value:
            continue
        items.append(
            {
                "source_path": str(value),
                "destination_path": f"{inbox}/{_basename(str(value))}",
                "recursive": False,
            }
        )

    return items


# --------------------------------------------------------------------------- #
# Advisory local manifest (NOT authoritative)
# --------------------------------------------------------------------------- #


def read_manifest(path: str | os.PathLike | None = None) -> dict:
    """Read the advisory local transfer manifest.

    IMPORTANT: This manifest is a *hint* for UX (e.g. "you've staged this dataset
    before"). It is NOT the source of truth for whether a transfer can be
    skipped — **Globus Transfer's ``sync_level`` is**. Callers MUST always submit
    the transfer and let Globus decide per-file; never skip a transfer solely
    because a (possibly stale) manifest entry exists. The remote inbox could have
    been cleaned, partially transferred, or modified out-of-band.

    Args:
        path: Manifest file path; defaults to ``~/.prisma/transfer_manifest.json``.

    Returns:
        A dict keyed by dataset hash (``{}`` if the file is missing or unreadable).
    """
    manifest_path = Path(path) if path is not None else DEFAULT_MANIFEST_PATH
    if not manifest_path.exists():
        return {}
    try:
        with open(manifest_path, encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        # A corrupt advisory cache must never break a run — behave as if empty.
        return {}


def write_manifest(path: str | os.PathLike | None, entry: dict) -> None:
    """Record one advisory manifest ``entry`` (merged into the existing file).

    The entry is stored under its ``dataset_hash`` key when present (so re-staging
    the same dataset overwrites its prior record); otherwise it is appended under
    a synthetic ``entry-<n>`` key. See :func:`read_manifest` for why this is
    advisory only and must not gate transfers.

    Args:
        path: Manifest file path; ``None`` uses ``~/.prisma/transfer_manifest.json``.
        entry: A JSON-serializable dict (e.g. ``{"dataset_hash", "remote_inbox",
            "transferred_at"}``).
    """
    manifest_path = Path(path) if path is not None else DEFAULT_MANIFEST_PATH
    manifest = read_manifest(manifest_path)

    key = str(entry.get("dataset_hash")) if entry.get("dataset_hash") else None
    if key is None:
        key = f"entry-{len(manifest)}"
    manifest[key] = entry

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)


# --------------------------------------------------------------------------- #
# Networked transfer operations (direct-mode) — LAZY Globus imports
# --------------------------------------------------------------------------- #
# Unlike the pure helpers above, these submit/monitor real Globus Transfer tasks
# for the maintainer "direct" backend (XRD/hpc/direct_run_service.py). globus_sdk
# is imported lazily (via globus_auth) so this module still imports with no Globus
# package installed. Bulk data moves here — never through Globus Compute.

TRANSFER_SUCCEEDED = "SUCCEEDED"
TRANSFER_FAILED = "FAILED"
_TRANSFER_TERMINAL = frozenset({TRANSFER_SUCCEEDED, TRANSFER_FAILED})


def is_transfer_terminal(status: str | None) -> bool:
    """True if a Globus Transfer ``status`` is terminal (SUCCEEDED/FAILED)."""
    return status in _TRANSFER_TERMINAL


def submit_transfer(
    source_collection: str,
    dest_collection: str,
    items: list[dict],
    sync_level: int = RECOMMENDED_SYNC_LEVEL,
    label: str | None = None,
    verify_checksum: bool = True,
    client_id: str | None = None,
) -> str:
    """Submit a Globus Transfer task and return its ``task_id``.

    Args:
        source_collection: Source collection/endpoint UUID (e.g. local GCP).
        dest_collection: Destination collection UUID (e.g. an ALCF DTN / guest collection).
        items: :func:`build_transfer_items` output (``source_path``,
            ``destination_path``, ``recursive``).
        sync_level: Globus ``sync_level`` (default checksum; see :func:`describe_sync_level`).
        label: Optional human label shown in the Globus web app.
        verify_checksum: Verify each file's checksum after transfer.
        client_id: Native Globus client id (else ``PRISMA_GLOBUS_CLIENT_ID``).

    Returns:
        The Globus Transfer ``task_id``.

    Raises:
        ImportError: if globus-sdk is not installed.
        ValueError: if ``items`` is empty.
    """
    if not items:
        raise ValueError("submit_transfer requires at least one transfer item")

    from XRD.hpc.globus_auth import get_transfer_client, require_globus_sdk

    globus_sdk = require_globus_sdk()
    client = get_transfer_client(client_id=client_id)
    transfer_data = globus_sdk.TransferData(
        client,
        source_collection,
        dest_collection,
        label=label,
        sync_level=int(sync_level),
        verify_checksum=verify_checksum,
    )
    for item in items:
        transfer_data.add_item(
            item["source_path"],
            item["destination_path"],
            recursive=bool(item.get("recursive", False)),
        )
    result = client.submit_transfer(transfer_data)
    return cast(str, result["task_id"])


def poll_transfer(task_id: str, client_id: str | None = None) -> dict:
    """Return a coarse, non-blocking status snapshot for a Transfer task.

    Returns:
        ``{"status", "bytes_transferred", "files_transferred", "nice_status"}``;
        ``status`` is Globus's ``ACTIVE`` | ``INACTIVE`` | ``SUCCEEDED`` | ``FAILED``.
    """
    from XRD.hpc.globus_auth import get_transfer_client

    client = get_transfer_client(client_id=client_id)
    task = client.get_task(task_id)
    return {
        "status": task.get("status"),
        "bytes_transferred": task.get("bytes_transferred"),
        "files_transferred": task.get("files_transferred"),
        "nice_status": task.get("nice_status"),
    }


def wait_transfer(
    task_id: str,
    timeout: int = 86400,
    poll_interval: int = 15,
    client_id: str | None = None,
    should_continue: Any = None,
) -> dict:
    """Block until a transfer is terminal, ``timeout`` elapses, or a stop is requested.

    Runs on a worker thread (never the GUI thread). ``should_continue`` is an
    optional zero-arg callable; when it returns falsy the wait returns early so a
    caller can cancel responsively. Returns the final :func:`poll_transfer`
    snapshot; a non-``SUCCEEDED`` terminal status is the caller's cue to fail.
    """
    import time

    from XRD.hpc.globus_auth import get_transfer_client

    client = get_transfer_client(client_id=client_id)
    step = max(1, min(int(poll_interval), 10))
    start = time.monotonic()
    while True:
        if should_continue is not None and not should_continue():
            break
        # task_wait returns True as soon as the task completes within ``step`` s.
        if client.task_wait(task_id, timeout=step, polling_interval=step):
            break
        if time.monotonic() - start > timeout:
            break
    return poll_transfer(task_id, client_id=client_id)


def cancel_transfer(task_id: str, client_id: str | None = None) -> None:
    """Best-effort cancel of a Globus Transfer task (idempotent)."""
    from XRD.hpc.globus_auth import get_transfer_client

    client = get_transfer_client(client_id=client_id)
    client.cancel_task(task_id)


__all__ = [
    "SYNC_LEVEL_EXISTS",
    "SYNC_LEVEL_SIZE",
    "SYNC_LEVEL_MTIME",
    "SYNC_LEVEL_CHECKSUM",
    "RECOMMENDED_SYNC_LEVEL",
    "DEFAULT_MANIFEST_PATH",
    "describe_sync_level",
    "normalize_relpath",
    "remote_inbox",
    "hash_file_entries",
    "compute_dataset_hash",
    "rewrite_recipe_paths",
    "build_transfer_items",
    "read_manifest",
    "write_manifest",
    "TRANSFER_SUCCEEDED",
    "TRANSFER_FAILED",
    "is_transfer_terminal",
    "submit_transfer",
    "poll_transfer",
    "wait_transfer",
    "cancel_transfer",
]
