# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Remote Run Service — the Globus one-click backend
=================================================
:class:`RemoteRunService` implements the backend-agnostic ``RunService`` contract
(``XRD/hpc/run_service.py``) by driving the PRISMA Globus Flow: it stages data,
starts the flow, and maps the flow's progress back onto ``RunStatus``. The GUI
Process tab talks only to the facade and never imports Globus directly.

Import safety: only the pure helpers (:mod:`XRD.hpc.globus_transfer`) and the
facade vocabulary are imported at module top. The networked flow operations
(:mod:`XRD.hpc.globus_flows`, which itself lazy-imports ``globus_sdk``) are
imported inside methods, so this module imports cleanly with no Globus package
installed and construction never touches the network.

Author(s): William Gonzalez
Version: 1.2.0
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from XRD.hpc.globus_transfer import (
    RECOMMENDED_SYNC_LEVEL,
    build_transfer_items,
    compute_dataset_hash,
    rewrite_recipe_paths,
)
from XRD.hpc.run_service import RunHandle, RunSpec, RunStatus


class RemoteRunService:
    """Run PRISMA batch jobs on Crux via the one-click Globus Flow.

    Args:
        config: A ``ConfigManager`` (or any object exposing
            ``get_remote_settings()``); the source of the Flow ID, collection
            UUIDs, remote home, and allocation defaults.
    """

    def __init__(self, config: Any = None) -> None:
        self.config = config

    # ------------------------------------------------------------------ #
    # RunService contract
    # ------------------------------------------------------------------ #

    def start(self, spec: RunSpec) -> RunHandle:
        """Stage data + start the Flow; return a :class:`RunHandle` immediately.

        Steps:
        1. read remote settings and verify the Flow ID / local collection / remote
           home are configured (else a clear :class:`RuntimeError`),
        2. fingerprint the first recipe's ``images_path`` into a dataset hash,
        3. rewrite the recipe's paths onto the remote inbox and build the in/out
           transfer item lists,
        4. assemble the flow input body and call
           :func:`XRD.hpc.globus_flows.run_flow`.

        Raises:
            ValueError: if ``spec`` is invalid or has no recipes.
            RuntimeError: if required remote settings are missing.
        """
        problems = spec.validate()
        if problems:
            raise ValueError("Invalid run spec: " + "; ".join(problems))
        if not spec.recipes:
            raise ValueError("Remote run requires at least one recipe.")

        settings = self.config.get_remote_settings() if self.config is not None else {}
        flow_id = settings.get("flow_id")
        local_collection = settings.get("local_collection")
        remote_home = settings.get("remote_home_dir")

        missing = [
            name
            for name, value in (
                ("Flow ID", flow_id),
                ("local Globus collection", local_collection),
                ("remote home directory", remote_home),
            )
            if not value
        ]
        if missing:
            raise RuntimeError(
                "Remote run is not configured: missing "
                + ", ".join(missing)
                + ". Paste the deployed Flow ID and your Globus Connect Personal "
                "collection UUID into PRISMA Settings, set the remote home "
                "directory, and authenticate with Globus, then try again."
            )

        # (2) fingerprint the first recipe's images.
        recipe_path = spec.recipes[0]
        with open(recipe_path, encoding="utf-8") as handle:
            recipe = json.load(handle)
        images_path = recipe.get("images_path") or recipe.get("image_folder") or ""
        dataset_hash = compute_dataset_hash(images_path)

        # (3) rewrite paths + build transfer item lists.
        rewritten = rewrite_recipe_paths(recipe, remote_home, dataset_hash)
        transfer_items = build_transfer_items(recipe, dataset_hash, remote_home)

        # Results land under the user's local workspace; the flow's TransferOut
        # pulls the remote Processed tree back (sync_level skips unchanged files).
        local_results_dir = os.path.join(spec.home, "Processed")
        result_transfer_items = [
            {
                "source_path": f"{str(remote_home).rstrip('/')}/Processed",
                "destination_path": _as_posix(local_results_dir),
                "recursive": True,
            }
        ]

        # Allocation: prefer explicit spec knobs, else the configured defaults.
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

        recipe_name = os.path.basename(recipe_path)

        body = {
            "source_collection": local_collection,
            "transfer_items": transfer_items,
            "result_transfer_items": result_transfer_items,
            "recipe": json.dumps(rewritten),
            "recipe_name": recipe_name,
            "num_nodes": num_nodes,
            "workers_per_node": workers_per_node,
            "walltime_hours": walltime_hours,
            "dispatch": spec.dispatch,
            "sequence": spec.sequence,
            "output": spec.output,
            "sync_level": RECOMMENDED_SYNC_LEVEL,
        }

        # (4) start the flow (networked — imported lazily).
        from XRD.hpc import globus_flows

        run_id = globus_flows.run_flow(body, self.config)

        return RunHandle(
            backend="remote",
            run_id=run_id,
            started_at=time.time(),
            detail={
                "flow_id": flow_id,
                "dataset_hash": dataset_hash,
                "remote_home": remote_home,
                "remote_inbox": f"{str(remote_home).rstrip('/')}/inbox/{dataset_hash}",
                "local_results_dir": local_results_dir,
                "recipe_name": recipe_name,
                "num_recipes": len(spec.recipes),
            },
        )

    def poll(self, handle: RunHandle) -> RunStatus:
        """Return the current flow status as a :class:`RunStatus` (non-blocking)."""
        from XRD.hpc import globus_flows

        return globus_flows.poll(handle.run_id, self.config)

    def cancel(self, handle: RunHandle) -> None:
        """Request cancellation of the flow run (best-effort, idempotent)."""
        from XRD.hpc import globus_flows

        globus_flows.cancel(handle.run_id, self.config)

    def fetch_results(self, handle: RunHandle) -> str | None:
        """Return the local results directory the flow's TransferOut delivered to.

        The Flow's final state already copies results to the user's local
        collection, so there is nothing to download here — we just report where
        they landed (or ``None`` if unknown).
        """
        return handle.detail.get("local_results_dir")

    def close(self) -> None:
        """No persistent resources are held (network clients are per-call)."""
        return None


def _as_posix(path: str) -> str:
    """Normalize a local path to forward slashes for Globus destination paths."""
    return path.replace("\\", "/")


__all__ = ["RemoteRunService"]
