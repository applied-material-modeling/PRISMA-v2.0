# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Globus Flows — the one-click Transfer -> Compute -> Wait -> Transfer definition
==============================================================================
``FLOW_DEFINITION`` / ``INPUT_SCHEMA`` are pure dicts describing the PRISMA Flow;
``deploy_flow`` / ``run_flow`` / ``poll`` / ``cancel`` are the client operations
(all Globus network access is lazy + guarded via :mod:`XRD.hpc.globus_auth`, so
this module imports with no Globus package present).

The Flow (state machine)
------------------------
1. ``SetConstants`` (Pass)   — inject deploy-time constants (endpoint id, the two
   compute function ids, eagle guest-collection id, remote home, allocation).
2. ``TransferIn`` (Action)   — stage local images/recipe files into the remote
   inbox (Globus Transfer; ``sync_level`` decides per-file skips).
3. ``SubmitPbs`` (Action)    — Globus Compute ``submit_pbs`` (returns in ~1 s).
4. ``WaitForJob`` (Wait)     — sleep ``poll_interval_seconds`` (default 300 s).
5. ``CheckPbs`` (Action)     — Globus Compute ``check_pbs`` (returns in ~1 s).
6. ``EvaluateStatus`` (Choice) — complete -> ``TransferOut``; failed -> ``JobFailed``;
   otherwise loop back to ``WaitForJob``.
7. ``TransferOut`` (Action)  — bring results back to the user's local collection.

The PBS job may run for hours, so we NEVER block a Compute function on ``qstat``;
the Flow's Wait/Choice loop does the waiting. At the default 300 s interval a 24 h
job costs ~288 iterations (~3 transitions each). Raise ``poll_interval_seconds``
toward 600 s for long jobs to stay well under the Flows per-run transition cap.

Author(s): William Gonzalez
Version: 1.2.0
"""

from __future__ import annotations

import copy
from typing import Any, cast

from XRD.hpc.run_service import RunPhase, RunState, RunStatus

# Action-provider URLs (the canonical Globus-hosted providers).
TRANSFER_ACTION_URL = "https://actions.globus.org/transfer/transfer"
COMPUTE_ACTION_URL = "https://compute.actions.globus.org"

#: Default poll cadence for the Wait/Choice loop (seconds). 300-600 s keeps the
#: total state-transition count for a 24 h PBS job comfortably bounded.
DEFAULT_POLL_INTERVAL_SECONDS = 300

# --------------------------------------------------------------------------- #
# Flow definition (template). ``SetConstants.Parameters`` are filled at deploy
# time by :func:`build_flow_definition`. Keys suffixed with ``.=`` are Globus
# Flows JSONPath/expression references resolved at run time.
# --------------------------------------------------------------------------- #

FLOW_DEFINITION: dict[str, Any] = {
    "Comment": "PRISMA one-click remote run: Transfer in -> submit PBS -> poll -> Transfer out.",
    "StartAt": "SetConstants",
    "States": {
        # S0 — deploy-time constants (overwritten by build_flow_definition()).
        "SetConstants": {
            "Type": "Pass",
            "Comment": "Deployment constants baked in by deploy_flow().",
            "Parameters": {
                "endpoint_id": "<FILLED_AT_DEPLOY>",
                "submit_fn_id": "<FILLED_AT_DEPLOY>",
                "check_fn_id": "<FILLED_AT_DEPLOY>",
                "dest_collection_id": "<FILLED_AT_DEPLOY>",
                "remote_home": "<FILLED_AT_DEPLOY>",
                "project_allocation": "<FILLED_AT_DEPLOY>",
            },
            "ResultPath": "$.const",
            "Next": "TransferIn",
        },
        # S1 — stage inputs into the remote inbox.
        "TransferIn": {
            "Type": "Action",
            "ActionUrl": TRANSFER_ACTION_URL,
            "WaitTime": 86400,
            "Parameters": {
                "source_endpoint.=": "$.input.source_collection",
                "destination_endpoint.=": "$.const.dest_collection_id",
                "transfer_items.=": "$.input.transfer_items",
                "sync_level.=": "$.input.sync_level",
                "verify_checksum": True,
            },
            "ResultPath": "$.TransferIn",
            "Next": "SubmitPbs",
        },
        # S2 — submit the PBS job (control-plane, ~1 s).
        "SubmitPbs": {
            "Type": "Action",
            "ActionUrl": COMPUTE_ACTION_URL,
            "Parameters": {
                "endpoint.=": "$.const.endpoint_id",
                "function.=": "$.const.submit_fn_id",
                "kwargs": {
                    "recipe_str.=": "$.input.recipe",
                    "home.=": "$.const.remote_home",
                    "num_nodes.=": "$.input.num_nodes",
                    "workers_per_node.=": "$.input.workers_per_node",
                    "walltime_hours.=": "$.input.walltime_hours",
                    "dispatch.=": "$.input.dispatch",
                    "sequence.=": "$.input.sequence",
                    "output.=": "$.input.output",
                    "recipe_name.=": "$.input.recipe_name",
                },
            },
            "ResultPath": "$.SubmitPbs",
            "Next": "WaitForJob",
        },
        # S3 — wait between polls (never block a Compute function on qstat).
        "WaitForJob": {
            "Type": "Wait",
            "Seconds.=": "$.input.poll_interval_seconds",
            "Next": "CheckPbs",
        },
        # S4 — poll job state (control-plane, ~1 s).
        "CheckPbs": {
            "Type": "Action",
            "ActionUrl": COMPUTE_ACTION_URL,
            "Parameters": {
                "endpoint.=": "$.const.endpoint_id",
                "function.=": "$.const.check_fn_id",
                "kwargs": {
                    "job_id.=": "$.SubmitPbs.details.result[0].job_id",
                },
            },
            "ResultPath": "$.CheckPbs",
            "Next": "EvaluateStatus",
        },
        # S5 — branch on the polled status.
        "EvaluateStatus": {
            "Type": "Choice",
            "Choices": [
                {
                    "Variable": "$.CheckPbs.details.result[0].status",
                    "StringEquals": "complete",
                    "Next": "TransferOut",
                },
                {
                    "Variable": "$.CheckPbs.details.result[0].status",
                    "StringEquals": "failed",
                    "Next": "JobFailed",
                },
            ],
            "Default": "WaitForJob",
        },
        # S6 — bring results back to the user's local collection.
        "TransferOut": {
            "Type": "Action",
            "ActionUrl": TRANSFER_ACTION_URL,
            "WaitTime": 86400,
            "Parameters": {
                "source_endpoint.=": "$.const.dest_collection_id",
                "destination_endpoint.=": "$.input.source_collection",
                "transfer_items.=": "$.input.result_transfer_items",
                "sync_level.=": "$.input.sync_level",
                "verify_checksum": True,
            },
            "ResultPath": "$.TransferOut",
            "Next": "Done",
        },
        "Done": {
            "Type": "Pass",
            "End": True,
        },
        "JobFailed": {
            "Type": "Fail",
            "Error": "PbsJobFailed",
            "Cause": "The PBS job reported a failed status (see CheckPbs result).",
        },
    },
}

# JSON Schema for the run input the app supplies to run_flow().
INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "source_collection",
        "transfer_items",
        "result_transfer_items",
        "recipe",
        "recipe_name",
        "num_nodes",
        "workers_per_node",
        "walltime_hours",
    ],
    "properties": {
        "source_collection": {
            "type": "string",
            "description": "User's Globus Connect Personal collection UUID (data source + result sink).",
        },
        "transfer_items": {
            "type": "array",
            "description": "Local -> remote-inbox items for TransferIn.",
            "items": {
                "type": "object",
                "required": ["source_path", "destination_path", "recursive"],
                "properties": {
                    "source_path": {"type": "string"},
                    "destination_path": {"type": "string"},
                    "recursive": {"type": "boolean"},
                },
            },
        },
        "result_transfer_items": {
            "type": "array",
            "description": "Remote-results -> local items for TransferOut.",
            "items": {
                "type": "object",
                "required": ["source_path", "destination_path", "recursive"],
                "properties": {
                    "source_path": {"type": "string"},
                    "destination_path": {"type": "string"},
                    "recursive": {"type": "boolean"},
                },
            },
        },
        "recipe": {"type": "string", "description": "Path-rewritten recipe as a JSON string."},
        "recipe_name": {
            "type": "string",
            "description": "Bare recipe filename (sanitized on endpoint).",
        },
        "num_nodes": {"type": "integer", "minimum": 1, "maximum": 184},
        "workers_per_node": {"type": "integer", "minimum": 1, "maximum": 128},
        "walltime_hours": {"type": "integer", "minimum": 1, "maximum": 24},
        "dispatch": {"type": "string", "enum": ["auto", "frame", "azimuthal"], "default": "auto"},
        "sequence": {"type": "boolean", "default": False},
        "output": {"type": "string", "enum": ["zarr", "intensity", "full"], "default": "zarr"},
        "sync_level": {"type": "integer", "minimum": 0, "maximum": 3, "default": 3},
        "poll_interval_seconds": {
            "type": "integer",
            "minimum": 60,
            "maximum": 3600,
            "default": DEFAULT_POLL_INTERVAL_SECONDS,
        },
    },
    "additionalProperties": True,
}


# --------------------------------------------------------------------------- #
# Config access (accepts a ConfigManager OR a plain settings dict)
# --------------------------------------------------------------------------- #


def _settings(config: Any) -> dict:
    """Return the remote settings dict from a ConfigManager or a plain dict."""
    if config is None:
        return {}
    if hasattr(config, "get_remote_settings"):
        return cast(dict, config.get_remote_settings())
    if isinstance(config, dict):
        return config
    raise TypeError(f"Unsupported config type: {type(config)!r}")


def _get(config: Any, key: str, default: Any = None) -> Any:
    """Fetch ``key`` from a ConfigManager (.get) or a plain dict."""
    if isinstance(config, dict):
        return config.get(key, default)
    if hasattr(config, "get"):
        return config.get(key, default)
    return default


# --------------------------------------------------------------------------- #
# Deploy-time helpers
# --------------------------------------------------------------------------- #


def build_flow_definition(constants: dict) -> dict:
    """Return a deep copy of :data:`FLOW_DEFINITION` with ``SetConstants`` filled.

    Args:
        constants: ``{endpoint_id, submit_fn_id, check_fn_id, dest_collection_id,
            remote_home, project_allocation}`` (missing keys become ``""``).

    Returns:
        A ready-to-deploy flow definition dict.
    """
    definition = copy.deepcopy(FLOW_DEFINITION)
    params = definition["States"]["SetConstants"]["Parameters"]
    for key in (
        "endpoint_id",
        "submit_fn_id",
        "check_fn_id",
        "dest_collection_id",
        "remote_home",
        "project_allocation",
    ):
        params[key] = constants.get(key, "")
    return definition


def deploy_flow(config: Any) -> str:
    """Create (deploy) the PRISMA Flow and return its ``flow_id`` (MAINTAINER-ONLY).

    Bakes the deploy constants into the definition, then calls
    ``FlowsClient.create_flow`` with ``flow_starters`` set to the beta Globus
    GROUP URN so any beta-group member can START the flow (they still authenticate
    as themselves; the MEP maps them to the maintainer UID for the Compute steps).

    ``config`` must expose (dict keys or ConfigManager values):
    ``endpoint_id``, ``submit_fn_id``, ``check_fn_id``, ``dest_collection``,
    ``remote_home_dir``, ``project_allocation``, ``beta_group``.

    Returns:
        The new flow's UUID.
    """
    from XRD.hpc.globus_auth import get_flows_client

    settings = _settings(config)
    constants = {
        "endpoint_id": settings.get("endpoint_id") or _get(config, "endpoint_id", ""),
        "submit_fn_id": _get(config, "submit_fn_id", ""),
        "check_fn_id": _get(config, "check_fn_id", ""),
        "dest_collection_id": settings.get("dest_collection")
        or _get(config, "dest_collection", ""),
        "remote_home": settings.get("remote_home_dir") or _get(config, "remote_home_dir", ""),
        "project_allocation": settings.get("project_allocation")
        or _get(config, "project_allocation", ""),
    }
    definition = build_flow_definition(constants)

    beta_group = _get(config, "beta_group", "") or settings.get("beta_group", "")
    if not beta_group:
        raise RuntimeError(
            "deploy_flow requires a beta Globus GROUP id ('beta_group') to set as "
            "the flow's flow_starters (who may start runs)."
        )
    group_urn = (
        beta_group if str(beta_group).startswith("urn:") else f"urn:globus:groups:id:{beta_group}"
    )

    flows_client = get_flows_client()
    response = flows_client.create_flow(
        title="PRISMA Remote Run",
        definition=definition,
        input_schema=INPUT_SCHEMA,
        subtitle="One-click Crux run: Transfer in -> submit PBS -> poll -> Transfer out.",
        flow_starters=[group_urn],
    )
    return cast(str, response["id"])


# --------------------------------------------------------------------------- #
# Run-time client operations
# --------------------------------------------------------------------------- #


def run_flow(spec_body: dict, config: Any) -> str:
    """Start a run of the deployed Flow with ``spec_body`` as input; return ``run_id``.

    Args:
        spec_body: The run input matching :data:`INPUT_SCHEMA`.
        config: ConfigManager or settings dict (must yield ``flow_id``).

    Raises:
        RuntimeError: if no ``flow_id`` is configured.
    """
    from XRD.hpc.globus_auth import get_specific_flow_client

    settings = _settings(config)
    flow_id = settings.get("flow_id") or _get(config, "flow_id")
    if not flow_id:
        raise RuntimeError(
            "No Globus Flow ID configured. Paste the deployed PRISMA Flow ID into "
            "PRISMA Settings before starting a remote run."
        )

    flow_client = get_specific_flow_client(flow_id)
    response = flow_client.run_flow(body=spec_body, label="PRISMA remote run")
    return cast(str, response["run_id"])


def _current_state_name(run_data: dict) -> str | None:
    """Best-effort extraction of the current/last flow state name from a run."""
    details = run_data.get("details") or {}
    if isinstance(details, dict):
        if details.get("state_name"):
            return cast(str, details["state_name"])
        nested = details.get("details")
        if isinstance(nested, dict) and nested.get("state_name"):
            return cast(str, nested["state_name"])
    return run_data.get("state_name")


# Flow state name -> PRISMA RunPhase (informational progress display).
_STATE_PHASE = {
    "SetConstants": RunPhase.STARTING,
    "TransferIn": RunPhase.TRANSFER_IN,
    "SubmitPbs": RunPhase.SUBMIT,
    "WaitForJob": RunPhase.PBS_RUNNING,
    "CheckPbs": RunPhase.PBS_RUNNING,
    "EvaluateStatus": RunPhase.PBS_RUNNING,
    "TransferOut": RunPhase.TRANSFER_OUT,
    "Done": RunPhase.DONE,
    "JobFailed": RunPhase.DONE,
}


def poll(run_id: str, config: Any) -> RunStatus:
    """Fetch the run and map its Flows status to a :class:`RunStatus` snapshot.

    Mapping: ``SUCCEEDED`` -> SUCCEEDED/done, ``FAILED`` -> FAILED, ``ACTIVE``/
    ``INACTIVE`` -> RUNNING with a phase derived from the current state name.
    """
    from XRD.hpc.globus_auth import get_flows_client

    flows_client = get_flows_client()
    run_data = dict(flows_client.get_run(run_id))

    flow_status = run_data.get("status")
    state_name = _current_state_name(run_data)
    phase = _STATE_PHASE.get(state_name or "", RunPhase.STARTING)

    if flow_status == "SUCCEEDED":
        return RunStatus(
            state=RunState.SUCCEEDED,
            phase=RunPhase.DONE,
            progress=1.0,
            message="Remote run complete.",
            detail=run_data,
        )
    if flow_status == "FAILED":
        return RunStatus(
            state=RunState.FAILED,
            phase=phase,
            message=str(run_data.get("display_status") or "Flow failed."),
            detail=run_data,
        )

    # ACTIVE / INACTIVE (paused, e.g. awaiting consent) -> still running.
    message = "Paused — action required." if flow_status == "INACTIVE" else "Running…"
    return RunStatus(
        state=RunState.RUNNING,
        phase=phase,
        message=message,
        detail=run_data,
    )


def cancel(run_id: str, config: Any) -> None:
    """Best-effort cancel of a running flow (idempotent)."""
    from XRD.hpc.globus_auth import get_flows_client

    flows_client = get_flows_client()
    flows_client.cancel_run(run_id)


__all__ = [
    "TRANSFER_ACTION_URL",
    "COMPUTE_ACTION_URL",
    "DEFAULT_POLL_INTERVAL_SECONDS",
    "FLOW_DEFINITION",
    "INPUT_SCHEMA",
    "build_flow_definition",
    "deploy_flow",
    "run_flow",
    "poll",
    "cancel",
]
