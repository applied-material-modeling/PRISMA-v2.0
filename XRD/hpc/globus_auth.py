# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Globus Authentication — lazy, import-safe client factories
==========================================================
The single place PRISMA acquires authenticated Globus clients. Everything here
is **lazy**: neither ``globus_sdk`` nor ``globus_compute_sdk`` is imported at
module top, so this module (and every sibling ``globus_*`` module that calls it)
imports cleanly on a machine with no Globus packages and no credentials.

Auth model (the "shared, non-user" beta path)
---------------------------------------------
Beta users have Globus logins but NO ALCF account. They authenticate here as
*themselves* (a one-time browser OAuth, tokens cached under ``~/.prisma``). Their
identity is used only to (a) drive Globus **Transfer** from their local Globus
Connect Personal collection, and (b) **start** the deployed PRISMA Flow.

The Flow's Compute action then runs the run-starter's identity against a
**multi-user Globus Compute endpoint (MEP)** on Crux. The MEP's
``authentication_policy`` admits the beta Globus GROUP, its ``identity_mapping``
maps that group to the *maintainer's* Crux UID, and ``allowed_functions`` pins
exactly the two registered functions (``submit_pbs`` / ``check_pbs``). Net effect:
a beta user never needs an ALCF account; the PBS job runs under the maintainer's
allocation, and only the two vetted functions can ever execute. See
``scripts/deploy_globus.md``.

Because ``globus-compute-sdk`` is a maintainer-only dependency (the ``deploy``
extra — see ``pyproject.toml``), its import is guarded separately with a message
pointing at that extra.

Author(s): William Gonzalez
Version: 1.2.0
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------- #
# Registration + storage constants
# --------------------------------------------------------------------------- #

#: Native/public OAuth client the desktop app authenticates as. The maintainer
#: registers this once at https://app.globus.org/settings/developers and either
#: bakes the UUID here or supplies it via the ``PRISMA_GLOBUS_CLIENT_ID`` env var.
#: A native client holds no secret; consent is per-user in the browser.
DEFAULT_CLIENT_ID_ENV = "PRISMA_GLOBUS_CLIENT_ID"
PRISMA_CLIENT_ID = os.environ.get(DEFAULT_CLIENT_ID_ENV, "")

#: Where cached OAuth tokens live (isolated from the user's other Globus tools).
TOKEN_STORAGE_DIR = Path.home() / ".prisma" / "globus"
TOKEN_STORAGE_FILE = TOKEN_STORAGE_DIR / "tokens.json"

#: Human app name shown in Globus consent screens / token storage.
APP_NAME = "PRISMA"

_MISSING_SDK_MSG = (
    "globus-sdk is required for remote (Globus) runs but is not installed.\n"
    "Install the app dependencies (globus-sdk>=3.30 is listed in pyproject.toml):\n"
    "    pip install globus-sdk\n"
    "or reinstall PRISMA with its runtime dependencies."
)

_MISSING_COMPUTE_SDK_MSG = (
    "globus-compute-sdk is required to register/deploy the PRISMA compute "
    "functions, but it is a MAINTAINER-ONLY dependency and is not installed.\n"
    "Install the 'deploy' extra:\n"
    "    pip install 'prisma-xrd[deploy]'\n"
    "(It is deliberately excluded from the app runtime so it is never bundled "
    "into the frozen Windows build.)"
)


# --------------------------------------------------------------------------- #
# Guarded lazy imports (the ONLY place these packages are imported)
# --------------------------------------------------------------------------- #


def require_globus_sdk() -> Any:
    """Import and return ``globus_sdk`` or raise a clear :class:`ImportError`.

    Called lazily by every function that touches the Globus network so that
    importing PRISMA never requires Globus to be installed.
    """
    try:
        import globus_sdk
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(_MISSING_SDK_MSG) from exc
    return globus_sdk


def require_globus_compute_sdk() -> Any:
    """Import and return ``globus_compute_sdk`` or raise a clear :class:`ImportError`.

    Guarded separately from :func:`require_globus_sdk` because the Compute SDK is
    the maintainer-only ``deploy`` extra, not an app runtime dependency.
    """
    try:
        import globus_compute_sdk
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(_MISSING_COMPUTE_SDK_MSG) from exc
    return globus_compute_sdk


# --------------------------------------------------------------------------- #
# GlobusApp (token caching + consent) and client factories
# --------------------------------------------------------------------------- #


def _resolve_client_id(client_id: str | None) -> str:
    """Return an explicit client id, else the env/module default, else raise."""
    resolved = client_id or PRISMA_CLIENT_ID or os.environ.get(DEFAULT_CLIENT_ID_ENV, "")
    if not resolved:
        raise RuntimeError(
            "No Globus client id configured. Set the PRISMA_GLOBUS_CLIENT_ID "
            "environment variable (or bake PRISMA_CLIENT_ID in globus_auth.py) to "
            "the native app UUID registered by the maintainer."
        )
    return resolved


def build_user_app(client_id: str | None = None) -> Any:
    """Build a ``globus_sdk.UserApp`` with PRISMA's on-disk token storage.

    The ``UserApp`` (globus-sdk >= 3.30) owns the login/consent flow and caches
    tokens under ``~/.prisma/globus`` so the browser consent chain runs only on
    first use. Clients created via the ``get_*_client`` helpers below attach to
    this app, which auto-collects their required scopes and refreshes tokens.

    Network/consent happens lazily when a client first makes a call — merely
    building the app does not hit the network.
    """
    globus_sdk = require_globus_sdk()
    TOKEN_STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    token_storage = globus_sdk.tokenstorage.JSONTokenStorage(str(TOKEN_STORAGE_FILE))
    config = globus_sdk.GlobusAppConfig(token_storage=token_storage)
    return globus_sdk.UserApp(APP_NAME, client_id=_resolve_client_id(client_id), config=config)


def get_transfer_client(app: Any = None, client_id: str | None = None) -> Any:
    """Return a ``globus_sdk.TransferClient`` bound to a PRISMA :func:`build_user_app`."""
    globus_sdk = require_globus_sdk()
    app = app or build_user_app(client_id)
    return globus_sdk.TransferClient(app=app)


def get_flows_client(app: Any = None, client_id: str | None = None) -> Any:
    """Return a ``globus_sdk.FlowsClient`` (manage/deploy/inspect flows)."""
    globus_sdk = require_globus_sdk()
    app = app or build_user_app(client_id)
    return globus_sdk.FlowsClient(app=app)


def get_specific_flow_client(flow_id: str, app: Any = None, client_id: str | None = None) -> Any:
    """Return a ``globus_sdk.SpecificFlowClient`` for starting/inspecting one flow.

    A ``SpecificFlowClient`` carries the flow's *run* scope, which is what a beta
    user consents to when they first start the PRISMA Flow.
    """
    globus_sdk = require_globus_sdk()
    app = app or build_user_app(client_id)
    return globus_sdk.SpecificFlowClient(flow_id, app=app)


def get_compute_client() -> Any:
    """Return a ``globus_compute_sdk.Client`` (maintainer-only; needs ``deploy`` extra).

    Used by :func:`XRD.hpc.globus_compute.register_functions` to register the
    ``submit_pbs`` / ``check_pbs`` functions and obtain their UUIDs.
    """
    globus_compute_sdk = require_globus_compute_sdk()
    return globus_compute_sdk.Client()


def get_compute_executor(endpoint_id: str) -> Any:
    """Return a ``globus_compute_sdk.Executor`` bound to ``endpoint_id``.

    Used by the maintainer "direct" backend (:mod:`XRD.hpc.direct_run_service`) to
    run :func:`XRD.hpc.globus_compute.submit_pbs` / ``check_pbs`` directly on a
    single-user endpoint the maintainer owns — no Flow, no MEP, no identity gate.
    Maintainer-only: needs the ``deploy`` extra (globus-compute-sdk); the Executor
    manages its own Globus login (browser consent on first use).
    """
    globus_compute_sdk = require_globus_compute_sdk()
    return globus_compute_sdk.Executor(endpoint_id=endpoint_id)


__all__ = [
    "PRISMA_CLIENT_ID",
    "DEFAULT_CLIENT_ID_ENV",
    "TOKEN_STORAGE_DIR",
    "TOKEN_STORAGE_FILE",
    "APP_NAME",
    "require_globus_sdk",
    "require_globus_compute_sdk",
    "build_user_app",
    "get_transfer_client",
    "get_flows_client",
    "get_specific_flow_client",
    "get_compute_client",
    "get_compute_executor",
]
