#!/usr/bin/env bash
# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.
#
# Stand up a SINGLE-USER Globus Compute endpoint on a Crux login node — the
# maintainer-first "direct" remote path (no MEP, no ALCF root). Run this ON a
# Crux login node, inside your PRISMA env. It installs + configures the endpoint;
# because the first `start` needs an interactive Globus login and the endpoint
# must stay running, it prints the exact tmux/start/UUID steps rather than
# starting the long-running daemon for you.
#
# Usage:  bash scripts/crux_globus_endpoint_setup.sh [endpoint_name]
set -euo pipefail

ENDPOINT_NAME="${1:-prisma}"
ENV_DIR="${XRD_ENV:-$HOME/xrd_env}"

echo "==> PRISMA Globus Compute endpoint setup (single-user, direct path)"
echo "    endpoint name : $ENDPOINT_NAME"
echo "    python env    : $ENV_DIR"

# 1) Activate the PRISMA env. The endpoint must run in an env where PRISMA is
#    importable, so that submit_pbs/check_pbs resolve their module-level helpers
#    when Globus Compute executes them.
if [ ! -f "$ENV_DIR/bin/activate" ]; then
  echo "ERROR: $ENV_DIR not found. Run scripts/crux_setup.sh first (it builds ~/xrd_env with PRISMA)." >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$ENV_DIR/bin/activate"

# 2) Verify PRISMA import + qsub availability on this host.
python -c "import XRD.hpc.globus_compute" || {
  echo "ERROR: PRISMA is not importable in $ENV_DIR. Install it (pip install -e .) so the" >&2
  echo "       endpoint can resolve submit_pbs's helpers when it runs registered functions." >&2
  exit 1
}
if ! command -v qsub >/dev/null 2>&1; then
  echo "WARNING: qsub is not on PATH here — submit_pbs needs a login node with PBS."
fi

# 3) Install the endpoint agent + maintainer SDK.
echo "==> Installing globus-compute-endpoint + globus-compute-sdk ..."
pip install --quiet --upgrade globus-compute-endpoint globus-compute-sdk

# 4) ALCF proxy (login nodes reach Globus services via the site proxy).
export HTTPS_PROXY="${HTTPS_PROXY:-http://proxy.alcf.anl.gov:3128}"
export HTTP_PROXY="${HTTP_PROXY:-http://proxy.alcf.anl.gov:3128}"
export https_proxy="${https_proxy:-$HTTPS_PROXY}"
export http_proxy="${http_proxy:-$HTTP_PROXY}"

# 5) Configure the endpoint (idempotent). The default engine runs tasks on THIS
#    login node, where the registered function calls qsub directly — exactly what
#    submit_pbs needs. No PBSProProvider is required for the trigger model.
if [ ! -d "$HOME/.globus_compute/$ENDPOINT_NAME" ]; then
  echo "==> Configuring endpoint '$ENDPOINT_NAME' ..."
  globus-compute-endpoint configure "$ENDPOINT_NAME"
else
  echo "==> Endpoint '$ENDPOINT_NAME' already configured."
fi

LOGIN_HOST="$(hostname)"
cat <<EOF

============================================================================
NEXT STEPS  (first start is interactive — one-time Globus login)
============================================================================
Keep the endpoint running inside tmux (login nodes kill detached processes on
logout, and there is no root for boot-persistence):

  tmux new -s prisma-gce
  source "$ENV_DIR/bin/activate"
  export HTTPS_PROXY=$HTTPS_PROXY HTTP_PROXY=$HTTP_PROXY https_proxy=$HTTPS_PROXY http_proxy=$HTTP_PROXY
  globus-compute-endpoint start $ENDPOINT_NAME     # complete the login it prints
  # detach: Ctrl-b then d      reattach later: tmux attach -t prisma-gce

Get the endpoint UUID (paste into PRISMA → Settings → Remote/Globus → Direct):

  globus-compute-endpoint list

IMPORTANT: this endpoint runs on '$LOGIN_HOST'. Crux login DNS is round-robin, so
if you reconnect and don't land on '$LOGIN_HOST', reattach via:  ssh $LOGIN_HOST

Then, from your workstation (needs 'prisma-xrd[deploy]'):

  python scripts/globus_smoke.py --endpoint <ENDPOINT_UUID>
  python scripts/globus_smoke.py --endpoint <ENDPOINT_UUID> \\
      --recipe <local_recipe.json> --home /eagle/<project>/prisma
============================================================================
EOF
