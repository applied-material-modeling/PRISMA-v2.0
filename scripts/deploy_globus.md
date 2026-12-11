<!--
Copyright © 2026, UChicago Argonne, LLC
All Rights Reserved
Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
Version: 1.2
By: Argonne National Laboratory
Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
BSD Open Source License — see the LICENSE file in the project root for the
full license text and disclaimer.
-->

# PRISMA Remote (Globus) — Maintainer Deployment Runbook

Audience: **the maintainer** who owns the ALCF/Crux allocation and stands up the
one-click remote path for beta users. Beta users have Globus logins but **no ALCF
account**; their runs execute on **your** Crux allocation.

This runbook is **operational instructions only** — do not execute network/deploy
steps as part of code changes. Several steps **require ALCF/root** and must be
requested from ALCF (call them out below and in the [sign-off checklist](#alcf-sign-off-checklist)).

> **Install the maintainer tooling first:**
> ```
> pip install 'prisma-xrd[deploy]'   # adds globus-compute-sdk (NOT in the app runtime)
> pip install globus-sdk             # already an app dependency
> ```
> `globus-compute-sdk` is the maintainer-only `deploy` extra; it is deliberately
> excluded from the app so it is never bundled into the frozen Windows build.

---

## The authentication chain (read this first)

This is the crux of the design. A **single-user** Globus Compute endpoint only
ever accepts *its owner's* identity, which cannot work for shared beta users.
PRISMA therefore uses a **multi-user endpoint (MEP)** that identity-maps the beta
group to your Crux UID:

```
 Beta user (Globus login, NO ALCF acct)
        │  is a member of
        ▼
 ┌─────────────────────────┐   flow_starters = [ urn:globus:groups:id:<BETA_GROUP> ]
 │  Beta Globus GROUP      │ ───────────────────────────────────────────────┐
 └─────────────────────────┘                                                 │
        │ starts                                                             ▼
        ▼                                                        ┌───────────────────────┐
 ┌─────────────────────────┐   runs as the run-starter          │   PRISMA Globus Flow   │
 │  PRISMA Flow (Compute    │ ─────────────────────────────────►│  Transfer→Compute→...  │
 │  action = submit/check)  │                                    └───────────┬───────────┘
 └─────────────────────────┘                                                 │ Compute action
                                                                             ▼
 ┌──────────────────────────────────────────────────────────────────────────────────────┐
 │  Multi-User Endpoint (MEP) on a Crux login node  [ROOT install — ALCF provisions]      │
 │                                                                                        │
 │   authentication_policy : ADMIT identities in the beta Globus GROUP                    │
 │   identity_mapping       : MAP that group  ──►  the MAINTAINER's Crux UID              │
 │   allowed_functions      : PIN exactly [ submit_pbs_UUID , check_pbs_UUID ]            │
 └──────────────────────────────────────────────────────────────────────────────────────┘
                                                                             │ executes as maintainer UID
                                                                             ▼
                                                            qsub → PBS job on your allocation
```

Three independent gates must all pass for a function to run:

1. **`flow_starters`** on the Flow — only members of the beta group can *start* a
   run. (Set by `deploy_flow`, see [Step 6](#step-6--deploy-the-flow).)
2. **`authentication_policy`** on the MEP — the endpoint only *admits* identities
   in the beta group.
3. **`allowed_functions`** on the MEP — even an admitted identity can only invoke
   the two vetted, registered functions (`submit_pbs`, `check_pbs`) — never
   arbitrary code.

And **`identity_mapping`** is what makes the "no ALCF account" model work: the
admitted beta identity is mapped to *your* Crux UID, so PBS runs on your
allocation. The Flow's Compute action executes as the run-starter, whom the MEP
maps to the maintainer UID.

---

## Step 0 — Prerequisites

- You have an ALCF account, a Crux allocation (project `<PROJECT>`), and can
  `qsub` interactively today (PRISMA already runs via `scripts/submit_crux.sh`).
- You can `pip install` on a Crux **login node** (for the endpoint) and on your
  workstation (for the flow tooling).
- The PRISMA repo is checked out on Crux with rendered PBS scripts
  (`python scripts/generate_pbs_scripts.py --project <PROJECT> --email <you>`).

---

## Step 1 — Register the app / service client

Register the **native app** the desktop uses (beta users consent to it):

1. Go to <https://app.globus.org/settings/developers>.
2. *Register a thick client / native application* → name it `PRISMA Desktop`.
3. Copy the **Client UUID**. This is a **native (public) client** — no secret.
4. Distribute it to the app via the `PRISMA_GLOBUS_CLIENT_ID` environment variable
   (or bake it into `XRD/hpc/globus_auth.py::PRISMA_CLIENT_ID`).

*(Optional)* For unattended maintainer automation (deploy scripts), you may also
register a **confidential service client** and use client credentials; the beta
app path uses only the native client above.

---

## Step 2 — Create the beta Globus group

1. Go to <https://app.globus.org/groups> → *Create group* → `PRISMA Beta`.
2. Note the **Group UUID** → this is `<BETA_GROUP>`.
3. Add each beta user's Globus identity as a **member**.
4. You will reference it two ways:
   - as a **flow starter**: `urn:globus:groups:id:<BETA_GROUP>` (Step 6), and
   - in the MEP **authentication policy** (Step 3).

---

## Step 3 — Stand up the Multi-User Endpoint (MEP) on Crux  ⚠️ ROOT / ALCF

> **This step needs root and must be provisioned by ALCF.** A MEP with identity
> mapping installs system-level components and maps external identities to a local
> UID — you cannot self-install it as an unprivileged user. **Open a ticket with
> `support@alcf.anl.gov`** requesting a multi-user Globus Compute endpoint on a
> Crux login node, mapped to your UID, admitting your beta group. Provide the
> config below as the requested policy. Do **not** attempt the root install
> yourself.

Target MEP configuration (what to request / review with ALCF):

```yaml
# multi-user endpoint config (illustrative — ALCF owns the root install)
display_name: prisma-crux-mep
multi_user: true

# (1) ADMIT: only identities in the beta Globus group may use this endpoint
authentication_policy: <AUTH_POLICY_ID>   # a Globus Auth policy that requires
                                          # membership in urn:globus:groups:id:<BETA_GROUP>

# (2) MAP: admitted (beta) identities -> the maintainer's Crux UID
identity_mapping_config:
  mappings:
    - source: "urn:globus:groups:id:<BETA_GROUP>"
      match: group
      output: "<MAINTAINER_CRUX_USERNAME>"   # all beta runs execute as this UID

# (3) PIN: only the two registered PRISMA functions may ever run
allowed_functions:
  - <submit_pbs_UUID>     # filled in after Step 4
  - <check_pbs_UUID>

# user endpoint the mapped identity boots (PBS provider lives here)
user_config_template: |
  engine:
    type: GlobusComputeEngine
```

Notes:
- **`authentication_policy`** → the *admit* gate. Create/attach a Globus Auth
  authentication policy that requires beta-group membership.
- **`identity_mapping`** → the *become maintainer* gate (needs root to map to a
  local UID).
- **`allowed_functions`** → the *only these functions* gate; fill in after Step 4.
- Endpoint persistence on a login node has **no root for `enable-on-boot`** — plan
  for a tmux/keep-alive supervisor (see the feasibility notes).
- Confirm with ALCF that Crux is an acceptable host (ALCF's *hosted* Compute is
  Polaris/Sophia; Crux needs this self-/ALCF-provisioned MEP).

---

## Step 4 — Register the two compute functions

Run on any machine with the `deploy` extra + your Globus login. This registers the
function **bodies from `XRD/hpc/globus_compute.py`** and prints their UUIDs:

```bash
python -c "from XRD.hpc.globus_compute import register_functions; register_functions()"
```

Output:

```
Registered PRISMA Globus Compute functions:
  submit_pbs: <submit_pbs_UUID>
  check_pbs:  <check_pbs_UUID>
Add BOTH UUIDs to the MEP allowed_functions and the Flow SetConstants.
```

Then:
- put both UUIDs into the MEP **`allowed_functions`** (Step 3), and
- keep them for the Flow **`SetConstants`** (`submit_fn_id`, `check_fn_id`, Step 6).

`submit_pbs` reproduces `scripts/submit_crux.sh`'s `qsub` (argv list, `shell=False`)
and `check_pbs` parses `qstat -x -f`. Both are control-plane and return in ~1 s.

---

## Step 5 — Create the eagle guest collection (data path)  ⚠️ ALCF review

The Flow's Transfer steps read/write an **eagle guest collection** rooted at your
project space. Bulk data (images, Zarr) moves **only** through Transfer (Globus
Compute caps payload/result at 10 MB).

1. On the Crux transfer collection **`alcf#dtn_eagle`** (path `/eagle/<PROJECT>`),
   create a **guest collection** rooted at e.g. `/eagle/<PROJECT>/prisma`.
   - Other Crux DTN collections: `alcf#dtn_grand`, `alcf#dtn_home`.
2. Grant permissions:
   - **beta group → write** on the `inbox/` subtree (so staged inputs land there),
   - **service/maintainer → read/write** on the whole collection (so the job reads
     inputs and writes `Processed/`).
3. Note the **collection UUID** → `dest_collection_id` (Flow `SetConstants`).
4. **`remote_home`** = the collection's logical root that maps to
   `/eagle/<PROJECT>/prisma` (this is the `home` `submit_pbs` writes under, and the
   validator confines paths to the allowed root, default `/eagle`).

> Enabling **external identities** (your beta users) on an eagle guest collection
> is an ALCF data-policy question — include it in the sign-off checklist.

---

## Step 6 — Deploy the Flow

With the constants gathered, deploy the Flow. `deploy_flow` bakes the constants
into `SetConstants` and sets `flow_starters` to the beta **group URN** so any
beta-group member may start runs:

```python
from XRD.hpc.globus_flows import deploy_flow

config = {
    "endpoint_id":        "<MEP_endpoint_UUID>",
    "submit_fn_id":       "<submit_pbs_UUID>",
    "check_fn_id":        "<check_pbs_UUID>",
    "dest_collection":    "<eagle_guest_collection_UUID>",
    "remote_home_dir":    "/eagle/<PROJECT>/prisma",
    "project_allocation": "<PROJECT>",
    "beta_group":         "<BETA_GROUP>",   # -> flow_starters=[urn:globus:groups:id:<BETA_GROUP>]
}
flow_id = deploy_flow(config)
print("PRISMA Flow ID:", flow_id)
```

Distribute the printed **Flow ID** to beta users (they paste it into Settings; see
`docs/GLOBUS_REMOTE.md`).

The deployed state machine (from `XRD/hpc/globus_flows.py::FLOW_DEFINITION`):
`SetConstants → TransferIn → SubmitPbs → WaitForJob → CheckPbs → EvaluateStatus
(complete→TransferOut | failed→JobFailed | else→WaitForJob) → TransferOut → Done`.
The Wait/Choice loop polls every 300 s by default (`poll_interval_seconds`); raise
toward 600 s for 24 h jobs to keep the per-run state-transition count bounded.

---

## R0 — AUTH SPIKE (do this before wiring the full Flow)

**Goal:** prove the MEP accepts a *non-owner* beta identity and runs the function
as the **maintainer UID** — the single riskiest assumption in the design. Do this
with a trivial 1-state flow (or a direct Compute call as a beta identity) **before**
building out Transfer/PBS.

1. Register a throwaway probe function that just returns identity info:
   ```python
   def whoami():
       import getpass, os
       return {"user": getpass.getuser(), "uid": os.getuid(), "home": os.path.expanduser("~")}
   ```
   Register it and (temporarily) add its UUID to the MEP `allowed_functions`.
2. Build a **1-state Compute flow** (or use the Globus Compute SDK) and **start it
   as a beta-group identity that is NOT the endpoint owner and has no ALCF account.**
3. **Confirm:**
   - the endpoint **admits** the call (authentication_policy works),
   - the result shows **`user`/`uid` == the maintainer's Crux account**
     (identity_mapping works),
   - a function whose UUID is **not** in `allowed_functions` is **rejected**
     (allowed_functions works).
4. Only when all three hold, remove the probe from `allowed_functions` and proceed
   to the real functions + Flow.

If R0 fails, stop — the shared, non-account model is not yet in place; resolve with
ALCF before continuing.

---

## ALCF sign-off checklist

Confirm **in writing with ALCF** before going live with beta users:

- [ ] **AUP for non-account jobs under your allocation** — it is acceptable for
      beta users *without ALCF accounts* to trigger PBS jobs that run under **your**
      allocation/UID via identity mapping. (You are accountable for their usage.)
- [ ] **MEP hosting on Crux** — ALCF will provision/permit a multi-user Globus
      Compute endpoint on a Crux login node with identity mapping to your UID
      (root install; `authentication_policy` admitting the beta group;
      `allowed_functions` pinned to `submit_pbs`/`check_pbs`).
- [ ] **External identities on the eagle guest collection** — beta users' external
      Globus identities may be granted (scoped) write to `inbox/` and the service
      read/write on `/eagle/<PROJECT>/prisma`.
- [ ] **Endpoint persistence** — an agreed keep-alive approach on the login node
      (no root for `enable-on-boot`).
- [ ] **R0 AUTH SPIKE passed** — endpoint admits a non-owner beta identity, maps it
      to the maintainer UID, and rejects non-allow-listed functions.

---

## Security recap (why this is safe)

- **No arbitrary code:** `allowed_functions` pins execution to two reviewed
  functions; `submit_pbs` builds an **argv list** with `shell=False`, sanitizes the
  recipe filename (no separators/`..`), whitelists `dispatch`/`output` before they
  enter the `qsub -v` list, and confines `home`/`output` under the allowed remote
  root. Allocation knobs are clamped to Crux limits.
- **No account sprawl:** identity mapping means one maintainer UID, not N ALCF
  accounts.
- **No big data on the control plane:** images/Zarr move via Transfer only; Compute
  stays under the 10 MB cap.
- **Least privilege to start:** `flow_starters` limits who can even begin a run to
  the beta group.
