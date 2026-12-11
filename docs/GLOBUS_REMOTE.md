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

# One-Click Remote Runs on Crux (Globus) — Beta User Guide

This guide is for **beta users** who want to run PRISMA batch jobs on the ALCF
Crux supercomputer directly from the desktop app — **without an ALCF account and
without ever touching a terminal, SSH, or `qsub`**.

You keep your data on your own machine. One click stages it to Crux, runs the
job on the maintainer's allocation, and brings the results back.

> **You do not need an ALCF/Crux account.** You only need a free Globus login and
> the Globus Connect Personal app. The compute runs under the maintainer's
> allocation; your Globus identity is used only to move your data and to *start*
> the run.

---

## Table of contents

1. [What one-click remote does](#what-one-click-remote-does)
2. [Prerequisites](#prerequisites)
3. [Step 1 — Install Globus Connect Personal](#step-1--install-globus-connect-personal-gcp)
4. [Step 2 — Paste your IDs into PRISMA Settings](#step-2--paste-your-ids-into-prisma-settings)
5. [Step 3 — First run: the consent chain](#step-3--first-run-the-consent-chain)
6. [Where your results land](#where-your-results-land)
7. [Important: the 10 MB / no-big-data rule](#important-the-10-mb--no-big-data-rule)
8. [Troubleshooting](#troubleshooting)

---

## What one-click remote does

When you pick **Remote (Crux)** on the Process tab and click **Run**, PRISMA
starts a **Globus Flow** — a hosted workflow that runs even if you close the app:

```
   Your PC                         Globus (cloud)                    Crux (ALCF)
 ┌──────────┐   1. Transfer in   ┌───────────────┐   2. submit    ┌──────────────┐
 │ images/  │ ─────────────────► │  PRISMA Flow  │ ─────────────► │  qsub (PBS)  │
 │ recipe   │                    │  (Transfer +  │   3. poll ◄──► │  MPI job     │
 │ (GCP)    │ ◄───────────────── │   Compute)    │   4. results   │  Processed/  │
 └──────────┘   5. Transfer out  └───────────────┘ ◄───────────── └──────────────┘
```

1. **Transfer in** — your image directory + recipe files are copied to a private
   *inbox* on Crux's `eagle` filesystem (named by a content hash of your data, so
   re-running the same dataset re-uses it and skips already-copied files).
2. **Submit** — the Flow submits the PBS job on Crux (returns in ~1 second).
3. **Poll** — the Flow waits and checks the job every few minutes. Long jobs are
   fine; nothing on your machine has to stay connected.
4. **Results** — when the job finishes, the Flow copies the processed output back
   to your machine.

The Process tab shows the live phase: *Staging → Submitting → Queued → Running →
Retrieving → Complete*.

---

## Prerequisites

- A **Globus account** (free): <https://app.globus.org> (log in with your
  institution, ORCID, Google, etc.).
- Your Globus identity must be **added to the PRISMA beta group** by the
  maintainer. Ask the maintainer to add you; membership is what authorizes you to
  start runs on their allocation.
- **PRISMA installed** with its normal dependencies (the `globus-sdk` client is
  bundled — you do **not** need `globus-compute-sdk`).
- Two values from the maintainer:
  - the **PRISMA Flow ID** (a UUID), and
  - confirmation you've been added to the beta group.

---

## Step 1 — Install Globus Connect Personal (GCP)

Globus Connect Personal turns a folder on your PC into a Globus **collection**
that the Flow can transfer to/from.

1. Download and install GCP: <https://www.globus.org/globus-connect-personal>
   (Windows/macOS/Linux).
2. Launch it and log in with the same Globus identity you'll use in PRISMA.
3. When it asks for a **Collection Name**, pick something like `MyLaptop`.
4. Make sure the folder that contains your **images and recipes is accessible**
   to the collection (GCP lets you configure accessible paths; by default your
   home directory is shared read/write). Results will be written back under your
   workspace, so that path must be writable.
5. Find your **Collection UUID**: in GCP go to *Preferences → (your collection)*,
   or look it up at <https://app.globus.org/collections> → your collection →
   *Overview*. Copy the UUID.

Keep GCP **running** during a run's transfer phases (it can be closed while the
PBS job is queued/running — the Flow is in the cloud — but it must be online when
data is moving in or out).

---

## Step 2 — Paste your IDs into PRISMA Settings

Open **PRISMA → Settings → Remote (Globus)** and fill in:

| Field | Value | Where it comes from |
|-------|-------|---------------------|
| **Globus Flow ID** | UUID | the maintainer |
| **Local collection UUID** | UUID | your GCP collection (Step 1) |
| **Remote home directory** | e.g. `/eagle/<project>/prisma` | the maintainer (often pre-baked) |

The allocation sliders (**nodes**, **workers/node**, **walltime**) have sensible
defaults; leave them unless the maintainer suggests otherwise. Out-of-range
values are automatically clamped to Crux's limits on the server side.

Everything else (the compute endpoint, the destination collection, the project
allocation) is usually **baked into the Flow** by the maintainer, so you don't
need to enter it.

---

## Step 3 — First run: the consent chain

The **first** time you start a remote run, Globus opens your browser to collect
consent. This is a one-time, per-scope approval; tokens are then cached under
`~/.prisma/globus` and refreshed automatically.

You will approve, in sequence:

1. **Log in / identity** — confirm which Globus identity PRISMA acts as.
2. **Transfer** — allow PRISMA to move files on your behalf between your GCP
   collection and the Crux `eagle` collection. (You may be asked to grant
   *data_access* on the collections.)
3. **Flows** — allow PRISMA to **start and monitor** the PRISMA Flow.

Approve each screen and return to PRISMA. Subsequent runs skip the browser unless
a new scope is ever required.

> If a run shows **"Paused — action required,"** Globus needs another consent (for
> example, the first time it touches a new collection). Re-open the run in
> <https://app.globus.org/runs>, approve, and it resumes.

---

## Where your results land

When the job completes, the Flow's final **Transfer out** step copies the remote
`Processed/` tree back to your machine, under:

```
<your workspace>/Processed/<DateStamp>/<Sample>/Zarr/<ParamsString>/
```

PRISMA reports the local results directory when the run finishes; open it with
the Data Analyzer as usual. Transfers use checksum sync, so re-running only moves
new/changed files.

---

## Important: the 10 MB / no-big-data rule

PRISMA deliberately moves **all bulk data (images, Zarr) with Globus Transfer**,
never through the compute path. Globus Compute (which submits/polls the PBS job)
caps both the request and the result at **10 MB** — it is used only for tiny
control messages (a recipe path, a job id, a status). You never have to think
about this, but it's why:

- there is a **Transfer** step at the start and end of every run, and
- your images are staged to Crux **once** and re-used by hash on later runs.

Do not attempt to embed images in a recipe or otherwise route large data through
the submit/poll steps — it will be rejected.

---

## Troubleshooting

| Symptom | Likely cause / fix |
|--------|--------------------|
| *"Remote run is not configured: missing Flow ID / local collection / remote home"* | Fill in all three fields in Settings → Remote (Globus). |
| Browser consent keeps re-appearing | You're approving with a different identity than your GCP collection uses — use the **same** Globus identity everywhere. |
| Run stuck at **Staging** | Globus Connect Personal isn't running or the source path isn't accessible to your collection. Start GCP; check the collection's accessible paths. |
| Run shows **Paused — action required** | Open the run at <https://app.globus.org/runs> and approve the pending consent. |
| *"You are not permitted to start this flow"* | Ask the maintainer to add your Globus identity to the **beta group**. |
| Job **Failed** quickly | Check the recipe's image/control/mask paths are correct **locally** before submitting; the remote paths are derived from them. |
| Results didn't come back | GCP must be online for the final transfer; ensure your workspace path is writable by the collection, then re-run the Flow's transfer-out from the Globus web app. |

For anything else, contact the PRISMA maintainer with your **run ID** (visible on
the Process tab and at <https://app.globus.org/runs>).
