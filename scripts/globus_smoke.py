#!/usr/bin/env python3
# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
PRISMA Globus Compute smoke test (maintainer tool)
==================================================
Proves that a Crux single-user Globus Compute endpoint you own is reachable,
executes functions **on Crux as you**, and can drive PBS via ``submit_pbs`` /
``check_pbs`` — i.e. "actually having Crux endpoint usage". Optionally exercises a
direct Globus Transfer.

Requires the maintainer ``deploy`` extra (``pip install 'prisma-xrd[deploy]'`` →
globus-compute-sdk) and a Globus login (browser/device consent on first use).

Examples
--------
    # 1) Connectivity + identity probe (always safe):
    python scripts/globus_smoke.py --endpoint <ENDPOINT_UUID>

    # 2) Real qsub via the endpoint (recipe paths must already be valid on Crux):
    python scripts/globus_smoke.py --endpoint <UUID> \
        --recipe /path/to/recipe.json --home /eagle/<project>/prisma \
        --nodes 1 --workers-per-node 1 --walltime 1

    # 3) Direct Globus Transfer check:
    python scripts/globus_smoke.py --endpoint <UUID> --transfer \
        --src-collection <LOCAL_GCP_UUID> --dst-collection <CRUX_DTN_UUID> \
        --src-path /data/imgs --dst-path /eagle/<project>/prisma/inbox/test --recursive
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Allow `python scripts/globus_smoke.py` from the repo root (put repo on sys.path).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _probe(endpoint: str) -> dict:
    from XRD.hpc import globus_compute
    from XRD.hpc.globus_auth import get_compute_executor

    print(f"[1] Probe endpoint {endpoint} …")
    with get_compute_executor(endpoint) as gce:
        info = gce.submit(globus_compute.probe).result(timeout=180)
    print(f"    runs as : {info.get('user')} (uid {info.get('uid')})")
    print(f"    host    : {info.get('hostname')}")
    print(f"    cwd     : {info.get('cwd')}")
    print(
        f"    qsub    : {'FOUND' if info.get('has_qsub') else 'NOT FOUND (submit_pbs will fail here)'}"
    )
    return info


def _submit_and_poll(args: argparse.Namespace) -> None:
    from XRD.hpc import globus_compute
    from XRD.hpc.globus_auth import get_compute_executor

    recipe = json.loads(Path(args.recipe).read_text(encoding="utf-8"))
    recipe_name = Path(args.recipe).name
    print(f"[2] submit_pbs from {recipe_name} (home={args.home}) …")
    with get_compute_executor(args.endpoint) as gce:
        res = gce.submit(
            globus_compute.submit_pbs,
            json.dumps(recipe),
            args.home,
            args.nodes,
            args.workers_per_node,
            args.walltime,
            dispatch=args.dispatch,
            output=args.output,
            recipe_name=recipe_name,
        ).result(timeout=600)
        print(f"    returncode: {res.get('returncode')}")
        print(f"    job_id    : {res.get('job_id')}")
        if res.get("stderr"):
            print(f"    stderr    : {res.get('stderr')}")
        job_id = res.get("job_id")
        if res.get("returncode") != 0 or not job_id:
            print("    submit_pbs failed; not polling.")
            return

        print(f"[3] poll check_pbs({job_id}) every {args.poll}s (max {args.max_polls}) …")
        for i in range(args.max_polls):
            chk = gce.submit(globus_compute.check_pbs, job_id).result(timeout=180)
            print(
                f"    [{i}] status={chk.get('status')} "
                f"state={chk.get('job_state')} exit={chk.get('exit_status')}"
            )
            if chk.get("status") in ("complete", "failed"):
                break
            time.sleep(args.poll)


def _transfer(args: argparse.Namespace) -> None:
    from XRD.hpc import globus_transfer

    print("[T] submit_transfer …")
    task = globus_transfer.submit_transfer(
        args.src_collection,
        args.dst_collection,
        [
            {
                "source_path": args.src_path,
                "destination_path": args.dst_path,
                "recursive": args.recursive,
            }
        ],
        label="PRISMA smoke",
    )
    print(f"    task_id: {task}")
    res = globus_transfer.wait_transfer(task)
    print(f"    status : {res.get('status')} ({res.get('nice_status')})")


def main() -> None:
    parser = argparse.ArgumentParser(description="PRISMA Globus Compute smoke test (maintainer).")
    parser.add_argument("--endpoint", required=True, help="Globus Compute endpoint UUID")
    parser.add_argument("--recipe", help="Local recipe JSON (paths must already be valid on Crux)")
    parser.add_argument("--home", help="Remote workspace root on Crux (required with --recipe)")
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--workers-per-node", type=int, default=1)
    parser.add_argument("--walltime", type=int, default=1, help="walltime hours")
    parser.add_argument("--dispatch", default="auto", choices=["auto", "frame", "azimuthal"])
    parser.add_argument("--output", default="zarr", choices=["zarr", "intensity", "full"])
    parser.add_argument("--poll", type=int, default=30, help="check_pbs poll seconds")
    parser.add_argument("--max-polls", type=int, default=40)
    parser.add_argument(
        "--transfer", action="store_true", help="also test a direct Globus Transfer"
    )
    parser.add_argument("--src-collection")
    parser.add_argument("--dst-collection")
    parser.add_argument("--src-path")
    parser.add_argument("--dst-path")
    parser.add_argument("--recursive", action="store_true")
    args = parser.parse_args()

    if args.recipe and not args.home:
        parser.error("--home is required with --recipe")
    if args.transfer:
        for req in ("src_collection", "dst_collection", "src_path", "dst_path"):
            if not getattr(args, req):
                parser.error(f"--{req.replace('_', '-')} is required with --transfer")

    try:
        _probe(args.endpoint)
        if args.recipe:
            _submit_and_poll(args)
        if args.transfer:
            _transfer(args)
    except ImportError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        print("Install the maintainer tooling:  pip install 'prisma-xrd[deploy]'", file=sys.stderr)
        raise SystemExit(2) from exc

    print("\nSmoke test complete.")


if __name__ == "__main__":
    main()
