#!/usr/bin/env python3
# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""Generate site-specific PBS submission scripts from templates.

Run once per site after cloning, supplying your ALCF allocation name and
contact email. Re-run with --force to regenerate after editing templates
or changing site values.

    python scripts/generate_pbs_scripts.py --project MY_PROJECT --email me@example.com

Renders:
- scripts/submit_crux_debug.pbs
- scripts/submit_crux_integration.pbs
- scripts/submit_crux_production.pbs

Generated `.pbs` files are gitignored so each site keeps its own values and
nothing personal is committed. Templates live under `scripts/templates/`.

Substitution uses `<<PLACEHOLDER>>` sentinels rather than Python `.format()`
because PBS scripts contain `${VAR}` bash syntax that would otherwise need
extensive brace-escaping. Placeholders:
- <<PROJECT_ALLOCATION>>  -> --project value
- <<CONTACT_EMAIL>>       -> --email value
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = REPO_ROOT / "scripts" / "templates"

CRUX_TEMPLATES = [
    ("submit_crux_debug.pbs.template", "scripts/submit_crux_debug.pbs"),
    ("submit_crux_integration.pbs.template", "scripts/submit_crux_integration.pbs"),
    ("submit_crux_production.pbs.template", "scripts/submit_crux_production.pbs"),
]

PLACEHOLDER_PATTERN = re.compile(r"<<[A-Z_]+>>")


def render(template_text: str, project: str, email: str) -> str:
    return template_text.replace("<<PROJECT_ALLOCATION>>", project).replace(
        "<<CONTACT_EMAIL>>", email
    )


def validate(rendered: str, output_name: str) -> list[str]:
    """Return a list of leftover placeholders, or [] if clean."""
    return sorted(set(PLACEHOLDER_PATTERN.findall(rendered)))


def render_one(
    template_relpath: str, output_relpath: str, project: str, email: str, force: bool
) -> int:
    template_path = TEMPLATES_DIR / template_relpath
    output_path = REPO_ROOT / output_relpath

    if not template_path.exists():
        print(f"ERROR: template missing: {template_path}", file=sys.stderr)
        return 2

    if output_path.exists() and not force:
        print(f"{output_path} already exists. Re-run with --force to overwrite.")
        return 1

    rendered = render(template_path.read_text(encoding="utf-8"), project, email)

    leftover = validate(rendered, output_path.name)
    if leftover:
        print(
            f"ERROR: rendered {output_path.name} still contains placeholders: {leftover}",
            file=sys.stderr,
        )
        return 3

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8")
    print(f"Wrote {output_path.relative_to(REPO_ROOT)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--project",
        required=True,
        help="ALCF project allocation name (e.g. MY_PROJECT). Replaces <<PROJECT_ALLOCATION>>.",
    )
    parser.add_argument(
        "--email",
        required=True,
        help="Contact email for job notifications. Replaces <<CONTACT_EMAIL>>.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing rendered .pbs files without prompting.",
    )
    args = parser.parse_args()

    targets = list(CRUX_TEMPLATES)

    rc = 0
    for template_relpath, output_relpath in targets:
        result = render_one(template_relpath, output_relpath, args.project, args.email, args.force)
        if result != 0:
            rc = result

    if rc == 0:
        print()
        print(f"Done. Rendered {len(targets)} script(s) for project={args.project!r}.")
        print("Generated .pbs files are gitignored. Edit templates under scripts/templates/")
        print("and re-run with --force to regenerate.")
    return rc


if __name__ == "__main__":
    sys.exit(main())
