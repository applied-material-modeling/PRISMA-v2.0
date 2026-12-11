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
Idempotent license-header injector for PRISMA.

Walks the repository, prunes generated / vendored / cache directories, and
prepends the short BSD copyright notice to every targeted source, doc, and
config file. Shebang lines are preserved as line 1, the header following
immediately after. A file is skipped if it already contains the sentinel
string ``UChicago Argonne`` near its top, so the script is safe to re-run.

Usage:
    python scripts/dev/add_license_headers.py            # apply headers
    python scripts/dev/add_license_headers.py --dry-run  # report only
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Repo root is two levels up from scripts/dev/.
REPO_ROOT = Path(__file__).resolve().parents[2]

SENTINEL = "UChicago Argonne"

# The short notice (IT minimum: copyright line + reference to full notice).
HEADER_LINES = [
    "Copyright © 2026, UChicago Argonne, LLC",
    "All Rights Reserved",
    "Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis",
    "Version: 1.2",
    "By: Argonne National Laboratory",
    "Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026",
    "BSD Open Source License — see the LICENSE file in the project root for the",
    "full license text and disclaimer.",
]

# Prior header revisions, kept so the script can migrate already-tagged files
# to the current HEADER_LINES instead of skipping them.
PRIOR_HEADER_REVISIONS = [
    # v1.1 banner — migrated to the current Version: 1.2 header on re-run.
    [
        "Copyright © 2026, UChicago Argonne, LLC",
        "All Rights Reserved",
        "Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis",
        "Version: 1.1",
        "By: Argonne National Laboratory",
        "Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026",
        "BSD Open Source License — see the LICENSE file in the project root for the",
        "full license text and disclaimer.",
    ],
    [
        "Copyright © 2026, UChicago Argonne, LLC",
        "All Rights Reserved",
        "Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis",
        "By: Argonne National Laboratory",
        "BSD Open Source License — see the LICENSE file in the project root for the",
        "full license text and disclaimer.",
    ],
]

# Extensions that use '#' line comments.
HASH_EXTS = {".py", ".sh", ".ps1", ".yaml", ".yml", ".toml"}
# Extensions wrapped in an HTML comment block.
HTML_EXTS = {".md", ".rst"}
TARGET_EXTS = HASH_EXTS | HTML_EXTS

# Directory names to prune (never descend into these).
EXCLUDE_DIRS = {
    ".git",
    ".venv",
    "venv",
    # uv-managed caches / throwaway CI venvs — vendored third-party sources live
    # here and must never be stamped with the PRISMA header.
    ".uv-cache",
    ".ci-venv",
    ".ci311",
    "__pycache__",
    "build",
    "dist",
    ".pytest_cache",
    ".ipynb_checkpoints",
    ".vscode",
    ".idea",
    "logs",
    "profiles",
    "htmlcov",
    "coverage_html",
    "site-packages",
    ".mypy_cache",
    ".ruff_cache",
}


def is_excluded_dir(name: str) -> bool:
    return name in EXCLUDE_DIRS or name.endswith(".egg-info")


def render_block(lines: list[str], ext: str, nl: str) -> str:
    if ext in HTML_EXTS:
        body = nl.join(lines)
        return f"<!--{nl}{body}{nl}-->"
    # hash style
    return nl.join(f"# {line}" for line in lines)


def build_header(ext: str, nl: str) -> str:
    return render_block(HEADER_LINES, ext, nl)


def process_file(path: Path, dry_run: bool) -> str:
    """Return 'changed', 'skipped', or 'error' for the given file."""
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        print(f"  ! error reading {path}: {exc}", file=sys.stderr)
        return "error"

    ext = path.suffix.lower()
    nl = "\r\n" if b"\r\n" in raw else "\n"
    header = build_header(ext, nl)

    # Already carries the current header → nothing to do.
    if header in text[:4000]:
        return "skipped"

    # Carries a prior header revision → migrate it in place.
    for prior in PRIOR_HEADER_REVISIONS:
        old_block = render_block(prior, ext, nl)
        if old_block in text:
            if not dry_run:
                path.write_bytes(text.replace(old_block, header, 1).encode("utf-8"))
            return "changed"

    # Safety net: some other variant of our notice is present but didn't match
    # a known revision — leave it alone rather than double-stamp.
    if SENTINEL in text[:4000]:
        print(f"  ? unrecognized existing header, left as-is: {path}", file=sys.stderr)
        return "skipped"

    if text.startswith("#!"):
        idx = text.find("\n")
        if idx == -1:
            shebang, rest = text, ""
        else:
            shebang, rest = text[:idx], text[idx + 1 :]
        shebang = shebang.rstrip("\r")
        new_text = f"{shebang}{nl}{header}{nl}{nl}{rest}"
    else:
        new_text = f"{header}{nl}{nl}{text}"

    if not dry_run:
        path.write_bytes(new_text.encode("utf-8"))
    return "changed"


def main() -> int:
    dry_run = "--dry-run" in sys.argv[1:]
    changed = skipped = errors = 0
    changed_paths: list[str] = []

    for dirpath, dirnames, filenames in os.walk(REPO_ROOT):
        # Prune excluded directories in-place.
        dirnames[:] = [d for d in dirnames if not is_excluded_dir(d)]
        for fname in filenames:
            path = Path(dirpath) / fname
            if path.suffix.lower() not in TARGET_EXTS:
                continue
            result = process_file(path, dry_run)
            if result == "changed":
                changed += 1
                changed_paths.append(str(path.relative_to(REPO_ROOT)))
            elif result == "skipped":
                skipped += 1
            else:
                errors += 1

    verb = "would change" if dry_run else "changed"
    print(
        f"\nLicense headers: {verb} {changed}, skipped (already tagged) "
        f"{skipped}, errors {errors}"
    )
    if changed_paths:
        print(f"\n{verb.capitalize()}:")
        for p in sorted(changed_paths):
            print(f"  {p}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
