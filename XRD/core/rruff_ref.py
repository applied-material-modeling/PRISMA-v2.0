# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""Load RRUFF 'Cell Refinement Data' files as search-match reference phases.

RRUFF (rruff.info) publishes, per mineral sample, a powder 'Cell Refinement Data'
text file listing the OBSERVED diffraction lines: each as a 2-theta angle (measured
at a stated wavelength, usually Cu K-alpha ~1.5406 A) together with the indexed
(h k l) and a multiplicity. These files do NOT contain a refined cell, space group,
or atomic basis -- so they are not full structures. They ARE, however, a large
curated library of indexed observed patterns, which is exactly what a search-match
reference needs.

We parse each file into a phase_id.RefPhase: every line is converted 2-theta -> d
(wavelength-independent, via Bragg), so one entry can be matched at ANY wavelength,
including this project's synchrotron lambda (~0.1726) despite RRUFF's Cu K-alpha.

File format (whitespace columns)::

    R040024                         # line 1: RRUFF sample id
    Hexagonal                       # line 2: crystal system (informational)
    1.541838 1.540562 1.544390      # line 3: wavelength(s); col 1 = the used lambda
     24.1825    0   1   2   2       # 2-theta  h  k  l  multiplicity
     33.2003    1   0   4   2
     ...

Only the standard library + numpy are needed.
"""
from __future__ import annotations

import glob
import math
import os
import re

from XRD.core.phase_id import RefPhase


def _mineral_name(filename: str) -> str:
    """'Hematite__R040024-1__Powder__...txt' -> 'Hematite'."""
    base = os.path.basename(filename)
    return base.split("__", 1)[0].replace("-", " ")


def _rruff_id(filename: str) -> str:
    m = re.search(r"(R\d{6}(?:-\d+)?)", os.path.basename(filename))
    return m.group(1) if m else ""


# Rough mineral -> elements map for the chemistries this project cares about, so the
# element filter in search_match can constrain RRUFF entries too. Minerals not listed
# get elements=() (always allowed only when the caller does not filter by element).
_MINERAL_ELEMENTS = {
    "hematite": ("Fe", "O"),
    "magnetite": ("Fe", "O"),
    "maghemite": ("Fe", "O"),
    "wustite": ("Fe", "O"),
    "goethite": ("Fe", "O", "H"),
    "lepidocrocite": ("Fe", "O", "H"),
    "ferrihydrite": ("Fe", "O", "H"),
    "siderite": ("Fe", "C", "O"),
    "wuestite": ("Fe", "O"),
    "ilmenite": ("Fe", "Ti", "O"),
    "chromite": ("Fe", "Cr", "O"),
    "eskolaite": ("Cr", "O"),
    "corundum": ("Al", "O"),
    "quartz": ("Si", "O"),
    "cristobalite": ("Si", "O"),
    "tridymite": ("Si", "O"),
    "rutile": ("Ti", "O"),
    "anatase": ("Ti", "O"),
    "brookite": ("Ti", "O"),
    "spinel": ("Mg", "Al", "O"),
    "periclase": ("Mg", "O"),
    "lime": ("Ca", "O"),
    "cohenite": ("Fe", "C"),
    "cementite": ("Fe", "C"),
    "graphite": ("C",),
    "diamond": ("C",),
    "nickel": ("Ni",),
    "copper": ("Cu",),
    "aluminum": ("Al",),
    "aluminium": ("Al",),
    "silicon": ("Si",),
    "iron": ("Fe",),
    "taenite": ("Fe", "Ni"),
    "kamacite": ("Fe", "Ni"),
}


def parse_rruff(text: str, name: str = "", source: str = "") -> RefPhase | None:
    """Parse one RRUFF Cell Refinement Data file (as text) into a RefPhase.

    Returns None if the file has no usable wavelength or no indexed lines.
    """
    raw = list(text.splitlines())
    # locate the wavelength line: first line that is 1-3 float tokens all ~0.5-3 A
    lam = None
    data_start = None
    for i, ln in enumerate(raw):
        toks = ln.split()
        if not toks:
            continue
        try:
            vals = [float(t) for t in toks]
        except ValueError:
            continue
        if 1 <= len(vals) <= 3 and all(0.4 < v < 3.0 for v in vals):
            lam = vals[0]
            data_start = i + 1
            break
    if lam is None or data_start is None:
        return None

    lines = []
    for ln in raw[data_start:]:
        toks = ln.split()
        if len(toks) < 5:
            continue
        try:
            two_theta = float(toks[0])
            h, k, l = int(float(toks[1])), int(float(toks[2])), int(float(toks[3]))
            mult = int(float(toks[4]))
        except (ValueError, IndexError):
            continue
        # 2-theta -> d via Bragg at the file's wavelength
        s = math.sin(math.radians(two_theta / 2.0))
        if s <= 0.0:
            continue
        d = lam / (2.0 * s)
        lines.append((d, (h, k, l), mult, 0.0))  # RRUFF gives no intensities here

    if not lines:
        return None

    short = name.strip().lower()
    elements = _MINERAL_ELEMENTS.get(short, ())
    return RefPhase(
        name=name or "rruff-phase", lines=tuple(lines), elements=elements, source=source
    )


def load_rruff(
    directory: str, *, elements=None, minerals=None, max_per_mineral: int = 1, name_prefix: str = ""
) -> dict:
    """Load a folder of RRUFF .txt files into a {display_name: RefPhase} dict.

    directory       : folder of '*Cell_Refinement_Data*.txt' files.
    elements        : if given, keep only minerals whose known chemistry is a subset
                      of this element set (minerals with unknown chemistry are kept
                      only when elements is None).
    minerals        : optional iterable of mineral names to keep (case-insensitive);
                      None keeps all.
    max_per_mineral : RRUFF has several samples per mineral; keep at most this many
                      (deduplicates near-identical entries). 1 = one per mineral.
    name_prefix     : prepended to the display name (e.g. "RRUFF ").

    Unparseable files are skipped. Returns a dict ready to merge into a catalog.
    """
    elset = {e.lower() for e in elements} if elements is not None else None
    want = {m.lower() for m in minerals} if minerals is not None else None

    out: dict = {}
    counts: dict = {}
    for path in sorted(glob.glob(os.path.join(directory, "*.txt"))):
        mineral = _mineral_name(path)
        low = mineral.lower()
        if want is not None and low not in want:
            continue
        if counts.get(low, 0) >= max_per_mineral:
            continue
        try:
            with open(path, encoding="utf-8", errors="ignore") as fh:
                text = fh.read()
        except OSError:
            continue
        rid = _rruff_id(path)
        rp = parse_rruff(text, name=mineral, source=f"RRUFF {rid}")
        if rp is None:
            continue
        # keep only if we KNOW the chemistry and it fits the sample
        if elset is not None and (
            not rp.elements or not ({e.lower() for e in rp.elements} <= elset)
        ):
            continue
        disp = f"{name_prefix}{mineral}"
        if disp in out:
            disp = f"{name_prefix}{mineral} ({rid})"
        out[disp] = rp
        counts[low] = counts.get(low, 0) + 1
    return out
