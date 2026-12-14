# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""Minimal CIF importer -> XRD.core.phase_id.Phase with an atomic basis.

Reads unit cell, symmetry operations, and atom sites from a CIF, expands the
sites by the symmetry ops to a full-cell atom list, and returns a Phase carrying
those atoms. The phase then gets correct structure-factor intensities AND correct
systematic absences for ANY space group (centering + glide + screw) via
phaseid.reflections / structure_factor_sq.

Relies on the CIF providing explicit symmetry operations
(_symmetry_equiv_pos_as_xyz or _space_group_symop_operation_xyz), as COD/ICSD CIFs
do. Needs only the standard library + peakml.phaseid.
"""
from __future__ import annotations

import re

from XRD.core.phase_id import Phase, _elem_sym

# --------------------------------------------------------------------------- #
# Symmetry-operation parsing
# --------------------------------------------------------------------------- #


def _num(tok: str) -> float:
    tok = tok.split("(")[0].strip()  # drop uncertainty e.g. 0.2549(3)
    if tok in ("", "."):
        return 0.0
    if "/" in tok:
        n, d = tok.split("/")
        return float(n) / float(d)
    return float(tok)


def _parse_component(s: str):
    """'1/2-x' -> (a,b,c,t) with value = a*x + b*y + c*z + t."""
    s = s.replace(" ", "").lower()
    a = b = c = t = 0.0
    for term in re.findall(r"[+-]?[^+-]+", s):
        if not term:
            continue
        sign = 1.0
        if term[0] == "+":
            term = term[1:]
        elif term[0] == "-":
            sign, term = -1.0, term[1:]
        if "x" in term:
            coef = term.replace("x", "")
            a += sign * (_num(coef) if coef else 1.0)
        elif "y" in term:
            coef = term.replace("y", "")
            b += sign * (_num(coef) if coef else 1.0)
        elif "z" in term:
            coef = term.replace("z", "")
            c += sign * (_num(coef) if coef else 1.0)
        else:
            t += sign * _num(term)
    return a, b, c, t


def parse_symop(s: str):
    comps = s.split(",")
    return [_parse_component(comps[i]) for i in range(3)]


def expand_atoms(sites, symops):
    """sites: [(element,x,y,z,occ)], symops: list of 'x,y,z' strings.
    Returns full-cell atoms, deduplicated."""
    ops = [parse_symop(s) for s in symops] or [parse_symop("x,y,z")]
    out = []
    for el, x, y, z, occ in sites:
        for op in ops:

            def _ap(row, x=x, y=y, z=z):
                v = (row[0] * x + row[1] * y + row[2] * z + row[3]) % 1.0
                if v > 1.0 - 1e-4 or v < 1e-4:
                    v = 0.0
                return v

            nx, ny, nz = _ap(op[0]), _ap(op[1]), _ap(op[2])
            if not any(
                e == el and abs(a - nx) < 1e-3 and abs(b - ny) < 1e-3 and abs(c - nz) < 1e-3
                for (e, a, b, c, _o) in out
            ):
                out.append((el, nx, ny, nz, occ))
    return out


# --------------------------------------------------------------------------- #
# CIF reading
# --------------------------------------------------------------------------- #


def _split_cif(line: str):
    """Split a CIF data line into tokens, respecting '...'/\"...\" quotes."""
    toks, i, n = [], 0, len(line)
    while i < n:
        c = line[i]
        if c.isspace():
            i += 1
        elif c in "'\"":
            j = line.find(c, i + 1)
            if j < 0:
                j = n
            toks.append(line[i + 1 : j])
            i = j + 1
        else:
            j = i
            while j < n and not line[j].isspace():
                j += 1
            toks.append(line[i:j])
            i = j
    return toks


def _loops(text):
    """Return list of (tags, raw_row_lines) for each loop_ block."""
    lines = text.splitlines()
    out, i, n = [], 0, len(lines)
    while i < n:
        if lines[i].strip().lower() == "loop_":
            i += 1
            tags = []
            while i < n and lines[i].strip().startswith("_"):
                tags.append(lines[i].strip().split()[0])
                i += 1
            rows = []
            while i < n:
                s = lines[i].strip()
                if (
                    s == ""
                    or s.startswith("_")
                    or s.startswith("#")
                    or s.lower() == "loop_"
                    or s.lower().startswith("data_")
                ):
                    break
                rows.append(s)
                i += 1
            out.append((tags, rows))
        else:
            i += 1
    return out


def _extract_symops(raw_rows):
    syms = []
    for raw in raw_rows:
        q = re.findall(r"['\"]([^'\"]+)['\"]", raw)
        if q:
            syms.append(q[0])
            continue
        toks = raw.split()
        if toks and toks[0].isdigit() and len(toks) > 1:
            toks = toks[1:]
        joined = "".join(toks)
        if joined.count(",") >= 2:
            syms.append(joined)
    return syms


def parse_cif(text: str):
    """Return (cell dict, symops list, sites list)."""
    cell = {}
    for key, tag in [
        ("a", "_cell_length_a"),
        ("b", "_cell_length_b"),
        ("c", "_cell_length_c"),
        ("al", "_cell_angle_alpha"),
        ("be", "_cell_angle_beta"),
        ("ga", "_cell_angle_gamma"),
    ]:
        m = re.search(tag + r"\s+([0-9.\-()]+)", text, re.I)
        cell[key] = _num(m.group(1)) if m else (90.0 if key in ("al", "be", "ga") else None)

    symops, sites = [], []
    for tags, rows in _loops(text):
        low = [t.lower() for t in tags]
        if any("symop" in t or "equiv_pos" in t for t in low):
            symops = _extract_symops(rows)
        if "_atom_site_fract_x" in low:
            ix, iy, iz = (
                low.index("_atom_site_fract_x"),
                low.index("_atom_site_fract_y"),
                low.index("_atom_site_fract_z"),
            )
            isym = (
                low.index("_atom_site_type_symbol")
                if "_atom_site_type_symbol" in low
                else low.index("_atom_site_label")
            )
            iocc = low.index("_atom_site_occupancy") if "_atom_site_occupancy" in low else None
            for raw in rows:
                tk = _split_cif(raw)
                if len(tk) <= max(ix, iy, iz, isym):
                    continue
                el = _elem_sym(tk[isym])
                occ = _num(tk[iocc]) if (iocc is not None and iocc < len(tk)) else 1.0
                sites.append((el, _num(tk[ix]), _num(tk[iy]), _num(tk[iz]), occ))
    return cell, symops, sites


def phase_from_cif(
    source: str, name: str | None = None, elements=None, centering: str = "P"
) -> Phase:
    """Build a Phase (with atomic basis) from CIF text or a file path."""
    if "\n" in source or "_cell_" in source:
        text = source
    else:
        with open(source, encoding="utf-8") as _fh:
            text = _fh.read()
    cell, symops, sites = parse_cif(text)
    if cell["a"] is None:
        raise ValueError("CIF missing cell parameters")
    atoms = expand_atoms(sites, symops)
    if not atoms:
        raise ValueError("CIF produced no atoms (missing sites or symops?)")
    if elements is None:
        elements = tuple(sorted({_elem_sym(a[0]) for a in atoms}))
    return Phase(
        name or "cif-phase",
        a=cell["a"],
        b=cell["b"],
        c=cell["c"],
        alpha=cell["al"],
        beta=cell["be"],
        gamma=cell["ga"],
        centering=centering,
        elements=tuple(elements),
        atoms=tuple(atoms),
    )
