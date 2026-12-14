# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""Phase identification: label each detected peak with the material (phase) and
Miller index (hkl) it most likely belongs to.

This is a SEPARATE step that CONSUMES the detector's peak positions -- it does not
touch the detector. Input: a list of 2-theta peak positions + a set of candidate
phases. Output: per-peak assignment, per-phase presence confidence, and the set of
unassigned peaks (candidate unknown/other phase).

Accuracy notes
--------------
* d-spacings use the GENERAL reciprocal metric tensor, so every crystal system
  (cubic, tetragonal, hexagonal, orthorhombic, monoclinic, triclinic, ...) is
  handled by one exact formula -- no per-system special cases to get wrong.
      1/d^2 = v^T . G* . v ,  v = [h,k,l],  G* = inv(G),
      G = direct metric tensor from (a,b,c,alpha,beta,gamma).
* Systematic absences: LATTICE CENTERING (P/I/F/A/B/C/R) is applied exactly.
  Full space-group conditions (glide/screw absences) are NOT applied -- for simple
  metal phases (Fe austenite/ferrite/martensite) centering is sufficient and
  exact; for complex space groups some predicted lines may actually be absent.
  This is a deliberate, documented limitation, not a bug.
* Assignment is GLOBAL one-to-one (scipy linear_sum_assignment) within a 2-theta
  tolerance, so one reflection can't grab several peaks (and vice versa).

Everything here needs only numpy (+ scipy for the optimal assignment, with a
greedy fallback). No internet, no database -- that is the separate "search-match"
extension.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# --------------------------------------------------------------------------- #
# Crystallography
# --------------------------------------------------------------------------- #

_CENTERING_RULES = {
    "P": lambda h, k, l: True,
    "I": lambda h, k, l: (h + k + l) % 2 == 0,
    "F": lambda h, k, l: (h % 2 == k % 2 == l % 2),
    "A": lambda h, k, l: (k + l) % 2 == 0,
    "B": lambda h, k, l: (h + l) % 2 == 0,
    "C": lambda h, k, l: (h + k) % 2 == 0,
    # Rhombohedral on hexagonal axes, obverse setting: -h + k + l = 3n
    "R": lambda h, k, l: (-h + k + l) % 3 == 0,
}

# Atomic numbers (used as a simple scattering factor f ~ Z). Rough for absolute
# intensities but EXACT for systematic absences (which depend only on the geometric
# structure-factor sum being zero, not on the f values). Enough elements for
# metals / oxides / nitrides / carbides; extend as needed.
_Z = {
    "H": 1,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Na": 11,
    "Mg": 12,
    "Al": 13,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "K": 19,
    "Ca": 20,
    "Sc": 21,
    "Ti": 22,
    "V": 23,
    "Cr": 24,
    "Mn": 25,
    "Fe": 26,
    "Co": 27,
    "Ni": 28,
    "Cu": 29,
    "Zn": 30,
    "Ga": 31,
    "Ge": 32,
    "Y": 39,
    "Zr": 40,
    "Nb": 41,
    "Mo": 42,
    "Ag": 47,
    "Sn": 50,
    "Ba": 56,
    "La": 57,
    "Ce": 58,
    "W": 74,
    "Pt": 78,
    "Au": 79,
    "Pb": 82,
    "U": 92,
}


def _elem_sym(name: str) -> str:
    """Normalise an atom label like 'Fe2+', 'O1', 'FE' -> element symbol 'Fe'."""
    s = "".join(ch for ch in str(name) if ch.isalpha())
    if not s:
        return s
    if len(s) >= 2 and s[:2].capitalize() in _Z:
        return s[:2].capitalize()
    return s[:1].upper()


# Cromer-Mann coefficients (a1..a4, b1..b4, c) for the neutral-atom X-ray form
# factor f0(s) = sum a_i exp(-b_i s^2) + c, s = sin(theta)/lambda = 1/(2d).
# Verified: each row's (a1+a2+a3+a4+c) == Z. Elements not listed fall back to a
# generic Z*exp(-4 s^2) falloff.
_CROMER_MANN = {
    "O": ([3.0485, 2.2868, 1.5463, 0.867], [13.2771, 5.7011, 0.3239, 32.9089], 0.2508),
    "C": ([2.31, 1.02, 1.5886, 0.865], [20.8439, 10.2075, 0.5687, 51.6512], 0.2156),
    "N": ([12.2126, 3.1322, 2.0125, 1.1663], [0.0057, 9.8933, 28.9975, 0.5826], -11.529),
    "Cr": ([10.6406, 7.3537, 3.324, 1.4922], [6.1038, 0.392, 20.2626, 98.7399], 1.1832),
    "Fe": ([11.7695, 7.3573, 3.5222, 2.3045], [4.7611, 0.3072, 15.3535, 76.8805], 1.0369),
    "Ni": ([12.8376, 7.292, 4.4438, 2.38], [3.8785, 0.2565, 12.1763, 66.3421], 1.0341),
}


def _form_factor(el: str, s: float) -> float:
    """Neutral-atom X-ray scattering factor f0 at s = sin(theta)/lambda."""
    el = _elem_sym(el)
    cm = _CROMER_MANN.get(el)
    s2 = s * s
    if cm:
        a, b, c = cm
        return sum(a[i] * math.exp(-b[i] * s2) for i in range(4)) + c
    return _Z.get(el, 0) * math.exp(-4.0 * s2)  # generic falloff fallback


def _lorentz_polarization(two_theta: float) -> float:
    """Lorentz-polarization factor (unpolarised): (1+cos^2 2th)/(sin^2 th cos th)."""
    th = math.radians(two_theta / 2.0)
    s2, c = math.sin(th) ** 2, math.cos(th)
    if s2 < 1e-12 or c < 1e-12:
        return 0.0
    return (1.0 + math.cos(math.radians(two_theta)) ** 2) / (s2 * c)


def structure_factor_sq(atoms, h, k, l, s: float = 0.0) -> float:
    """|F(hkl)|^2 using Cromer-Mann form factors at s = sin(theta)/lambda = 1/(2d).
    atoms = iterable of (element, x, y, z, occ). Zero (within rounding) exactly where
    the space group forbids the reflection (absences are independent of f values)."""
    re_sum = im_sum = 0.0
    for el, x, y, z, occ in atoms:
        f = _form_factor(el, s) * occ
        if f == 0:
            continue
        ph = 2.0 * math.pi * (h * x + k * y + l * z)
        re_sum += f * math.cos(ph)
        im_sum += f * math.sin(ph)
    return re_sum * re_sum + im_sum * im_sum


@dataclass
class Phase:
    """A candidate crystalline phase.

    Lengths in angstrom, angles in degrees. Defaults make a cubic cell, so a
    cubic phase only needs ``a``. ``centering`` is one of P/I/F/A/B/C/R.
    ``elements`` (e.g. ("Fe","O")) lets search_match filter by sample chemistry.
    """

    name: str
    a: float
    b: float | None = None
    c: float | None = None
    alpha: float = 90.0
    beta: float = 90.0
    gamma: float = 90.0
    centering: str = "P"
    elements: tuple = ()
    atoms: tuple = ()  # optional ((element, x, y, z, occ), ...) for structure factors

    def __post_init__(self):
        if self.b is None:
            self.b = self.a
        if self.c is None:
            self.c = self.a
        if self.centering not in _CENTERING_RULES:
            raise ValueError(
                f"unknown centering {self.centering!r}; " f"use one of {sorted(_CENTERING_RULES)}"
            )

    def metric_tensor(self) -> np.ndarray:
        a, b, c = self.a, self.b, self.c
        ca = np.cos(np.radians(self.alpha))
        cb = np.cos(np.radians(self.beta))
        cg = np.cos(np.radians(self.gamma))
        return np.array(
            [
                [a * a, a * b * cg, a * c * cb],
                [a * b * cg, b * b, b * c * ca],
                [a * c * cb, b * c * ca, c * c],
            ],
            dtype=float,
        )

    def reciprocal_metric(self) -> np.ndarray:
        """Inverse of the (symmetric 3x3) metric tensor, via the exact closed-form
        adjugate/determinant. Deliberately avoids numpy.linalg (LAPACK) so it
        cannot hit a broken BLAS/LAPACK DLL -- and a 3x3 needs no iterative solver.
        """
        g = self.metric_tensor()
        g11, g12, g13 = g[0, 0], g[0, 1], g[0, 2]
        g22, g23 = g[1, 1], g[1, 2]
        g33 = g[2, 2]
        # cofactors of the symmetric matrix (adjugate is symmetric)
        c11 = g22 * g33 - g23 * g23
        c12 = g13 * g23 - g12 * g33
        c13 = g12 * g23 - g13 * g22
        c22 = g11 * g33 - g13 * g13
        c23 = g12 * g13 - g11 * g23
        c33 = g11 * g22 - g12 * g12
        det = g11 * c11 + g12 * c12 + g13 * c13
        if det == 0:
            raise ValueError(f"degenerate cell for phase {self.name!r} (det=0)")
        inv = np.array([[c11, c12, c13], [c12, c22, c23], [c13, c23, c33]], dtype=float) / det
        return inv


@dataclass
class RefPhase:
    """A candidate phase defined by an OBSERVED peak list (d-spacings + hkl), not a
    crystal structure.

    This is the right model for reference databases like RRUFF, which give measured
    diffraction lines (originally as 2-theta at a known wavelength) with indexed hkl
    and multiplicity, but NOT a refined cell / space group / atomic basis. We store
    each line as a d-spacing (wavelength-independent, via Bragg), so the SAME entry
    can be matched at any wavelength -- including this project's synchrotron lambda
    (~0.1726) even though RRUFF measured at Cu K-alpha (~1.5406).

    ``lines`` : tuple of (d_angstrom, (h,k,l), multiplicity, rel_intensity).
                rel_intensity may be 0.0 when the source gives no intensities; then
                multiplicity is used as the matcher weight (same convention as a
                structure-less Phase).

    Duck-types a Phase for the matcher: it exposes ``name`` and ``elements`` and a
    ``_reflections(...)`` method that ``reflections()`` dispatches to. It has no
    cell, so it is NOT usable for targeted d-spacing prediction -- only for
    search-match / identify against detected peaks.
    """

    name: str
    lines: tuple = ()
    elements: tuple = ()
    source: str = ""  # provenance, e.g. "RRUFF R040024"

    def _reflections(
        self, wavelength: float, two_theta_range: tuple = (0.0, 180.0), hkl_max: int = 6
    ) -> list:
        lo, hi = two_theta_range
        out = []
        for d, hkl, mult, inten in self.lines:
            tt = two_theta_of(d, wavelength)
            if tt is None or not (lo <= tt <= hi):
                continue
            out.append(
                {
                    "two_theta": tt,
                    "d": float(d),
                    "hkl": tuple(hkl),
                    "multiplicity": int(mult),
                    "intensity": float(inten),
                }
            )
        out.sort(key=lambda r: r["two_theta"])
        return out


# A small set of well-established iron phases, ready to use. Values are standard
# room-temperature lattice parameters (angstrom). Add your own Phase(...) freely.
BUILTIN_PHASES = {
    "Austenite (gamma-Fe, FCC)": Phase(
        "Austenite (gamma-Fe, FCC)", a=3.60, centering="F", elements=("Fe",)
    ),
    "Ferrite (alpha-Fe, BCC)": Phase(
        "Ferrite (alpha-Fe, BCC)", a=2.8664, centering="I", elements=("Fe",)
    ),
    "Martensite (alpha'-Fe)": Phase(
        "Martensite (alpha'-Fe)", a=2.87, centering="I", elements=("Fe",)
    ),
}

# Extended candidate CATALOG for search_match. ONLY cubic phases whose systematic
# absences are fully determined by lattice centering are included, so the
# positions this engine predicts are EXACT (no missing glide/screw conditions).
# Values are standard room-T lattice parameters. This is deliberately a curated
# starter set -- add phases with Phase(...), or import verified structures from
# CIF/COD for complex (non-cubic / glide-containing) oxides like magnetite,
# hematite, cementite, which need structure-factor support (a documented next step).
CATALOG = {
    # metals / solid solutions
    "Austenite (gamma-Fe, FCC)": Phase(
        "Austenite (gamma-Fe, FCC)", a=3.60, centering="F", elements=("Fe",)
    ),
    "Ferrite (alpha-Fe, BCC)": Phase(
        "Ferrite (alpha-Fe, BCC)", a=2.8664, centering="I", elements=("Fe",)
    ),
    "Martensite (alpha'-Fe)": Phase(
        "Martensite (alpha'-Fe)", a=2.87, centering="I", elements=("Fe",)
    ),
    "Nickel (FCC)": Phase("Nickel (FCC)", a=3.524, centering="F", elements=("Ni",)),
    "Chromium (BCC)": Phase("Chromium (BCC)", a=2.884, centering="I", elements=("Cr",)),
    # rock-salt (B1) oxides / nitrides / carbides: absences = F-centering (exact)
    "Wustite (FeO, rock-salt)": Phase(
        "Wustite (FeO, rock-salt)", a=4.33, centering="F", elements=("Fe", "O")
    ),
    "NiO (rock-salt)": Phase("NiO (rock-salt)", a=4.177, centering="F", elements=("Ni", "O")),
    "TiN (rock-salt)": Phase("TiN (rock-salt)", a=4.242, centering="F", elements=("Ti", "N")),
    "TiC (rock-salt)": Phase("TiC (rock-salt)", a=4.328, centering="F", elements=("Ti", "C")),
}


def d_spacing(phase: Phase, h: int, k: int, l: int) -> float:
    """Interplanar spacing d_hkl (angstrom) for one reflection, any crystal system.

    1/d^2 = v^T . G* . v, expanded as scalars (no matmul/BLAS) for robustness.
    """
    gs = phase.reciprocal_metric()
    s11, s12, s13 = gs[0, 0], gs[0, 1], gs[0, 2]
    s22, s23 = gs[1, 1], gs[1, 2]
    s33 = gs[2, 2]
    inv_d2 = (
        h * h * s11
        + k * k * s22
        + l * l * s33
        + 2 * h * k * s12
        + 2 * h * l * s13
        + 2 * k * l * s23
    )
    if inv_d2 <= 0:
        return np.inf
    return 1.0 / np.sqrt(inv_d2)


def two_theta_of(d: float, wavelength: float) -> float | None:
    """Bragg 2-theta (degrees) for spacing d and wavelength. None if no solution."""
    if d <= 0:
        return None
    arg = wavelength / (2.0 * d)
    if arg >= 1.0:  # beyond the diffraction limit
        return None
    return 2.0 * np.degrees(np.arcsin(arg))


def reflections(
    phase: Phase,
    wavelength: float,
    two_theta_range: tuple = (0.0, 180.0),
    hkl_max: int = 6,
) -> list:
    """All allowed, symmetry-deduplicated reflections of ``phase`` in a 2-theta
    window. Returns a list of dicts sorted by 2-theta:
        {'two_theta', 'd', 'hkl' (representative), 'multiplicity'}.

    hkl are iterated over the full +/- range (correct for low-symmetry cells) and
    then grouped by d-spacing, so each distinct line appears once with the count
    of symmetry-equivalent hkl as 'multiplicity'.

    A phase may supply its own ``_reflections(wavelength, two_theta_range, hkl_max)``
    (e.g. a RefPhase built from an OBSERVED peak list rather than a structure); if
    present it is used instead of the structure-based enumeration below.
    """
    own = getattr(phase, "_reflections", None)
    if callable(own):
        return own(wavelength, two_theta_range, hkl_max)
    has_atoms = bool(phase.atoms)
    rule = _CENTERING_RULES[phase.centering]
    lo, hi = two_theta_range
    groups = {}  # key: rounded 1/d^2 -> dict
    for h in range(-hkl_max, hkl_max + 1):
        for k in range(-hkl_max, hkl_max + 1):
            for l in range(-hkl_max, hkl_max + 1):
                if h == 0 and k == 0 and l == 0:
                    continue
                # With an atomic basis the structure factor encodes ALL absences
                # (centering + glide + screw); without one, use the centering rule.
                if not has_atoms and not rule(h, k, l):
                    continue
                d = d_spacing(phase, h, k, l)
                tt = two_theta_of(d, wavelength)
                if tt is None or not (lo <= tt <= hi):
                    continue
                inten = (
                    (
                        structure_factor_sq(phase.atoms, h, k, l, 1.0 / (2.0 * d))
                        * _lorentz_polarization(tt)
                    )
                    if has_atoms
                    else 0.0
                )
                key = round(1.0 / (d * d), 6)
                cand = (h, k, l)
                g = groups.get(key)
                if g is None:
                    groups[key] = {
                        "two_theta": tt,
                        "d": d,
                        "hkl": cand,
                        "multiplicity": 1,
                        "intensity": inten,
                        "_repI": inten,
                    }
                else:
                    g["multiplicity"] += 1
                    g["intensity"] += inten
                    # representative hkl: strongest member, else conventional index
                    if inten > g["_repI"] + 1e-9:
                        g["hkl"], g["_repI"] = cand, inten
                    elif abs(inten - g["_repI"]) <= 1e-9 and _rep_key(cand) < _rep_key(g["hkl"]):
                        g["hkl"] = cand
    out = list(groups.values())
    if has_atoms:
        maxI = max((g["intensity"] for g in out), default=0.0)
        thresh = 1e-4 * maxI
        out = [g for g in out if g["intensity"] > thresh]  # drop systematic absences
    for g in out:
        g.pop("_repI", None)
    out.sort(key=lambda r: r["two_theta"])
    return out


# --------------------------------------------------------------------------- #
# Identification
# --------------------------------------------------------------------------- #


def _fmt_hkl(hkl) -> str:
    return "".join((str(i) if i >= 0 else f"-{-i}") for i in hkl)


def _rep_key(hkl):
    """Sort key to pick a conventional family representative: simplest indices,
    fewest negatives, then largest components first (h>=k>=l>=0 when possible)."""
    h, k, l = hkl
    neg = (h < 0) + (k < 0) + (l < 0)
    return (abs(h) + abs(k) + abs(l), neg, -h, -k, -l)


def identify(
    peaks,
    phases,
    wavelength: float,
    tol: float = 0.06,
    hkl_max: int = 6,
    two_theta_range: tuple | None = None,
    intensity_weight: float = 1.0,
) -> dict:
    """Assign each detected peak to a phase/reflection.

    Parameters
    ----------
    peaks : 1D array of detected 2-theta positions (degrees).
    phases : list of Phase (or a dict name->Phase).
    wavelength : angstrom (same lambda the data was collected at).
    tol : max |2-theta difference| (deg) for a peak to match a reflection.
    hkl_max : max Miller index magnitude to enumerate.
    two_theta_range : window to predict reflections in; defaults to the span of
        the detected peaks (+/- a small margin).

    Returns
    -------
    dict with:
      'assignments' : one row per detected peak -> {
            'two_theta', 'phase', 'hkl', 'pred_two_theta', 'delta',
            'alternatives' : [(phase, hkl, pred_tt, delta), ...] within tol }
      'unassigned'  : list of peak 2-thetas with no match (candidate unknown)
      'phase_report': per-phase {
            'n_expected', 'n_matched', 'matched_fraction', 'mean_abs_delta',
            'present' : bool heuristic, 'matched_hkls', 'missing_strong' }
    """
    peaks = np.sort(np.asarray(peaks, dtype=float))
    if isinstance(phases, dict):
        phases = list(phases.values())

    if two_theta_range is None:
        if peaks.size:
            two_theta_range = (max(0.0, peaks.min() - 0.5), peaks.max() + 0.5)
        else:
            two_theta_range = (0.0, 180.0)

    # Build a pooled table of every candidate reflection across all phases.
    # Each entry carries a per-phase RELATIVE intensity (0..1) from the structure
    # factor; 1.0 when a phase has no atomic basis (no penalty = old behaviour).
    pool = []  # each: (two_theta, phase_name, hkl, multiplicity, rel_intensity)
    per_phase_refls = {}
    for ph in phases:
        refls = reflections(ph, wavelength, two_theta_range, hkl_max)
        per_phase_refls[ph.name] = refls
        ints = [r.get("intensity", 0.0) for r in refls]
        mx = max(ints) if ints else 0.0
        for r in refls:
            rel = (r.get("intensity", 0.0) / mx) if mx > 0 else 1.0
            pool.append((r["two_theta"], ph.name, r["hkl"], r["multiplicity"], rel))

    n_p = peaks.size
    n_r = len(pool)

    # --- global one-to-one assignment (peaks <-> pooled reflections) ---------
    matched = {}  # peak index -> pool index
    if n_p and n_r:
        BIG = 1e6
        cost = np.full((n_p, n_r), BIG, dtype=float)
        for i, p in enumerate(peaks):
            for j, (tt, _name, _hkl, _m, rel) in enumerate(pool):
                d = abs(p - tt)
                if d <= tol:
                    # prefer close AND strong reflections: a weak reflection is
                    # penalised so a dense phase can't steal another phase's strong peak.
                    cost[i, j] = d + intensity_weight * (1.0 - rel) * tol
        try:
            from scipy.optimize import linear_sum_assignment

            ri, cj = linear_sum_assignment(cost)
            for i, j in zip(ri, cj, strict=False):
                if cost[i, j] < BIG:
                    matched[i] = j
        except ImportError:
            order = np.dstack(np.unravel_index(np.argsort(cost, axis=None), cost.shape))[0]
            ut, ur = set(), set()
            for i, j in order:
                if cost[i, j] >= BIG:
                    break
                if i not in ut and j not in ur:
                    matched[i] = j
                    ut.add(i)
                    ur.add(j)

    # --- build per-peak assignment rows (with alternatives) -----------------
    assignments, unassigned = [], []
    for i, p in enumerate(peaks):
        alts = sorted(
            (
                (abs(p - tt), name, hkl, tt)
                for (tt, name, hkl, _m, _rel) in pool
                if abs(p - tt) <= tol
            ),
            key=lambda t: t[0],
        )
        alt_list = [(name, _fmt_hkl(hkl), round(tt, 4), round(d, 4)) for (d, name, hkl, tt) in alts]
        j = matched.get(i)
        if j is None:
            unassigned.append(round(float(p), 4))
            assignments.append(
                {
                    "two_theta": round(float(p), 4),
                    "phase": None,
                    "hkl": None,
                    "pred_two_theta": None,
                    "delta": None,
                    "alternatives": alt_list,
                }
            )
        else:
            tt, name, hkl, _m, _rel = pool[j]
            assignments.append(
                {
                    "two_theta": round(float(p), 4),
                    "phase": name,
                    "hkl": _fmt_hkl(hkl),
                    "pred_two_theta": round(float(tt), 4),
                    "delta": round(float(p - tt), 4),
                    "alternatives": [
                        a for a in alt_list if not (a[0] == name and a[1] == _fmt_hkl(hkl))
                    ],
                }
            )

    # --- per-phase presence report ------------------------------------------
    # For each phase, how many of its predicted lines have SOME detected peak
    # within tol (presence evidence, independent of the one-to-one assignment).
    phase_report = {}
    for ph in phases:
        refls = per_phase_refls[ph.name]
        n_exp = len(refls)
        deltas, matched_hkls, missing = [], [], []
        for r in refls:
            if peaks.size:
                dd = np.abs(peaks - r["two_theta"])
                jmin = int(np.argmin(dd))
                if dd[jmin] <= tol:
                    deltas.append(abs(peaks[jmin] - r["two_theta"]))
                    matched_hkls.append(_fmt_hkl(r["hkl"]))
                    continue
            missing.append((_fmt_hkl(r["hkl"]), round(r["two_theta"], 3), r["multiplicity"]))
        n_match = len(matched_hkls)
        frac = n_match / n_exp if n_exp else 0.0
        # "strong" lines = top-multiplicity third; flag if those are missing
        strong_missing = [
            m for m in missing if m[2] >= (max((r["multiplicity"] for r in refls), default=0) * 0.5)
        ]
        phase_report[ph.name] = {
            "n_expected": n_exp,
            "n_matched": n_match,
            "matched_fraction": round(frac, 3),
            "mean_abs_delta": round(float(np.mean(deltas)), 4) if deltas else None,
            "present": frac >= 0.5 and n_match >= 2,
            "matched_hkls": matched_hkls,
            "missing_strong": strong_missing,
        }

    return {
        "assignments": assignments,
        "unassigned": unassigned,
        "phase_report": phase_report,
        "wavelength": wavelength,
        "tol": tol,
    }


def print_report(result: dict):
    """Human-readable identification report."""
    print(f"wavelength = {result['wavelength']} A   tol = +/-{result['tol']} deg\n")
    print(f"{'2-theta':>8}  {'phase':<26} {'hkl':>5} {'pred':>7} {'delta':>7}  alt")
    for a in result["assignments"]:
        if a["phase"] is None:
            alt = f"  [{len(a['alternatives'])} near]" if a["alternatives"] else ""
            print(
                f"{a['two_theta']:8.3f}  {'-- unassigned --':<26} " f"{'':>5} {'':>7} {'':>7}{alt}"
            )
        else:
            na = len(a["alternatives"])
            altflag = f"  (+{na} alt)" if na else ""
            print(
                f"{a['two_theta']:8.3f}  {a['phase']:<26} {a['hkl']:>5} "
                f"{a['pred_two_theta']:7.3f} {a['delta']:+7.3f}{altflag}"
            )
    print("\nPHASE PRESENCE:")
    for name, r in result["phase_report"].items():
        tag = "PRESENT" if r["present"] else "not confident"
        md = f"{r['mean_abs_delta']:.3f}" if r["mean_abs_delta"] is not None else "  -  "
        print(
            f"  {name:<26} {tag:<14} matched {r['n_matched']}/{r['n_expected']} "
            f"(frac {r['matched_fraction']:.2f}, mean|d| {md} deg)"
        )
    print(f"\nunassigned peaks (candidate unknown/other phase): " f"{len(result['unassigned'])}")
    if result["unassigned"]:
        print("  " + ", ".join(f"{v:.3f}" for v in result["unassigned"]))


# --------------------------------------------------------------------------- #
# Search-match: identify phases WITHOUT being told which, by ranking a catalog
# --------------------------------------------------------------------------- #

_DEFAULT_CATALOG = None


def _catalog_elements(cat: dict) -> set:
    """Set of elements (lowercased) already represented by entries in ``cat``."""
    out = set()
    for p in cat.values():
        out.update(e.lower() for e in getattr(p, "elements", ()))
    return out


def default_catalog(refresh: bool = False) -> dict:
    """The search catalog, assembled from three tiers (most to least informative):

    1. the cubic CATALOG (exact positions, centering absences);
    2. every verified STRUCTURE bundled in structures/*.cif (magnetite, hematite,
       ...) -- these carry structure-factor intensities and full absences;
    3. RRUFF observed-peak reference phases in rruff_data/*.txt (minerals given as
       indexed d-spacings; no cell/intensities, but a broad mineral library).

    A RRUFF mineral is only added when a structure/CATALOG entry of the same name
    is not already present, so richer entries always win. Cached. Drop a new CIF
    into structures/ or a new RRUFF .txt into rruff_data/ and it is picked up
    automatically. Unparseable files are skipped so the catalog stays usable."""
    global _DEFAULT_CATALOG
    if _DEFAULT_CATALOG is not None and not refresh:
        return _DEFAULT_CATALOG
    import glob
    import os

    from XRD.core.cif_import import phase_from_cif  # lazy import avoids a circular import

    nice = {
        "magnetite_Fe3O4": "Magnetite (Fe3O4)",
        "hematite_Fe2O3": "Hematite (Fe2O3)",
        "chromia_Cr2O3": "Chromia (Cr2O3)",
    }
    cat = dict(CATALOG)
    sdir = os.path.join(os.path.dirname(__file__), "structures")
    for path in sorted(glob.glob(os.path.join(sdir, "*.cif"))):
        try:
            stem = os.path.splitext(os.path.basename(path))[0]
            name = nice.get(stem, stem.replace("_", " "))
            cat[name] = phase_from_cif(path, name=name)
        except Exception:
            continue

    # Tier 3: RRUFF observed-peak minerals (additive, never override a structure).
    rdir = os.path.join(os.path.dirname(__file__), "rruff_data")
    if os.path.isdir(rdir):
        try:
            from XRD.core.rruff_ref import load_rruff

            existing = {n.split(" (")[0].strip().lower() for n in cat}
            for name, rp in load_rruff(rdir, max_per_mineral=1).items():
                if name.strip().lower() in existing:
                    continue
                cat[name] = rp
        except Exception:
            pass

    _DEFAULT_CATALOG = cat
    return cat


def _score_phase(peaks, refls, tol):
    """Multiplicity-weighted fraction of a phase's reflections that have a detected
    peak within tol (a proxy for 'how much of this phase's expected pattern is
    present'). Returns (score, matched_two_thetas, mean_abs_delta)."""
    peaks = np.asarray(peaks, dtype=float)
    if not refls or peaks.size == 0:
        return 0.0, [], None
    w_tot = w_hit = 0.0
    matched, deltas = [], []
    for r in refls:
        # weight by structure-factor intensity when available, else multiplicity
        w = r["intensity"] if r.get("intensity", 0.0) > 0.0 else r["multiplicity"]
        w_tot += w
        dd = np.abs(peaks - r["two_theta"])
        j = int(np.argmin(dd))
        if dd[j] <= tol:
            w_hit += w
            matched.append(float(peaks[j]))
            deltas.append(float(dd[j]))
    score = (w_hit / w_tot) if w_tot else 0.0
    return score, matched, (float(np.mean(deltas)) if deltas else None)


def search_match(
    peaks,
    catalog=None,
    *,
    wavelength,
    tol=0.06,
    elements=None,
    two_theta_range=None,
    min_score=0.5,
    max_phases=5,
    hkl_max=6,
):
    """Identify which phases are present by ranking a catalog against the peaks --
    no need to name the phases in advance (constrained search-match).

    peaks     : detected 2-theta positions.
    catalog   : dict/list of Phase to search (default: module CATALOG).
    elements  : optional list of elements present; only phases whose elements are
                all in this set are considered (turns a blind search into a
                reliable constrained one -- strongly recommended).
    min_score : a phase must explain at least this (multiplicity-weighted) fraction
                of its own expected lines to be accepted.
    max_phases: stop after identifying this many phases.

    Iteratively: pick the best-scoring phase, remove the peaks it explains, repeat
    on the remainder -> handles multi-phase mixtures. Returns:
      {'identified': [{phase, score, mean_abs_delta, explains(list of 2th)} ...],
       'unexplained': [2th ...], 'considered': n_phases_searched}
    """
    peaks_all = np.sort(np.asarray(peaks, dtype=float))
    if catalog is None:
        catalog = default_catalog()
    phases = list(catalog.values()) if isinstance(catalog, dict) else list(catalog)

    if elements is not None:
        elset = {e.lower() for e in elements}
        phases = [p for p in phases if {e.lower() for e in p.elements} <= elset and p.elements]

    if two_theta_range is None:
        two_theta_range = (
            (max(0.0, peaks_all.min() - 0.5), peaks_all.max() + 0.5)
            if peaks_all.size
            else (0.0, 180.0)
        )

    refls = {p.name: reflections(p, wavelength, two_theta_range, hkl_max) for p in phases}

    remaining = list(map(float, peaks_all))
    chosen = []
    identified = []
    for _ in range(max_phases):
        best = None
        for p in phases:
            if p.name in chosen:
                continue
            score, matched, mean_d = _score_phase(remaining, refls[p.name], tol)
            if best is None or score > best["score"]:
                best = {
                    "phase": p.name,
                    "score": score,
                    "matched": matched,
                    "mean_abs_delta": mean_d,
                }
        if best is None or best["score"] < min_score:
            break
        chosen.append(best["phase"])
        # remove peaks explained by this phase from the remaining pool
        explained = {round(v, 6) for v in best["matched"]}
        remaining = [v for v in remaining if round(v, 6) not in explained]
        identified.append(
            {
                "phase": best["phase"],
                "score": round(best["score"], 3),
                "mean_abs_delta": best["mean_abs_delta"],
                "explains": sorted(best["matched"]),
            }
        )

    return {
        "identified": identified,
        "unexplained": [round(v, 4) for v in remaining],
        "considered": len(phases),
    }


def print_search(result):
    """Human-readable search-match report."""
    print(f"searched {result['considered']} catalog phases\n")
    if not result["identified"]:
        print("no phase matched above threshold.")
    for i, r in enumerate(result["identified"], 1):
        md = f"{r['mean_abs_delta']:.3f}" if r["mean_abs_delta"] is not None else " - "
        print(
            f"  {i}. {r['phase']:<28} score={r['score']:.2f}  "
            f"explains {len(r['explains'])} peaks  (mean|d| {md} deg)"
        )
    print(f"\nunexplained peaks: {len(result['unexplained'])}")
    if result["unexplained"]:
        print("  " + ", ".join(f"{v:.3f}" for v in result["unexplained"]))
