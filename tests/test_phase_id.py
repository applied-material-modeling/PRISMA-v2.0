# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for material identification (XRD.core.phase_id + XRD.core.cif_import).

Pure logic, no GSAS-II: verifies the crystallography engine (centering rules,
d-spacings), phase assignment to detected peaks, and CIF import with
structure-factor absences.
"""
import math

from XRD.core.cif_import import phase_from_cif
from XRD.core.phase_id import (
    _CENTERING_RULES,
    Phase,
    RefPhase,
    _fmt_hkl,
    default_catalog,
    identify,
    reflections,
    search_match,
)
from XRD.core.rruff_ref import parse_rruff

LAM = 0.1726


def _cubic_tt(a, h, k, l):
    d = a / math.sqrt(h * h + k * k + l * l)
    return 2 * math.degrees(math.asin(LAM / (2 * d)))


def test_centering_rules():
    F, I = _CENTERING_RULES["F"], _CENTERING_RULES["I"]
    assert (not F(1, 0, 0)) and F(1, 1, 1) and F(2, 0, 0)
    assert (not I(1, 0, 0)) and I(1, 1, 0) and I(2, 1, 1)


def test_identify_austenite_martensite():
    au = Phase("Austenite", a=3.60, centering="F", elements=("Fe",))
    ma = Phase("Martensite", a=2.87, centering="I", elements=("Fe",))
    peaks = [
        _cubic_tt(3.60, 1, 1, 1),
        _cubic_tt(3.60, 2, 0, 0),
        _cubic_tt(2.87, 1, 1, 0),
        _cubic_tt(2.87, 2, 1, 1),
        5.00,
    ]
    res = identify(peaks, [au, ma], wavelength=LAM, tol=0.06)

    def near(tt):
        return min(res["assignments"], key=lambda a: abs(a["two_theta"] - tt))

    assert near(_cubic_tt(3.60, 1, 1, 1))["phase"] == "Austenite"
    assert near(_cubic_tt(2.87, 1, 1, 0))["phase"] == "Martensite"
    assert any(abs(u - 5.00) < 1e-6 for u in res["unassigned"])


def test_cif_import_bcc_absences():
    bcc_cif = """data_bcc
_cell_length_a 2.87
_cell_length_b 2.87
_cell_length_c 2.87
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_symmetry_equiv_pos_as_xyz
'x, y, z'
'1/2+x, 1/2+y, 1/2+z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Fe1 Fe 0.0 0.0 0.0 1.0
"""
    ph = phase_from_cif(bcc_cif, "BCC-Fe")
    hk = {_fmt_hkl(r["hkl"]) for r in reflections(ph, LAM, (0, 12), 6)}
    assert {"110", "200", "211"} <= hk
    assert not ({"100", "111"} & hk)


# RRUFF observed-peak reference phase (hematite sample R040024), Cu K-alpha source.
_RRUFF_HEMATITE = """R040024
Hexagonal
1.541838 1.540562 1.544390
 24.1825    0   1   2   2
 33.2003    1   0   4   2
 35.6701    1   1   0   2
 40.9100    1   1   3   2
 49.5017    0   2   4   2
 54.1148    1   1   6   2
"""


def test_rruff_refphase_wavelength_projection():
    """A RRUFF entry (measured at Cu K-alpha) must project to the right d-spacings and
    re-emit them as 2-theta at this project's synchrotron wavelength."""
    rp = parse_rruff(_RRUFF_HEMATITE, name="Hematite", source="RRUFF R040024")
    assert isinstance(rp, RefPhase)
    assert rp.elements == ("Fe", "O")
    # d-spacings are wavelength independent: the strongest hematite line ~2.70 A (104)
    ds = sorted((d for d, *_ in rp.lines), reverse=True)
    assert any(abs(d - 2.70) < 0.02 for d in ds)
    # reflections() must dispatch to RefPhase._reflections and project to LAM
    refl = reflections(rp, LAM, (0, 12), 6)
    assert refl and all(0 < r["two_theta"] < 12 for r in refl)
    # 2-theta -> d round trips back to the stored d-spacings
    got = sorted((r["d"] for r in refl), reverse=True)
    assert any(abs(g - 2.70) < 0.02 for g in got)


def test_default_catalog_includes_rruff_minerals():
    """The bundled catalog gains RRUFF minerals without overriding richer structures."""
    cat = default_catalog()
    # structures win: Hematite/Magnetite stay structure Phases (carry intensities)
    assert isinstance(cat["Hematite (Fe2O3)"], Phase)
    assert cat["Hematite (Fe2O3)"].atoms
    # RRUFF-only minerals are present as RefPhase entries
    rruff_names = {n for n, p in cat.items() if isinstance(p, RefPhase)}
    assert "Silicon" in rruff_names
    assert "Quartz" in rruff_names


def test_search_match_identifies_rruff_silicon():
    """Search-match uses the RRUFF Silicon entry to identify Si lines in an Al/Si mix."""
    # Si diamond-cubic lines at lambda=0.1729 (from the AlSiCu sample)
    si_peaks = [3.15, 5.15, 6.04, 8.95]
    res = search_match(
        si_peaks,
        wavelength=0.1729,
        elements=["Al", "Si", "Cu", "O"],
        tol=0.08,
        max_phases=4,
        min_score=0.4,
    )
    names = {r["phase"] for r in res["identified"]}
    assert "Silicon" in names
