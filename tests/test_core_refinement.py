# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.


from XRD.core import refinement


def test_validate_parameters_logic():
    """Characterize the current behavior of _validate_and_correct."""
    # Limits [min, max]
    limits = [10, 90]

    # Scriptable PeakList format: [pos, area, sigma, gamma]
    # Indices: pos=0, area=1, sigma=2, gamma=3

    # 1. Valid Peak
    valid_peak = [45.0, 100.0, 0.1, 0.1]
    peak_list = [valid_peak]
    # Current code returns "not fails" -> True if valid
    assert refinement._validate_and_correct(peak_list, limits) is True

    # 2. Invalid Area (< 0) -> Should be corrected and Flagged
    invalid_area = [45.0, -10.0, 0.1, 0.1]
    peak_list = [invalid_area]
    result = refinement._validate_and_correct(peak_list, limits)
    # Check side effect: area (index 1) set to 0.1?
    assert peak_list[0][1] == 0.1
    # Check return value. If it flagged 'fails=True', it returns 'not fails' -> False
    assert result is False

    # 3. Invalid Pos (Out of bounds) — now clipped to nearest limit
    invalid_pos = [95.0, 100.0, 0.1, 0.1]
    peak_list = [invalid_pos]
    result = refinement._validate_and_correct(peak_list, limits)
    assert peak_list[0][0] == 90.0  # clipped to upper limit
    assert result is False

    # 3b. Position below lower limit
    below_pos = [5.0, 100.0, 0.1, 0.1]
    peak_list = [below_pos]
    result = refinement._validate_and_correct(peak_list, limits)
    assert peak_list[0][0] == 10.0  # clipped to lower limit
    assert result is False


def test_validate_sigma_gamma_zero_is_valid():
    """Sigma=0 (pure Lorentzian) and gamma=0 (pure Gaussian) are physically valid."""
    limits = [10, 90]

    # Zero sigma should NOT be corrected
    zero_sig = [45.0, 100.0, 0.0, 0.1]
    peak_list = [zero_sig]
    assert refinement._validate_and_correct(peak_list, limits) is True
    assert peak_list[0][2] == 0.0

    # Zero gamma should NOT be corrected
    zero_gam = [45.0, 100.0, 0.1, 0.0]
    peak_list = [zero_gam]
    assert refinement._validate_and_correct(peak_list, limits) is True
    assert peak_list[0][3] == 0.0

    # Negative sigma SHOULD be corrected to 0
    neg_sig = [45.0, 100.0, -0.05, 0.1]
    peak_list = [neg_sig]
    assert refinement._validate_and_correct(peak_list, limits) is False
    assert peak_list[0][2] == 0.0

    # Negative gamma SHOULD be corrected to 0
    neg_gam = [45.0, 100.0, 0.1, -0.03]
    peak_list = [neg_gam]
    assert refinement._validate_and_correct(peak_list, limits) is False
    assert peak_list[0][3] == 0.0

    # Small positive values (e.g., 0.0005) should remain untouched
    small = [45.0, 100.0, 0.0005, 0.0003]
    peak_list = [small]
    assert refinement._validate_and_correct(peak_list, limits) is True
    assert peak_list[0][2] == 0.0005
    assert peak_list[0][3] == 0.0003
