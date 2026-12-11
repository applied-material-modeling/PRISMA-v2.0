# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Refinement Logic
================
Core logic for GSAS-II peak refinement.

Extracted from gsas_processing.py.
"""

import atexit
import logging
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any

# Module logger
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared timeout executor
#
# Peak refinement wraps each GSAS-II refine_peaks() call in a worker thread so a
# hung call can be abandoned after a timeout. Creating a fresh ThreadPoolExecutor
# for every call is wasteful: _safe_refine runs once per peak-group per iteration
# per stage per azimuth per frame, so a single fit can spin up and tear down
# thousands of one-shot thread pools. Instead, reuse one single-worker executor
# per process, created lazily on first use and cleaned up at interpreter exit.
# ---------------------------------------------------------------------------
_REFINE_EXECUTOR: ThreadPoolExecutor | None = None


def _get_refine_executor() -> ThreadPoolExecutor:
    """Return the per-process refinement timeout executor, creating it on demand."""
    global _REFINE_EXECUTOR
    if _REFINE_EXECUTOR is None:
        _REFINE_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prisma-refine")
        atexit.register(_shutdown_refine_executor)
    return _REFINE_EXECUTOR


def _reset_refine_executor() -> None:
    """Abandon the current executor (its worker may be stuck on a hung refine).

    The next _get_refine_executor() call creates a fresh one, so a single timed-out
    refinement never blocks the refinements that follow it.
    """
    global _REFINE_EXECUTOR
    old, _REFINE_EXECUTOR = _REFINE_EXECUTOR, None
    if old is not None:
        old.shutdown(wait=False)


def _shutdown_refine_executor() -> None:
    """atexit hook: tear down the shared executor without blocking on a hung call."""
    global _REFINE_EXECUTOR
    old, _REFINE_EXECUTOR = _REFINE_EXECUTOR, None
    if old is not None:
        old.shutdown(wait=False)


def _set_gsas_controls(
    histo: Any, min_dM_M: float = 0.001, deriv_type: str = "analytic Hessian"
) -> None:
    """Tune GSAS-II solver settings before a refinement stage.

    Modifies the project Controls dict that refine_peaks() reads internally.
    See GSASIIscriptable.py line 4218 and GSASIIpwd.py DoPeakFit for usage.

    Args:
        histo: GSAS-II histogram object (has .proj attribute)
        min_dM_M: Convergence tolerance (maps to scipy ftol).
            Larger = fewer iterations. Range: 0.0001 (strict) to 1.0 (single cycle).
        deriv_type: Solver algorithm. Options: 'analytic Hessian' (default),
            'Hessian SVD' (most robust), 'analytic Jacobian', 'numeric'.
    """
    controls = histo.proj.data.setdefault("Controls", {}).setdefault("data", {})
    controls["min dM/M"] = min_dM_M
    controls["deriv type"] = deriv_type


def perform_fast_refinement(histo: Any, peak_ref: dict[str, bool]) -> bool:
    """
    Perform quick peak refinement optimized for speed with basic validation.

    Args:
        histo: GSAS-II histogram object
        peak_ref: Dictionary of flags for peak refinement (area, pos, sig, gam)
    """
    try:
        histo.set_peakFlags(**peak_ref)
        histo.refine_peaks(mode="hold")
        return True

    except Exception as e:
        logger.warning(f"Fast refinement failed: {e}")
        return False


def perform_accurate_refinement(
    histo: Any,
    params: Any,
    min_iterations: int = 0,
    max_iterations: int = 5,
    ref_sequence: list[dict[str, bool]] | None = None,
    peak_groups: list[list[int]] | None = None,
    thresholds: dict[str, float] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """
    Perform detailed iterative peak refinement with convergence detection and validation.

    When peak_groups is provided, peaks are refined group-by-group instead of all at once.
    All peaks remain in the histogram (contributing to the model), but only the active
    group's parameters are free during each refine_peaks() call. This reduces the
    Jacobian matrix from O(N_total²) to O(N_group²) per call.

    Args:
        histo: GSAS-II histogram object
        params: GSASParams object (must provide limits)
        min_iterations: Minimum number of refinement loops
        max_iterations: Maximum number of refinement loops per step
        ref_sequence: List of peak refinement flags for each step
        peak_groups: Optional list of peak index groups (from group_peaks_by_overlap).
            Each group is a list of peak indices to refine together.
            If None, all peaks are refined simultaneously (original behavior).
        thresholds: Optional dict of per-parameter convergence thresholds.
            Keys: 'pos' (absolute deg), 'area'/'sig'/'gam' (relative).
            Overrides defaults for specified keys only. Use looser values
            for early stages, tight values for final polish.

    Returns:
        (last_rvals, last_sigDict) — the most-recent r-factor dict and the
        merged per-parameter ESD dict from the final stage's refine_peaks
        calls. Either may be None / empty if no successful refinement ran.
        Callers typically only consume the FINAL stage's return (i.e., when
        all parameters are free) since earlier stages have incomplete ESDs.
    """
    if ref_sequence is None:
        ref_sequence = [{"area": True, "pos": True, "sig": True, "gam": True}]

    # Per-peak position limits (from PeakParams.limits)
    peak_limits = None
    if hasattr(params, "active_peaks") and params.active_peaks:
        peak_limits = [p.limits for p in params.active_peaks]

    # Internal helper for safe refinement with optional per-group targeting
    def _safe_refine(
        flags: dict[str, bool], peaklist: list[int] | None = None
    ) -> tuple[bool, dict[str, Any] | None, dict[str, Any] | None]:
        """
        Helper function for safe peak refinement with timeout protection.
        Wraps the GSAS refinement call in a thread to prevent infinite hangs.

        Args:
            flags: Dict of parameter refinement flags (area, pos, sig, gam).
            peaklist: Optional list of peak indices to refine. If provided,
                all other peaks are held fixed during this call.

        Returns:
            (success: bool, rvals: dict | None, sigDict: dict | None)
            - rvals: GSAS-II's r-factor dict {'Rwp': %, 'GOF': reduced chi²}
              from refine_peaks() result[3].
            - sigDict: GSAS-II's per-parameter ESD dict from result[0],
              keyed by 'pos<i>'/'int<i>'/'sig<i>'/'gam<i>'. Only contains
              parameters that were varied in THIS call (incremental).
            Either may be None if the refinement failed, timed out, or
            returned no result.
        """

        def do_refine() -> tuple[bool, dict[str, Any] | None, dict[str, Any] | None]:
            try:
                if peaklist is not None:
                    # Clear all flags, then enable only for this group
                    histo.set_peakFlags(area=False, pos=False, sig=False, gam=False)
                    histo.set_peakFlags(peaklist=peaklist, **flags)
                else:
                    histo.set_peakFlags(**flags)
                # refine_peaks returns DoPeakFit's 8-tuple:
                # (sigDict, result, sig, Rvals, varyList, parmDict, fullvaryList, badVary)
                # or None when DoPeakFit fails early.
                result = histo.refine_peaks(mode="hold")
                rvals = None
                sigDict = None
                # Defensive: tests mock refine_peaks and may return MagicMock,
                # whose len() raises TypeError. Only extract from a genuine
                # list/tuple with a dict at the expected index.
                if isinstance(result, list | tuple):
                    if len(result) > 0 and isinstance(result[0], dict):
                        sigDict = result[0]
                    if len(result) > 3 and isinstance(result[3], dict):
                        rvals = result[3]
                return True, rvals, sigDict
            except Exception as e:
                logger.warning(f"Refinement failed: {e}")
                return False, None, None

        # Timeout protection (600s = 10 minutes) using the shared per-process
        # executor. On a timeout the worker thread is stuck on the hung refine, so
        # abandon that executor (non-blocking) and let the next call get a fresh
        # one — preserving the original "a timeout doesn't stall later calls"
        # behavior without creating a thread pool per call.
        executor = _get_refine_executor()
        future = executor.submit(do_refine)
        try:
            return future.result(timeout=600)
        except FuturesTimeoutError:
            logger.warning("Refinement exceeded 10 minute timeout - skipping")
            _reset_refine_executor()
            return False, None, None

    # Track most-recent r-factors AND per-parameter ESDs across all
    # stages/iterations for final reporting. Per-group calls overwrite
    # rvals per call (last group wins), which is fine since we only persist
    # the final-stage value. sigDicts MERGE: each per-group call returns
    # only the parameters varied in that call, so dict.update() accumulates
    # ESDs from every group's contribution within a stage.
    last_rvals: dict[str, Any] | None = None
    last_sigDict: dict[str, Any] = {}

    # Main refinement loop
    for step_idx, flags in enumerate(ref_sequence):
        active_params = [k for k, v in flags.items() if v]
        group_info = f" ({len(peak_groups)} groups)" if peak_groups else ""
        logger.info(
            f"  Refinement step {step_idx + 1}/{len(ref_sequence)}: "
            f"refining [{', '.join(active_params) or 'none (bkg only)'}]{group_info}"
        )

        previous_params = [p.copy() for p in histo.PeakList]
        logger.info(f"    Before: {_format_peak_params(previous_params)}")

        for iteration in range(max_iterations):
            # Run refinement — either per-group or all-at-once
            if peak_groups and len(peak_groups) > 1:
                # Per-group refinement: smaller Jacobian per call
                all_success = True
                for group in peak_groups:
                    success, rvals, sigDict = _safe_refine(flags, peaklist=group)
                    if rvals is not None:
                        last_rvals = rvals
                    if sigDict:
                        last_sigDict.update(sigDict)
                    if not success:
                        logger.warning(
                            f"    Group {group} refinement failed at step {step_idx + 1}, iter {iteration + 1}"
                        )
                        all_success = False
                if not all_success:
                    break
            else:
                # Single group or no groups: refine all together (original behavior)
                success, rvals, sigDict = _safe_refine(flags)
                if rvals is not None:
                    last_rvals = rvals
                if sigDict:
                    last_sigDict.update(sigDict)
                if not success:
                    logger.warning(
                        f"    Refinement failed at step {step_idx + 1}, iter {iteration + 1}"
                    )
                    break

            # Check convergence — read PeakList as a mutable copy
            current_params = list(histo.PeakList)
            logger.info(f"    Iter {iteration + 1}: {_format_peak_params(current_params)}")

            # Physical validation — correct in-place then reassign to persist
            # (histo.PeakList returns a copy; modifying it without reassignment has no effect)
            if not _validate_and_correct(current_params, params.limits, peak_limits):
                _write_peak_values(histo, current_params)

            # Convergence check
            changes = _calculate_parameter_changes(previous_params, current_params)
            is_converged = True

            # Thresholds for convergence — defaults can be overridden per-stage
            # Keys must match flag names: 'sig' and 'gam' (not 'sigma'/'gamma')
            effective_thresholds = {"pos": 0.001, "area": 0.01, "sig": 0.01, "gam": 0.01}
            if thresholds:
                effective_thresholds.update(thresholds)

            # Check if any flagged parameter changed more than threshold
            for peak_idx, peak_changes in enumerate(changes):
                for param, change in peak_changes.items():
                    threshold = effective_thresholds.get(param, 1.0)
                    is_active = flags.get(param, False)
                    if is_active and change > threshold:
                        is_converged = False
                        logger.info(
                            f"    Peak {peak_idx} {param}: change={change:.6f} > threshold={threshold} (not converged)"
                        )

            if is_converged and iteration >= min_iterations:
                logger.info(f"    Converged after {iteration + 1} iterations")
                break

            if iteration == max_iterations - 1:
                logger.info(f"    Hit max_iterations ({max_iterations}) without convergence")

            previous_params = [p.copy() for p in current_params]

    # Final cleanup/validation — must reassign to persist corrections
    final_params = list(histo.PeakList)
    if not _validate_and_correct(final_params, params.limits, peak_limits):
        _write_peak_values(histo, final_params)
    logger.info(f"  Final values: {_format_peak_params(histo.PeakList)}")

    return last_rvals, last_sigDict


def _write_peak_values(histo: Any, peak_list: list[Any]) -> None:
    """Write corrected peak values back to GSAS-II's internal data.

    PeakList is a read-only property returning copies via [::2] slicing.
    To persist changes, write directly to the internal 8-element format:
    [pos, pos_flag, area, area_flag, sig, sig_flag, gam, gam_flag]
    """
    internal = histo.data["Peak List"]["peaks"]
    for i, peak in enumerate(peak_list):
        internal[i][0] = peak[0]  # pos
        internal[i][2] = peak[1]  # area
        internal[i][4] = peak[2]  # sigma
        internal[i][6] = peak[3]  # gamma


def _format_peak_params(peak_list: list[Any]) -> str:
    """Format PeakList for readable log output."""
    parts = []
    for i, peak in enumerate(peak_list):
        if len(peak) >= 4:
            parts.append(
                f"P{i}[pos={peak[0]:.4f} area={peak[1]:.2f} sig={peak[2]:.4f} gam={peak[3]:.4f}]"
            )
        else:
            parts.append(f"P{i}{list(peak)}")
    return " ".join(parts)


def _validate_and_correct(
    peak_list: list[Any],
    limits: tuple[float, float],
    peak_limits: list[tuple[float, float]] | None = None,
) -> bool:
    """Validate and correct all peak parameters to physically reasonable values.

    Scriptable PeakList format: [pos, area, sigma, gamma]
    Indices: pos=0, area=1, sigma=2, gamma=3

    Args:
        peak_list: List of [pos, area, sigma, gamma] for each peak.
        limits: Global 2-theta limits (min, max) as fallback.
        peak_limits: Optional list of per-peak (min, max) position bounds.
            If provided, each peak is clipped to its own limits instead of global.

    Returns True if all parameters were valid, False if corrections were needed.
    """
    had_corrections = False
    for i, peak in enumerate(peak_list):
        pos = peak[0]
        area = peak[1]
        sigma = peak[2]
        gamma = peak[3]

        if area < 0:
            peak[1] = 0.1
            logger.debug(f"  Corrected peak {i} area: {area:.4f} -> 0.1")
            had_corrections = True

        if sigma < 0:
            peak[2] = 0.0
            logger.debug(f"  Corrected peak {i} sigma: {sigma:.6f} -> 0.0")
            had_corrections = True

        if gamma < 0:
            peak[3] = 0.0
            logger.debug(f"  Corrected peak {i} gamma: {gamma:.6f} -> 0.0")
            had_corrections = True

        # Use per-peak limits if available, otherwise fall back to global
        lo, hi = peak_limits[i] if peak_limits and i < len(peak_limits) else limits
        if pos < lo:
            peak[0] = lo
            logger.debug(
                f"  Corrected peak {i} position: {pos:.4f} -> {lo:.4f} (below lower limit)"
            )
            had_corrections = True
        elif pos > hi:
            peak[0] = hi
            logger.debug(
                f"  Corrected peak {i} position: {pos:.4f} -> {hi:.4f} (above upper limit)"
            )
            had_corrections = True

    return not had_corrections


def _calculate_parameter_changes(
    old_params: list[Any], new_params: list[Any]
) -> list[dict[str, float]]:
    """Calculate relative changes in parameters for convergence detection.

    Scriptable PeakList format: [pos, area, sigma, gamma]
    Indices: pos=0, area=1, sigma=2, gamma=3
    """
    if not old_params or not new_params:
        return []

    changes = []
    for old, new in zip(old_params, new_params, strict=False):
        peak_changes = {}

        # Position diff (absolute for position) - index 0
        peak_changes["pos"] = abs(new[0] - old[0])

        # Relative changes for others (absolute change when near-zero to avoid
        # false convergence — Bug A10: returning 0 when old is near-zero caused
        # parameters starting at 0.0 to be declared converged immediately)
        # Area - index 1
        if abs(old[1]) > 1e-10:
            peak_changes["area"] = abs((new[1] - old[1]) / old[1])
        else:
            peak_changes["area"] = abs(new[1] - old[1])

        # Sigma (key must be 'sig' to match flags) - index 2
        if abs(old[2]) > 1e-10:
            peak_changes["sig"] = abs((new[2] - old[2]) / old[2])
        else:
            peak_changes["sig"] = abs(new[2] - old[2])

        # Gamma (key must be 'gam' to match flags) - index 3
        if abs(old[3]) > 1e-10:
            peak_changes["gam"] = abs((new[3] - old[3]) / old[3])
        else:
            peak_changes["gam"] = abs(new[3] - old[3])

        changes.append(peak_changes)
    return changes
