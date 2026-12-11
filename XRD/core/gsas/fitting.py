# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""GSAS-II peak fitting and frame-level processing.

Core peak refinement using GSAS-II's 4-stage approach:
area → position → shape → full. Also includes process_frame_batch
which combines integration + fitting in a single worker pass.

Depends on gsas.project (environment, project init) and
gsas.integration (_do_integration).

Author(s): William Gonzalez
"""

import copy
import os
from typing import Any

import numpy as np
import pandas as pd

from XRD.core.data_structures import (
    GSASParams,
    compute_fit_ok,
    extract_peak_esds,
    group_peaks_by_overlap,
)
from XRD.core.gsas.integration import _do_integration
from XRD.core.gsas.project import (
    G2script,
    _setup_worker_environment,
    initialize_project,
    worker_gpx_path,
)
from XRD.core.image_loader import ImageFrameInfo
from XRD.core.logging_config import get_logger
from XRD.core.processing_utils import (
    compute_local_rwp,
    estimate_initial_area,
    estimate_raw_snr,
    extract_peak_results,
    prepare_frame_file,
)
from XRD.core.refinement import _set_gsas_controls, _write_peak_values, perform_accurate_refinement

# Module logger
logger = get_logger(__name__)


def _fit_single_histogram(
    hist_name: str,
    hist_data: dict,
    params: GSASParams,
    reference_peaks: dict | None,
    az_index: int,
    frame_index: int,
    project: Any,
    active_peaks: list[float],
    bootstrap_peaks: list | None = None,
    peak_indices: list[int] | None = None,
    references_d: np.ndarray | None = None,
) -> dict | None:
    """Fit peaks on a single azimuth histogram. Phase 2 core function.

    Args:
        hist_name: GSAS-II histogram name (starts with 'PWDR ')
        hist_data: Full histogram data dict (from integration phase)
        params: GSASParams
        reference_peaks: Reference peak values dict (or None for cold start)
        az_index: Azimuth index
        frame_index: Frame index
        project: Reusable G2Project (created once per worker)
        active_peaks: List of peak positions (2theta)
        bootstrap_peaks: Optional peak values from previous fit on this worker

    Returns:
        dict with frame_index, az_index, peak_results, two_theta, yobs, converged_peaks
        or None on failure
    """
    try:
        # Inject histogram into project
        project.data[hist_name] = hist_data
        histo = project.histogram(hist_name)

        # Set basic refinements
        histo.set_refinements(
            {
                "Limits": params.limits,
                "Background": {"no. coeffs": 6, "type": "chebyschev-1", "refine": True},
            }
        )

        # Initialize focus peaks with a data-derived starting area (C1):
        # GSAS-II's default add_peak(1, ...) is hundreds-to-thousands too small
        # for any real peak, which makes Stage 1 land in the wrong basin for
        # weak peaks (and was the root cause of the broken Austenite reference
        # fits we saw across all 9 datasets in 2026-04-22). Estimate from yobs.
        two_theta_arr = np.asarray(histo.getdata("X"))
        yobs_arr = np.asarray(histo.getdata("Yobs"))
        # active_peaks (positions list) and params.active_peaks (PeakParams list)
        # share the same order and length.
        for peak_obj in params.active_peaks:
            init_area = estimate_initial_area(
                two_theta_arr, yobs_arr, peak_obj.position, peak_obj.limits
            )
            histo.add_peak(init_area, ttheta=peak_obj.position)

        # Initialize background BEFORE setting peak values
        try:
            histo.calc_autobkg(opt=1)
        except Exception as e:
            logger.warning(
                "calc_autobkg(opt=1) failed; falling back to calc_autobkg(1, 9), "
                "which applies a different background model: %s",
                e,
            )
            histo.calc_autobkg(1, 9)

        # Inject starting values (priority: reference > bootstrap > cold)
        if reference_peaks is not None:
            new_peak_list = list(histo.PeakList)

            # Defensive: verify PeakList wasn't corrupted by calc_autobkg
            if len(new_peak_list) < len(active_peaks):
                logger.error(
                    f"PeakList has {len(new_peak_list)} entries but expected {len(active_peaks)}! "
                    f"Re-adding for frame {frame_index} az {az_index}."
                )
                for peak in active_peaks:
                    histo.add_peak(1, ttheta=peak)
                new_peak_list = list(histo.PeakList)

            for peak_index in range(len(active_peaks)):
                if peak_index >= len(new_peak_list):
                    continue

                ref_pos = float(reference_peaks["pos"][peak_index, az_index])
                ref_area = float(reference_peaks["area"][peak_index, az_index])
                ref_sigma = float(reference_peaks["sigma"][peak_index, az_index])
                ref_gamma = float(reference_peaks["gamma"][peak_index, az_index])

                if not all(np.isfinite([ref_pos, ref_area, ref_sigma, ref_gamma])):
                    continue
                if ref_area <= 0 or ref_sigma < 0 or ref_gamma < 0:
                    continue
                if ref_sigma > 100.0 or ref_gamma > 100.0:
                    continue
                new_peak_list[peak_index] = [ref_pos, ref_area, ref_sigma, ref_gamma]

            _write_peak_values(histo, new_peak_list)

        elif bootstrap_peaks is not None:
            # Use previous fit's converged values as starting point
            _write_peak_values(histo, bootstrap_peaks)

        # Staged peak refinement with per-group optimization
        if peak_indices is not None:
            # Peak-split mode: only refine the assigned peak subset
            peak_groups = [peak_indices]
        else:
            peak_groups = group_peaks_by_overlap(
                params.active_peaks,
                reference_peaks=reference_peaks,
                isolate=getattr(params, "isolate_peaks", False),
            )

        # Stage 1: Intensity (area only) — loose scipy, tighter PRISMA thresholds
        _set_gsas_controls(histo, min_dM_M=0.1)
        perform_accurate_refinement(
            histo,
            params,
            1,
            5,
            ref_sequence=[{"area": True, "pos": False, "sig": False, "gam": False}],
            peak_groups=peak_groups,
            thresholds={"area": 0.01},
        )

        # Stage 2: Position — medium scipy, tight PRISMA
        _set_gsas_controls(histo, min_dM_M=0.01)
        perform_accurate_refinement(
            histo,
            params,
            1,
            5,
            ref_sequence=[{"area": False, "pos": True, "sig": False, "gam": False}],
            peak_groups=peak_groups,
            thresholds={"pos": 0.001},
        )

        # Stage 3: Shape (sigma, gamma separately then together) — medium tolerances
        # Isolate peaks for shape refinement: each peak gets its own Jacobian.
        # Area/pos are held fixed, so overlap is already captured by fixed profiles.
        # This prevents coupling between peaks of different intensities that causes
        # weak peaks' sigma/gamma to diverge when grouped with strong peaks.
        shape_groups = [[i] for i in range(len(list(histo.PeakList)))]
        _set_gsas_controls(histo, min_dM_M=0.01, deriv_type="Hessian SVD")
        perform_accurate_refinement(
            histo,
            params,
            1,
            5,
            ref_sequence=[
                {"area": False, "pos": False, "sig": True, "gam": False},
                {"area": False, "pos": False, "sig": False, "gam": True},
                {"area": False, "pos": False, "sig": True, "gam": True},
            ],
            peak_groups=shape_groups,
            thresholds={"sig": 0.01, "gam": 0.01},
        )

        # Stage 4: Full refinement — tight tolerances for final polish.
        # Capture the final-stage rvals (Rwp/GOF) AND sigDict (per-parameter
        # ESDs) for diagnostics. sigDict is the merged result across every
        # per-group call within stage 4 — since stage 4 frees all four
        # params per peak, every peak should appear with all four ESDs.
        _set_gsas_controls(histo, min_dM_M=0.001)
        final_rvals, final_sigDict = perform_accurate_refinement(
            histo,
            params,
            1,
            5,
            ref_sequence=[{"area": True, "pos": True, "sig": True, "gam": True}],
            peak_groups=peak_groups,
            thresholds={"pos": 0.0005, "area": 0.005, "sig": 0.005, "gam": 0.005},
        )

        # Extract powder pattern data
        two_theta_array = np.array(histo.getdata("X"))
        yobs_array = np.array(histo.getdata("Yobs"))
        # Calculated profile + weights for the per-peak local R-factor. getdata
        # may not expose these in every GSAS-II build (or under mocks) → guard
        # and fall back (compute_local_rwp uses Poisson weights when weights is None).
        try:
            ycalc_array = np.array(histo.getdata("Ycalc"))
        except Exception:
            ycalc_array = None
        try:
            weights_array = np.array(histo.getdata("Weights"))
        except Exception:
            weights_array = None

        # Extract peak parameters
        spacing = params.spacing
        az0 = params.azimuths[0]
        # Per-peak ESDs (C4) from final-stage sigDict, indexed parallel to
        # params.active_peaks via extract_peak_esds (sigDict keys 'pos<i>',
        # 'int<i>', 'sig<i>', 'gam<i>' → per-peak {pos, area, sigma, gamma}).
        peak_esds = extract_peak_esds(final_sigDict, len(params.active_peaks))
        snr_threshold = getattr(params, "snr_threshold", 3.0)
        local_rwp_max = getattr(params, "local_rwp_max", None)
        # Per-peak presence/quality flag: pin-at-limit / FWHM bounds /
        # area-near-clamp / area-vs-area_esd detection, with a model-free raw
        # peak-height SNR fallback when no ESD is available, plus a per-peak
        # local R-factor (stored as a diagnostic; gates only when
        # params.local_rwp_max is set).
        peak_list_now = list(histo.PeakList)
        fit_ok_flags: list[float] = []
        raw_snr_flags: list[float] = []
        local_rwp_flags: list[float] = []
        for i, peak_obj in enumerate(params.active_peaks):
            if i >= len(peak_list_now):
                fit_ok_flags.append(float("nan"))
                raw_snr_flags.append(float("nan"))
                local_rwp_flags.append(float("nan"))
                continue
            p = peak_list_now[i]
            ae = peak_esds[i].get("area", float("nan"))
            # Raw SNR is only the fallback for when the area ESD is unavailable.
            if np.isfinite(ae) and ae > 0:
                raw_snr = float("nan")
            else:
                raw_snr = estimate_raw_snr(two_theta_array, yobs_array, peak_obj.limits)
            if ycalc_array is not None:
                local_rwp = compute_local_rwp(
                    two_theta_array,
                    yobs_array,
                    ycalc_array,
                    peak_obj.limits,
                    weights=weights_array,
                )
            else:
                local_rwp = float("nan")
            raw_snr_flags.append(raw_snr)
            local_rwp_flags.append(local_rwp)
            fit_ok_flags.append(
                compute_fit_ok(
                    p[0],
                    p[1],
                    p[2],
                    p[3],
                    peak_obj.limits,
                    area_esd=ae,
                    snr_threshold=snr_threshold,
                    raw_snr=raw_snr,
                    local_rwp=local_rwp,
                    local_rwp_max=local_rwp_max,
                )
            )
        extracted_results = extract_peak_results(
            histo.PeakList,
            frame_index,
            (spacing * az_index) + az0,
            params.wavelength,
            references_d,
            az_index,
            two_theta_array=two_theta_array,
            yobs_array=yobs_array,
            rvals=final_rvals,
            fit_ok_flags=fit_ok_flags,
            esds=peak_esds,
            raw_snr_flags=raw_snr_flags,
            local_rwp_flags=local_rwp_flags,
        )

        # Filter to assigned peaks only (peak-split mode)
        if peak_indices is not None:
            extracted_results = [extracted_results[i] for i in peak_indices]

        # Save converged peaks for bootstrap chain
        converged_peaks = [list(p) for p in histo.PeakList]

        # Clean up: remove histogram from project to prevent memory accumulation
        del project.data[hist_name]

        return {
            "frame_index": frame_index,
            "az_index": az_index,
            "peak_results": extracted_results,
            "two_theta": two_theta_array,
            "yobs": yobs_array,
            "converged_peaks": converged_peaks,
        }

    except Exception as e:
        logger.error(f"Fit failed for frame {frame_index} az {az_index}: {e}")
        # Clean up on failure
        if hist_name in project.data:
            del project.data[hist_name]
        return None


def fit_histogram_batch(
    batch: list[dict],
    *,
    params: GSASParams,
    reference_peaks: dict | None = None,
    references_d: np.ndarray | None = None,
) -> list[dict]:
    """Fit peaks on a batch of histograms. Phase 2 batch wrapper.

    Creates a fresh G2Project per histogram to avoid GSAS-II state corruption.
    Intra-worker bootstrap: first fit seeds subsequent fits when no reference_peaks.

    Args:
        batch: List of histogram data dicts from integration phase
        params: GSASParams
        reference_peaks: Reference peak values (for warm-start). None for cold start.
        references_d: Reference d-spacing array for extract_peak_results
    """
    _setup_worker_environment(G2script)

    # Get MPI communicator for progress pings
    try:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        use_mpi = True
    except (ImportError, RuntimeError):
        use_mpi = False

    active_peaks = params.get_active_peak_positions()

    results = []
    last_converged = None  # Bootstrap chain

    for hist_item in batch:
        # Fresh project per histogram — GSAS-II's internal state corrupts after
        # repeated inject/delete cycles, causing refine_peaks() to silently no-op.
        project = G2script.G2Project(
            newgpx=worker_gpx_path(
                f"fit_{os.getpid()}_{hist_item['frame_index']}_{hist_item['az_index']}.gpx"
            )
        )

        result = _fit_single_histogram(
            hist_item["hist_name"],
            hist_item["hist_data"],
            params,
            reference_peaks,
            hist_item["az_index"],
            hist_item["frame_index"],
            project,
            active_peaks,
            bootstrap_peaks=last_converged if reference_peaks is None else None,
            references_d=references_d,
        )

        if result is not None:
            results.append(result)
            last_converged = result["converged_peaks"]

        # MPI progress ping
        if use_mpi:
            comm.isend(1, dest=0, tag=1)

    return results


def process_frame_batch(
    batch: list[ImageFrameInfo],
    *,
    params: GSASParams,
    reference_peaks: dict | None = None,
    references_d: np.ndarray | None = None,
    peak_indices: list[int] | None = None,
) -> list[dict]:
    """Integrate and fit a batch of frames on a single worker (frame-level dispatch).

    Each frame is fully processed (integration + all azimuth fitting) before
    moving to the next. This avoids the MPI overhead of dispatching individual
    histograms while reusing the same modular _fit_single_histogram() core.

    When peak_indices is provided, only the specified peaks are refined (peak-split
    mode). All peaks are still added to the histogram model, but only the assigned
    subset has its parameters freed during refinement.

    Args:
        batch: List of ImageFrameInfo objects to process
        params: GSASParams
        reference_peaks: Reference peak values dict (warm-start). None for cold start.
        references_d: Reference d-spacing array for strain calculation

    Returns:
        List of per-frame result dicts, same format as _reassemble_frame_results():
            [{'peaks': [DataFrame_per_peak], 'powder': {...}}, ...]
    """
    _setup_worker_environment(G2script)

    try:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        use_mpi = True
    except (ImportError, RuntimeError):
        use_mpi = False

    # Reusable integration project (safe to reuse — no fitting state)
    int_project = None
    cached_controls = None
    cached_masks = None
    active_peaks = params.get_active_peak_positions()
    n_peaks = len(active_peaks)
    params.azimuths[0]

    frame_results = []

    for frame_info in batch:
        frame_index = frame_info.frame_index

        # Phase 1: Integrate this frame (reuse project across batch)
        try:
            actual_file, temp_file = prepare_frame_file(
                frame_info, frame_index, frame_info.file_path
            )

            if int_project is None:
                int_project = G2script.G2Project(
                    newgpx=worker_gpx_path(f"frame_int_{os.getpid()}.gpx")
                )
                image = initialize_project(int_project, params, actual_file)
                cached_controls = copy.deepcopy(image.data["Image Controls"])
                cached_masks = copy.deepcopy(image.data.get("Masks", {}))
                cached_masks.pop("Pmask", None)
            else:
                int_project.add_image(actual_file)
                image = int_project.images()[-1]
                image.data["Image Controls"] = copy.deepcopy(cached_controls)
                if cached_masks:
                    image.data["Masks"] = copy.deepcopy(cached_masks)
                if params.mask_sigma is not None:
                    try:
                        image.GeneratePixelMask()
                    except Exception as e:
                        logger.warning(
                            "Pixel mask generation failed (mask_sigma=%s); integration "
                            "will proceed WITHOUT a pixel mask, so hot pixels/artifacts "
                            "are not masked: %s",
                            params.mask_sigma,
                            e,
                        )

            histograms = _do_integration(image, frame_index)
            if temp_file and os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except Exception as e:
                    logger.debug("Could not remove temp file %s: %s", temp_file, e)
        except Exception as e:
            import traceback

            frame_results.append({"error": f"Frame {frame_index}: {e}\n{traceback.format_exc()}"})
            if use_mpi:
                comm.isend(1, dest=0, tag=1)
            continue

        # Phase 2: Fit all azimuths of this frame sequentially
        # CRITICAL: Fresh fit project per frame. GSAS-II's internal state corrupts
        # after repeated histogram inject/delete cycles on the same project, causing
        # refine_peaks() to silently return unchanged values.
        fit_project = G2script.G2Project(
            newgpx=worker_gpx_path(f"frame_fit_{os.getpid()}_{frame_index}.gpx")
        )

        peak_results: list[list[Any]] = [[] for _ in range(n_peaks)]
        all_yobs = []
        last_two_theta = None
        last_converged = None  # Bootstrap chain within frame

        for hist_item in histograms:
            result = _fit_single_histogram(
                hist_item["hist_name"],
                hist_item["hist_data"],
                params,
                reference_peaks,
                hist_item["az_index"],
                frame_index,
                fit_project,
                active_peaks,
                bootstrap_peaks=last_converged if reference_peaks is None else None,
                peak_indices=peak_indices,
                references_d=references_d,
            )

            if result is not None:
                if peak_indices is not None:
                    # Peak-split: map filtered results back to global peak indices
                    for local_idx, peak_res in enumerate(result["peak_results"]):
                        global_idx = peak_indices[local_idx]
                        peak_results[global_idx].append(peak_res)
                else:
                    for i, peak_res in enumerate(result["peak_results"]):
                        if i < n_peaks:
                            peak_results[i].append(peak_res)
                all_yobs.append(result["yobs"])
                last_two_theta = result["two_theta"]
                last_converged = result["converged_peaks"]

        # Assemble per-frame result (same format as _reassemble_frame_results)
        working_histos = [
            pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            for frames in peak_results
        ]

        powder_data = {}
        if all_yobs and last_two_theta is not None:
            powder_data["two_theta"] = last_two_theta
            powder_data["avg_yobs"] = np.mean(all_yobs, axis=0)
            if getattr(params, "save_full_powder", False):
                powder_data["all_yobs"] = np.stack(all_yobs)

        frame_result: dict[str, Any] = {
            "peaks": working_histos,
            "powder": powder_data,
            "frame_index": frame_index,
            "peak_indices": peak_indices,
        }
        frame_results.append(frame_result)

        # MPI progress ping per frame (not per histogram)
        if use_mpi:
            comm.isend(1, dest=0, tag=1)

    return frame_results
