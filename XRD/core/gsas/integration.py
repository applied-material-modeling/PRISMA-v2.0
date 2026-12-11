# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""GSAS-II 2D-to-1D azimuthal integration.

Handles conversion of 2D diffraction images into 1D histogram patterns
via GSAS-II's integration engine. Depends on gsas.project for project
setup and environment configuration.

Author(s): William Gonzalez
"""

import copy
import os
from typing import Any

import numpy as np

from XRD.core.data_structures import GSASParams
from XRD.core.gsas.project import (
    G2script,
    _setup_worker_environment,
    initialize_project,
    log_frame_error,
    worker_gpx_path,
)
from XRD.core.image_loader import ImageFrameInfo
from XRD.core.logging_config import get_logger
from XRD.core.processing_utils import prepare_frame_file

# Module logger
logger = get_logger(__name__)

# If the GSAS-II image object exposes no per-image cache release, rebuild the
# worker's project every this-many frames so retained detector images don't grow
# with batch size. (Memory-aware batching already bounds batch size; this caps
# per-worker RAM further and is the fallback when clearImageCache is unavailable.)
RECYCLE_EVERY_FRAMES = 100


def _integrate_single_frame(
    file: str,
    params: GSASParams,
    frame_index: int,
    G2script: Any,
    frame_info: ImageFrameInfo | None = None,
) -> list[dict]:
    """Integrate a 2D image into 1D azimuthal histograms (no fitting).

    Phase 1 of the two-phase processing pipeline. Loads an image,
    performs 2D→1D azimuthal integration, and returns histogram data
    dicts that can be pickled and sent to fitting workers.

    Args:
        file: Path to image file
        params: GSAS processing parameters
        frame_index: Frame number
        G2script: GSAS-II scriptable module
        frame_info: Optional ImageFrameInfo for multi-frame files

    Returns:
        List of dicts, one per azimuth bin:
            {'frame_index': int, 'az_index': int,
             'hist_name': str, 'hist_data': dict}
    """
    # Handle multi-frame file extraction if needed
    actual_file, temp_file = prepare_frame_file(frame_info, frame_index, file)

    # Initialize GSAS project and load image
    project = G2script.G2Project(newgpx=f"{params.filename()}-Int-Frame{frame_index}.gpx")
    image = initialize_project(project, params, actual_file)

    # Perform 2D to 1D integration
    try:
        az_map = image.IntThetaAzMap()
        az_histos = image.Integrate(ThetaAzimMap=az_map)
    except Exception as e:
        log_frame_error(frame_index, f"Integration failed: {e}")
        raise

    # Extract histogram data dicts (picklable)
    histogram_data = []
    for i, histo in enumerate(az_histos):
        histogram_data.append(
            {
                "frame_index": frame_index,
                "az_index": i,
                "hist_name": histo.name,
                "hist_data": histo.data,  # Pure Python dict with numpy arrays — picklable
            }
        )

    # Cleanup
    if temp_file and os.path.exists(temp_file):
        try:
            os.remove(temp_file)
        except Exception as e:
            logger.warning(f"Could not remove temp file {temp_file}: {e}")

    return histogram_data


def _do_integration(image: Any, frame_index: int, slim: bool = False) -> list[dict]:
    """Perform 2D→1D integration on an already-initialized image.

    Args:
        image: GSAS-II image object (already has controls, mask, calibration)
        frame_index: Frame number for labeling
        slim: If True, return only two_theta/intensity arrays (for integration-only).
              If False, return full histo.data dict (needed for fitting).

    Returns:
        List of dicts, one per azimuth bin.
    """
    az_map = image.IntThetaAzMap()
    az_histos = image.Integrate(ThetaAzimMap=az_map)

    histogram_data = []
    for i, histo in enumerate(az_histos):
        if slim:
            entry = {
                "frame_index": frame_index,
                "az_index": i,
                "two_theta": np.array(histo.getdata("X")),
                "intensity": np.array(histo.getdata("Yobs")),
            }
        else:
            entry = {
                "frame_index": frame_index,
                "az_index": i,
                "hist_name": histo.name,
                "hist_data": histo.data,
            }
        histogram_data.append(entry)
    return histogram_data


def integrate_batch(batch: list[ImageFrameInfo], *, params: GSASParams, slim: bool = False) -> dict:
    """Integrate a batch of frames on a single worker. Phase 1 batch wrapper.

    Creates ONE GSAS-II project per worker and reuses it across all frames
    in the batch. The first frame gets full initialization (loadControls);
    subsequent frames copy cached controls. Each integrated image is released
    afterwards (per-image cache clear if available, else periodic project
    rebuild) so per-worker memory does not grow with batch size.

    Args:
        batch: Frames to integrate on this worker.
        params: Processing parameters.
        slim: If True, return only two_theta/intensity per azimuth (the
              integration-only path — smaller & faster; consumed by
              ``_extract_powder_data``). Keep False when the histograms feed
              downstream fitting (which needs the full histogram dict).

    Returns dict with 'histograms' (flat list of histogram data dicts) and
    'errors' (list of error strings for failed frames).
    """
    try:
        _setup_worker_environment(G2script)
    except Exception as e:
        return {"histograms": [], "errors": [f"Worker setup failed: {e}"]}

    # Get MPI communicator for progress pings
    try:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        use_mpi = True
    except (ImportError, RuntimeError):
        use_mpi = False

    project = None
    cached_controls = None
    cached_masks = None
    all_histograms = []
    errors = []

    for frame_pos, frame_info in enumerate(batch):
        try:
            actual_file, temp_file = prepare_frame_file(
                frame_info, frame_info.frame_index, frame_info.file_path
            )

            if project is None:
                project = G2script.G2Project(newgpx=worker_gpx_path(f"integrate_{os.getpid()}.gpx"))
                image = initialize_project(project, params, actual_file)
                cached_controls = copy.deepcopy(image.data["Image Controls"])
                cached_masks = copy.deepcopy(image.data.get("Masks", {}))
                cached_masks.pop("Pmask", None)
            else:
                project.add_image(actual_file)
                image = project.images()[-1]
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

            histograms = _do_integration(image, frame_info.frame_index, slim=slim)
            all_histograms.extend(histograms)

            # Release the just-integrated image so per-worker RAM does not grow
            # with batch size (GSAS-II otherwise retains every added image).
            # Prefer a cheap per-image cache clear; if unavailable, periodically
            # rebuild the project to drop retained images.
            released = False
            clear = getattr(image, "clearImageCache", None)
            if callable(clear):
                try:
                    clear()
                    released = True
                except Exception:
                    released = False
            if not released and (frame_pos + 1) % RECYCLE_EVERY_FRAMES == 0:
                project = None  # next frame rebuilds a fresh project (re-inits controls)

            if temp_file and os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except Exception as e:
                    logger.debug("Could not remove temp file %s: %s", temp_file, e)

        except Exception as e:
            import traceback as _tb

            # Include the exception TYPE and the deepest traceback location in the
            # returned error, not just str(e). A bare str() can be cryptic (e.g.
            # KeyError('size')) and the traceback goes only to a per-worker file,
            # so without this the main run log can't explain the failure.
            tb_lines = _tb.format_exc().strip().splitlines()
            where = tb_lines[-2].strip() if len(tb_lines) >= 2 else ""
            errors.append(
                f"Frame {frame_info.frame_index}: {type(e).__name__}: {e}"
                + (f" [{where}]" if where else "")
            )
            logger.error(
                f"Integration failed for frame {frame_info.frame_index}: {e}\n{_tb.format_exc()}"
            )

        # MPI progress ping
        if use_mpi:
            comm.isend(1, dest=0, tag=1)

    return {"histograms": all_histograms, "errors": errors}
