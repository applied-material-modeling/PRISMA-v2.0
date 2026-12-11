# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""GSAS-II project setup, environment configuration, and masking.

This is the leaf module in the gsas/ subpackage — no internal dependencies.
Provides GSAS-II project initialization, HPC environment setup, mask
application, and worker configuration.

Author(s): William Gonzalez
"""

import logging
import os
import sys
import tempfile
import time
from typing import Any

import numpy as np

from XRD.core.exceptions import GSASProcessingError
from XRD.core.logging_config import get_logger

# Module logger
logger = get_logger(__name__)


# ================== LOGGING UTILITY ==================


def log_frame_error(frame_index: int, error: object) -> None:
    """Log frame error with clear prefix for easy grepping."""
    try:
        logger.error(f"FRAME_ERROR: Frame {frame_index} - {error}")
    except NameError:
        print(f"FRAME_ERROR: Frame {frame_index} - {error}", file=sys.stderr, flush=True)


# ================== GSAS-II IMPORT ==================

# Import G2script - try shortcut first (local GUI setup), fallback to direct import (HPC)
# During PyInstaller build, GSAS-II may not be available - this is OK
# At runtime, we'll check again and provide helpful error
G2script: Any = None
_gsas_import_error = None

try:
    import G2script  # type: ignore[no-redef]  # GUI-installed shortcut (local setups)
except ImportError:
    try:
        # Direct import for headless/HPC setups.
        from GSASII import GSASIIscriptable as G2script  # type: ignore[no-redef]
    except ImportError as e:
        # GSAS-II is not importable right now. Do NOT fail at import time: the GUI
        # (e.g. the Data Analyzer), many tools, and the test suite do not need
        # GSAS-II, and the PyInstaller build legitimately imports this module before
        # GSAS-II is available. Record the error and defer the hard failure to the
        # point of use via _check_gsas_available(), which raises a catchable
        # GSASProcessingError. This replaces an import-time sys.exit(1) that made the
        # whole app (GUI included) unable to even start without GSAS-II installed.
        _gsas_import_error = e
        logger.warning(
            "GSAS-II not importable at startup (%s). PRISMA will still run; any "
            "processing/fitting step will raise a clear, catchable error if attempted. "
            "To enable GSAS-II, set GSAS2DIR or run "
            "'python XRD/initialize_gsas_headless.py <path>'. See https://gsas-ii.readthedocs.io/",
            e,
        )


#: Actionable message shown whenever GSAS-II cannot be imported at runtime.
_GSAS_UNAVAILABLE_MSG = (
    "GSAS-II is not available (could not import G2script / GSASII). PRISMA requires "
    "GSAS-II to process data. For the packaged app this means the build did not bundle "
    "GSAS-II (rebuild with Python 3.13 so the cp313 GSAS-II binaries are included); from "
    "source, install GSAS-II or configure its path. See https://gsas-ii.readthedocs.io/"
)


def _check_gsas_available() -> None:
    """
    Check if GSAS-II is available at runtime.

    Called when GSAS-II functions are actually needed (not during import). Raises
    a normal exception (NOT ``sys.exit``) so the failure is catchable and reported
    by callers. This matters in worker processes: a ``SystemExit`` there is a
    ``BaseException`` that escapes ``except Exception`` guards and silently unwinds
    the whole run; a real exception is caught by ``integrate_batch`` and surfaced
    as an integration error instead.

    Raises:
        GSASProcessingError: if GSAS-II (``G2script``) could not be imported.
    """
    if G2script is None:
        logger.error("ERROR: GSAS-II not found! %s", _GSAS_UNAVAILABLE_MSG)
        raise GSASProcessingError(_GSAS_UNAVAILABLE_MSG)


def is_gsas_available() -> bool:
    """Return True if GSAS-II imported successfully (non-raising, for preflight checks)."""
    return G2script is not None


# ================== PERFORMANCE CONFIGURATION ==================


def calculate_gsas_performance_config(
    memory_gb: float | None = None, cpu_cores: int | None = None
) -> dict[str, Any]:
    """
    Calculate GSAS-II performance parameters without setting global state.

    Args:
        memory_gb: Available memory in GB (auto-detected if None)
        cpu_cores: Number of CPU cores (auto-detected if None)

    Returns:
        Dict with optimal configuration parameters
    """
    import psutil

    if memory_gb is None:
        memory_gb = psutil.virtual_memory().total / (1024**3)

    if cpu_cores is None:
        cpu_cores = os.cpu_count() or 1

    # Optimize blkSize based on memory and CPU characteristics
    if memory_gb >= 64:  # High-memory HPC node
        optimal_blksize = 2**9  # 512
    elif memory_gb >= 32:  # Medium-memory system
        optimal_blksize = 2**8  # 256
    elif memory_gb >= 16:  # Standard workstation
        optimal_blksize = 2**7  # 128 (default)
    else:  # Low-memory system
        optimal_blksize = 2**6  # 64

    # Calculate optimal cores
    optimal_cores = max(1, int(cpu_cores * 0.75))

    logger.info("GSAS-II Performance Configuration:")
    logger.info(f"   Memory: {memory_gb:.1f} GB")
    logger.info(f"   CPU cores: {cpu_cores}")
    logger.info(f"   Optimal blkSize: {optimal_blksize} (2^{optimal_blksize.bit_length()-1})")
    logger.info(f"   Optimal cores: {optimal_cores}")

    return {
        "blkSize": optimal_blksize,
        "memory_gb": memory_gb,
        "cpu_cores": cpu_cores,
        "multiprocessing_cores": optimal_cores,
    }


# Get GSAS optimization info without applying globally
_gsas_optimization_info = calculate_gsas_performance_config()


def setup_hpc_environment() -> None:
    """
    Configure environment variables for optimal HPC performance.

    Sets up thread management, BLAS optimization, and network configuration.
    """
    # Prevent thread oversubscription (critical for HPC nodes)
    thread_vars = {
        "OMP_NUM_THREADS": "1",  # OpenMP threads
        "MKL_NUM_THREADS": "1",  # Intel MKL threads
        "OPENBLAS_NUM_THREADS": "1",  # OpenBLAS threads
        "NUMEXPR_NUM_THREADS": "1",  # NumExpr threads
        "VECLIB_MAXIMUM_THREADS": "1",  # macOS Accelerate
    }

    logger.info("HPC Environment Configuration:")
    for var, value in thread_vars.items():
        old_value = os.environ.get(var, "not set")
        os.environ[var] = value
        logger.info(f"   {var}: {old_value} -> {value}")

    # Configure NumPy to use optimal BLAS
    try:
        import numpy as np

        np.show_config()
        logger.info(f"   NumPy BLAS: {_detect_blas_library()}")
    except Exception:
        logger.warning("   NumPy BLAS: detection failed")


def _detect_blas_library() -> str:
    """Detect which BLAS library NumPy is using."""
    try:
        import numpy as np

        config = np.show_config()

        if "mkl" in str(config).lower():
            return "Intel MKL (optimal)"
        elif "openblas" in str(config).lower():
            return "OpenBLAS (good)"
        elif "accelerate" in str(config).lower():
            return "macOS Accelerate (good)"
        elif "blas" in str(config).lower():
            return "Generic BLAS (basic)"
        else:
            return "Unknown BLAS library"
    except Exception:
        return "BLAS detection failed"


def optimize_numpy_performance() -> None:
    """
    Optimize NumPy performance for scientific computing.

    Configures BLAS/LAPACK settings and validates performance.
    """
    logger.info("NumPy Performance Optimization:")

    # Detect BLAS library
    blas_lib = _detect_blas_library()
    logger.info(f"   BLAS Library: {blas_lib}")

    # Check for multithreading capability
    try:
        from threadpoolctl import threadpool_info

        pools = threadpool_info()

        blas_threads = 0
        for pool in pools:
            if pool.get("api") in ["blas", "lapack"]:
                blas_threads += pool.get("num_threads", 0)

        logger.info(f"   BLAS/LAPACK threads: {blas_threads}")

        if blas_threads > 1:
            logger.warning("   Warning: Multi-threaded BLAS detected")
            logger.warning("   For HPC use, set thread environment variables to 1")

    except ImportError:
        logger.debug("   Thread info: Install 'threadpoolctl' for detailed analysis")

    # Basic performance validation
    try:
        test_size = 1000
        test_array = np.random.random((test_size, test_size)).astype(np.float32)

        start = time.time()
        _ = np.dot(test_array, test_array)
        elapsed = time.time() - start

        if elapsed <= 0 or elapsed < 1e-6:
            logger.debug("   Matrix mult performance: Too fast to measure reliably")
            logger.debug("   (Timing measurement < 1 microsecond - benchmark skipped)")
        else:
            operations = test_size**3
            gflops = operations / elapsed / 1e9

            logger.info(f"   Matrix mult performance: {gflops:.1f} GFLOPS")

            if gflops > 50:
                logger.info("   Excellent NumPy performance")
            elif gflops > 20:
                logger.info("   Good NumPy performance")
            elif gflops > 5:
                logger.info("   Fair NumPy performance - consider BLAS optimization")
            else:
                logger.warning("   Poor NumPy performance - BLAS configuration needed")

    except Exception as e:
        logger.warning(f"   Performance benchmark failed: {e}")
        logger.debug("   (Benchmark skipped - module import will continue)")


# Initialize HPC environment on import — sets thread-count env vars to prevent
# BLAS oversubscription across parallel workers (functional, must run early).
#
# optimize_numpy_performance() is deliberately NOT called here. It only logs
# diagnostics and ran a 1000x1000 matmul benchmark + BLAS probe on every app
# startup AND in every spawned worker process, for no functional effect. It
# remains importable so a diagnostics tool can call it explicitly.
setup_hpc_environment()

# Performance monitoring status
try:
    import performance_monitor  # noqa: F401  (optional-dependency availability probe)

    logger.info("Performance monitoring enabled")
    _performance_monitoring_available = True
except ImportError:
    logger.debug("Performance monitoring disabled (performance_monitor.py not found)")
    _performance_monitoring_available = False


# ================== MASKING & PROJECT SETUP ==================


def _apply_masks(image: Any, params: Any) -> None:
    """Apply masks to image before integration.

    Steps (cumulative):
      1. Load .immask file if provided (beam stop, detector edges)
      2. Apply intensity thresholds if set
      3. Run GeneratePixelMask (hot pixel detection) if mask_sigma set
    """
    # Step 1: load a predefined .immask file — apply only the "simple" mask types
    # (Points, Rings, Arcs). Polygon/Frame masks are deliberately dropped: GSAS-II
    # issue #315 (polymask) produces incorrect masks for our detector images, and a
    # file-loaded Pmask may not match the current image dimensions. We pass
    # ignoreThreshold=True so loadMasks() does NOT read the file's Thresholds:
    # GSAS-II's default (ignoreThreshold=False) actually READS them (its docstring
    # claims otherwise, but readMasks does copy them), which would silently
    # override the recipe's intensity-threshold settings. With ignoreThreshold=True
    # the threshold step below (params.mask_threshold_*) stays in full control.
    # This lets a user-supplied mask (e.g. a beam-stop / detector-artifact point
    # mask) be applied automatically, without re-creating it by hand each run.
    if params.mask_file and os.path.exists(params.mask_file):
        try:
            if "Masks" not in image.data:
                image.initMasks()
            image.loadMasks(params.mask_file, ignoreThreshold=True)
            loaded = image.data.get("Masks", {})
            dropped = [f"{k}({len(loaded[k])})" for k in ("Polygons", "Frames") if loaded.get(k)]
            for k in ("Polygons", "Frames"):
                loaded[k] = []
            loaded.pop("Pmask", None)  # file-loaded Pmask may mismatch image dimensions
            image.data["Masks"] = loaded
            n_pts = len(loaded.get("Points", []))
            if dropped:
                logger.warning(
                    "Loaded mask file %s (%d point mask(s)); skipped unsupported "
                    "polygon/frame masks (GSAS-II #315): %s",
                    params.mask_file,
                    n_pts,
                    ", ".join(dropped),
                )
            else:
                logger.info("Loaded mask file %s (%d point mask(s))", params.mask_file, n_pts)
        except Exception as e:
            logger.warning(
                "Could not load mask file %s: %s. Continuing without it.", params.mask_file, e
            )

    # Step 2–3: threshold and/or pixel masking on top
    masks = image.data.get("Masks", {})

    if params.mask_threshold_min is not None or params.mask_threshold_max is not None:
        existing = masks.get("Thresholds", [(0, 1e9), [0, 1e9]])
        lo = params.mask_threshold_min if params.mask_threshold_min is not None else existing[1][0]
        hi = params.mask_threshold_max if params.mask_threshold_max is not None else existing[1][1]
        masks["Thresholds"] = [existing[0], [lo, hi]]
        logger.info(f"Mask thresholds: [{lo}, {hi}]")

    if params.mask_sigma is not None:
        if "SpotMask" not in masks:
            masks["SpotMask"] = {}
        masks["SpotMask"]["esdMul"] = [params.mask_sigma, True]
        image.data["Masks"] = masks
        try:
            image.GeneratePixelMask()
            logger.info(f"GeneratePixelMask (sigma={params.mask_sigma}): applied")
        except Exception as e:
            logger.warning(f"GeneratePixelMask failed: {e}. Continuing without pixel mask.")
    else:
        image.data["Masks"] = masks


def initialize_project(project: Any, params: Any, file: str) -> Any:
    """Initialize GSAS-II project with image and controls."""
    project.add_image(file)
    image = project.images()[0]

    image.loadControls(params.control_file)
    image.setControl("pixelSize", list(params.pixel_size))
    image.setControl("IOtth", [params.limits[0] - 1, params.limits[1] + 1])
    image.setControl("outChannels", 2500)

    if params.total_angle() < 360:
        image.setControl("fullIntegrate", False)
        image.setControl("LRazimuth", params.azimuths)
    image.setControl("outAzimuths", int(params.total_angle() / params.spacing))

    _apply_masks(image, params)

    return image


# ================== WORKER SETUP ==================


def worker_gpx_path(name: str) -> str:
    """Return a cross-platform scratch path for a per-worker GSAS-II .gpx file.

    GSAS-II must write its project (.gpx) file to disk. Callers namespace ``name``
    by PID (and frame/azimuth) so parallel workers never collide. Files live in a
    dedicated subdirectory of the system temp dir, replacing the former hardcoded
    POSIX ``/tmp/...`` paths that broke on Windows workstations.
    """
    scratch = os.path.join(tempfile.gettempdir(), "prisma_gsas")
    os.makedirs(scratch, exist_ok=True)
    return os.path.join(scratch, name)


def _setup_worker_environment(G2script: Any) -> dict[str, Any]:
    """Common worker setup: logging, GSAS config, silence output.

    Returns the GSAS performance config dict.
    """
    # Ensure worker errors go to a file (MPI workers redirect stdout/stderr to /dev/null)
    if not any(
        isinstance(h, logging.FileHandler) and "prisma_worker" in getattr(h, "baseFilename", "")
        for h in logging.getLogger().handlers
    ):
        try:
            worker_log_dir = os.environ.get("PRISMA_LOG_DIR", tempfile.gettempdir())
            worker_log_path = os.path.join(worker_log_dir, f"prisma_worker_{os.getpid()}.log")
            worker_log = logging.FileHandler(worker_log_path)
            worker_log.setLevel(logging.INFO)
            worker_log.setFormatter(
                logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
            )
            logging.getLogger().addHandler(worker_log)
        except Exception:
            pass

    _check_gsas_available()
    G2script.SetPrintLevel("none")

    config = calculate_gsas_performance_config()
    G2script.blkSize = config["blkSize"]
    if hasattr(G2script, "Multiprocessing_cores"):
        G2script.Multiprocessing_cores = config["multiprocessing_cores"]
    if hasattr(G2script, "Show_timing"):
        G2script.Show_timing = True

    return config
