# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
HPC Cluster Initialization Module
==================================
Automatic detection and configuration of parallel execution backends for
local development and HPC (Crux supercomputer) execution.

Features:
- Auto-detects MPI environment (via mpiexec/mpirun)
- MPICommExecutor for HPC: pure MPI communication (no TCP over Slingshot)
- LocalExecutor for multi-core workstations (stdlib ProcessPool, no Dask)
- SerialExecutor for local/workstation development (in-process, no MPI)
- Unified executor interface: executor.map(func, iterable) → list
- Optimized settings for the Crux supercomputer

Author(s): William Gonzalez
Date: October 2025
Version: 1.2.0
"""

import os
from typing import Any

from XRD.core.logging_config import get_logger

# Module logger
logger = get_logger(__name__)


def is_mpi_environment() -> bool:
    """
    Detect if running in an MPI environment.

    Returns:
        True if MPI environment detected, False otherwise
    """
    # Force MPI if environment variable is set (reliable for PBS scripts)
    if os.environ.get("PRISMA_FORCE_MPI") == "1":
        return True

    # Check for MPI-related environment variables
    mpi_indicators = [
        "PMI_RANK",  # Intel MPI
        "OMPI_COMM_WORLD_RANK",  # OpenMPI
        "MV2_COMM_WORLD_RANK",  # MVAPICH2
        "PMIX_RANK",  # PMIx
        "MPI_LOCALRANKID",  # Various MPI implementations
    ]

    for indicator in mpi_indicators:
        if indicator in os.environ:
            return True

    # Check if mpi4py is available and initialized
    try:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        if comm.Get_size() > 1:
            return True
    except (ImportError, Exception):
        pass

    return False


def configure_hpc_environment():
    """
    Configure environment variables for optimal HPC performance.

    Based on CLAUDE.md v1.3 HPC optimization:
    - Prevents thread oversubscription on multi-core nodes
    - Optimizes for the pure-MPI parallelism model
    """
    # Prevent thread oversubscription (critical for HPC)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

    # Crux-specific proxy settings for compute nodes
    if "PBS_JOBID" in os.environ:  # Running in PBS job
        os.environ.setdefault("http_proxy", "http://proxy.alcf.anl.gov:3128")
        os.environ.setdefault("https_proxy", "http://proxy.alcf.anl.gov:3128")


# ================== EXECUTOR ABSTRACTION ==================


class MPIExecutor:
    """
    Pure MPI executor for HPC. Uses mpi4py.futures.MPICommExecutor.

    Uses traditional MPI-1 SPMD-style communication (no dynamic spawning).
    This avoids timeout issues with MPI_Comm_spawn() on HPC job schedulers.

    Launch with: mpiexec -n <ranks> python <script.py>
    Rank 0 = master (runs the script), ranks 1..N-1 = workers.

    NOTE: This executor uses a context manager pattern internally.
    The MPI communicator is split on __init__ and workers block until close().
    """

    def __init__(self):
        from mpi4py import MPI
        from mpi4py.futures import MPICommExecutor

        self._comm = MPI.COMM_WORLD
        self._rank = self._comm.Get_rank()

        # Enter the context manager - this blocks workers until close()
        self._ctx = MPICommExecutor(self._comm, root=0)
        self._executor: Any = self._ctx.__enter__()

        # On workers, executor is None (they're blocked in event loop)
        # On master (rank 0), MPICommExecutor returns an MPIPoolExecutor instance

    def map(self, func, iterable, total_frames=None, max_in_flight=None):
        """
        Map func over iterable using MPI workers. Returns list of results.

        ``max_in_flight`` is accepted for API parity with LocalExecutor and
        ignored (MPI concurrency is fixed by ``mpiexec -n``).

        Uses submit() with as_completed() for task completion.
        Polls for MPI progress pings (tag=1) from workers to report per-frame progress.

        Args:
            func: Function to apply
            iterable: Items to process (batches of frames)
            total_frames: Total number of frames across all batches (for progress %)
        """
        if self._executor is None:
            raise RuntimeError("MPIExecutor.map() called on worker process")

        import time
        from concurrent.futures import FIRST_COMPLETED, wait

        items = list(iterable)
        n_items = len(items)

        # Total frames for progress (if batches, this is total across all batches)
        n_total = total_frames if total_frames else n_items

        logger.info(f"[MPI] Dispatching {n_items} work items to {self.get_worker_count()} workers")
        logger.info(f"[MPI] Tracking progress for {n_total} total frames")

        # Submit all tasks
        futures = {self._executor.submit(func, item): i for i, item in enumerate(items)}
        pending = set(futures.keys())

        # Progress tracking
        results = [None] * n_items
        batches_completed = 0
        frames_completed = 0
        last_pct = 0
        start_time = time.time()
        last_completion_time = time.time()
        STRAGGLER_TIMEOUT = 120  # seconds with no progress before giving up
        STRAGGLER_THRESHOLD = 0.9  # only trigger after 90% complete

        # Poll for progress while waiting for futures
        while pending:
            # Check for any MPI progress pings (tag=1) from workers
            from mpi4py import MPI as _MPI

            while self._comm.Iprobe(source=_MPI.ANY_SOURCE, tag=1):
                self._comm.recv(source=_MPI.ANY_SOURCE, tag=1)
                frames_completed += 1

                # Report progress every 10%
                pct = int(100 * frames_completed / n_total)
                if pct >= last_pct + 10:
                    elapsed = time.time() - start_time
                    rate = frames_completed / elapsed if elapsed > 0 else 0
                    eta = (n_total - frames_completed) / rate if rate > 0 else 0
                    logger.info(
                        f"[PROGRESS] {frames_completed}/{n_total} frames ({pct}%) - "
                        f"{elapsed:.1f}s elapsed, ~{eta:.0f}s remaining"
                    )
                    last_pct = (pct // 10) * 10

            # Wait briefly for any future to complete
            done, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)

            for future in done:
                idx = futures[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    logger.error(f"[MPI] Worker failed on batch {idx}: {e}")
                    results[idx] = None
                batches_completed += 1
                last_completion_time = time.time()

            # Straggler detection: if most work is done and nothing has completed recently, bail
            if (
                batches_completed >= n_items * STRAGGLER_THRESHOLD
                and time.time() - last_completion_time > STRAGGLER_TIMEOUT
            ):
                straggler_count = len(pending)
                logger.warning(
                    f"[MPI] Straggler timeout: {straggler_count} batches stuck "
                    f"after {STRAGGLER_TIMEOUT}s with no progress "
                    f"({batches_completed}/{n_items} completed)"
                )
                logger.warning(
                    f"[PROGRESS] Straggler timeout: cancelling {straggler_count} "
                    f"stuck batches ({batches_completed}/{n_items} completed)"
                )
                for future in pending:
                    future.cancel()
                break

        # Final drain of any remaining progress pings
        from mpi4py import MPI as _MPI

        while self._comm.Iprobe(source=_MPI.ANY_SOURCE, tag=1):
            self._comm.recv(source=_MPI.ANY_SOURCE, tag=1)
            frames_completed += 1

        elapsed = time.time() - start_time
        pct = int(100 * batches_completed / n_items) if n_items > 0 else 100
        logger.info(
            f"[PROGRESS] {frames_completed}/{n_total} frames ({pct}%) - "
            f"{elapsed:.1f}s total ({batches_completed}/{n_items} batches)"
        )

        logger.info(f"[MPI] Collected {len(results)} batch results ({frames_completed} frames)")
        return results

    def scatter_map(self, func, batches, shared_data=None):
        """Distribute work using MPI scatter for efficient bulk distribution.

        Unlike map(), which pickle-serializes func+shared_data per worker,
        this uses MPI collectives to distribute data in O(log N) steps:
        1. Submits a lightweight receiver function to all workers
        2. Uses comm.scatter() to distribute batches to workers
        3. Uses comm.bcast() to send shared data and func ONCE
        4. Workers run func on their batch, return results via futures

        Falls back to optimized map() if scatter coordination fails.

        Args:
            func: Function to apply to each batch (must be picklable)
            batches: List of batches (one per worker)
            shared_data: Dict of shared data to broadcast once (e.g., params, reference_peaks)
        """
        if self._executor is None:
            raise RuntimeError("scatter_map called on worker process")

        import time

        n_workers = self.get_worker_count()
        n_batches = len(batches)

        logger.info(f"[MPI] scatter_map: distributing {n_batches} batches to {n_workers} workers")
        start = time.time()

        try:
            return self._scatter_collective(func, batches, shared_data, n_workers, start)
        except Exception as e:
            logger.warning(f"[MPI] scatter collective failed ({e}), falling back to optimized map")
            return self._scatter_fallback(func, batches, shared_data)

    def _scatter_collective(self, func, batches, shared_data, n_workers, start_time):
        """Primary scatter approach: MPI collectives for O(log N) distribution."""
        import time

        # Prepare scatter list: [None for rank 0, batch_0 for rank 1, ..., batch_N for rank N]
        scatter_list: list[Any] = [None]  # rank 0 receives nothing
        for i in range(n_workers):
            if i < len(batches):
                scatter_list.append(batches[i])
            else:
                scatter_list.append([])  # empty batch for idle workers

        # Submit lightweight _scatter_worker to ALL workers simultaneously.
        # Workers call comm.scatter() + comm.bcast() and block until rank 0 does the same.
        futures = []
        for i in range(n_workers):
            f = self._executor.submit(_scatter_worker, i)
            futures.append(f)

        # Rank 0 participates in the collectives (matching workers' calls)
        _my_batch = self._comm.scatter(scatter_list, root=0)
        self._comm.bcast(shared_data or {}, root=0)
        self._comm.bcast(func, root=0)

        elapsed_dist = time.time() - start_time
        logger.info(f"[MPI] scatter_map: data distributed in {elapsed_dist:.1f}s")

        # Collect results from futures
        results = []
        for f in futures:
            try:
                result = f.result()
                if result is not None:
                    results.append(result)
                else:
                    results.append(None)
            except Exception as e:
                logger.error(f"[MPI] scatter_map worker failed: {e}")
                results.append(None)

        elapsed = time.time() - start_time
        logger.info(f"[MPI] scatter_map: completed in {elapsed:.1f}s")
        return results

    def _scatter_fallback(self, func, batches, shared_data):
        """Fallback: pre-serialize shared data, then use regular map."""
        import pickle

        # Pre-pickle shared_data ONCE (bytes copy is cheap, re-pickling dicts is expensive)
        shared_bytes = pickle.dumps(shared_data) if shared_data else None

        def _run_with_cached_shared(batch_and_shared):
            batch, s_bytes = batch_and_shared
            if s_bytes:
                sd = pickle.loads(s_bytes)
                return func(batch, **sd)
            return func(batch)

        items = [(b, shared_bytes) for b in batches]
        return self.map(
            _run_with_cached_shared,
            items,
            total_frames=sum(len(b) for b in batches if isinstance(b, list)),
        )

    def close(self):
        """Exit the MPI context and release workers."""
        if self._executor is not None:
            self._ctx.__exit__(None, None, None)

    def get_worker_count(self):
        """Return number of available workers (total ranks - 1 for master)."""
        return self._comm.Get_size() - 1

    def is_shared_memory(self):
        """MPI workers live on separate ranks/nodes — not one shared RAM pool."""
        return False


def _scatter_worker(worker_index):
    """Worker-side function for scatter_map.

    Called by MPICommExecutor workers. Participates in MPI collectives
    (scatter + bcast) to receive data from rank 0, then runs the actual function.
    """
    from mpi4py import MPI

    comm = MPI.COMM_WORLD

    # Receive batch via scatter (collective — all ranks must call)
    my_batch = comm.scatter(None, root=0)

    # Receive shared data via broadcast (collective)
    shared_data = comm.bcast(None, root=0)

    # Receive function via broadcast (collective)
    func = comm.bcast(None, root=0)

    if not my_batch:
        return []

    # Run the actual fitting function with shared data as kwargs
    return func(my_batch, **shared_data)


class SerialExecutor:
    """
    In-process serial executor for local/workstation use (no MPI required).

    Runs everything sequentially in the current process. This is the fallback
    when not launched under mpiexec, so local runs work without MPI and without
    Dask. Mirrors the MPIExecutor interface: map/scatter_map/close/get_worker_count.
    """

    def __init__(self, memory_fraction=None, force_batch_size=None):
        # Memory-aware batching knobs (read by the pipeline via getattr). Serial
        # runs one chunk at a time, so a memory-sized batch bounds peak RAM here too.
        self.memory_fraction = memory_fraction
        self.force_batch_size = force_batch_size

    def map(self, func, iterable, total_frames=None, max_in_flight=None):
        """Apply func to each item sequentially. Returns list of results."""
        # total_frames / max_in_flight accepted for API compatibility (serial runs
        # one item at a time — no progress pings, no concurrency to throttle).
        return [func(item) for item in iterable]

    def scatter_map(self, func, batches, shared_data=None):
        """Apply func to each batch sequentially, passing shared_data as kwargs."""
        if shared_data:
            return [func(batch, **shared_data) for batch in batches]
        return [func(batch) for batch in batches]

    def close(self):
        """No resources to release in serial mode."""
        pass

    def get_worker_count(self):
        """Single in-process worker."""
        return 1

    def is_shared_memory(self):
        """In-process — one shared RAM pool."""
        return True


# Math-library thread caps: keep each local worker single-threaded so N parallel
# processes don't oversubscribe the CPU (GSAS-II/NumPy would each spin a pool).
_THREAD_LIMIT_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _local_worker_init():
    """ProcessPoolExecutor initializer: run once per worker before any task.

    Caps per-worker math-library threads so a pool of N workers does not
    oversubscribe the machine. Runs before the worker imports NumPy/GSAS-II
    (under the 'spawn' start method), so the env vars take effect.
    """
    for var in _THREAD_LIMIT_VARS:
        os.environ.setdefault(var, "1")


class LocalExecutor:
    """Multi-core executor for a workstation, backed by the stdlib
    ``concurrent.futures.ProcessPoolExecutor`` (no Dask, no MPI).

    Mirrors the ``MPIExecutor`` / ``SerialExecutor`` interface
    (``map`` / ``scatter_map`` / ``close`` / ``get_worker_count``) so the same
    processing code runs unchanged locally and on HPC. Replaces the removed Dask
    ``LocalCluster`` executor.

    Semantics:
    - ``map`` returns results IN ORDER (like the other executors).
    - A worker exception is logged and yields ``None`` for that item rather than
      aborting the whole batch (matches ``MPIExecutor.map``).
    - ``scatter_map`` binds ``shared_data`` with ``functools.partial`` over a
      module-level function — never a closure, which would be unpicklable under
      the Windows/macOS 'spawn' start method.
    """

    def __init__(self, n_workers: int | None = None, memory_fraction=None, force_batch_size=None):
        from concurrent.futures import ProcessPoolExecutor

        if n_workers is None or n_workers < 1:
            n_workers = max(1, (os.cpu_count() or 2) - 1)
        self._n_workers = int(n_workers)

        # Memory-aware batching knobs, read by the pipeline via getattr when it
        # sizes work-item batches from available RAM (see dispatch.compute_memory_budget).
        self.memory_fraction = memory_fraction
        self.force_batch_size = force_batch_size

        # Cap threads in the PARENT too, so spawned children inherit the limit
        # from process start (belt-and-suspenders with _local_worker_init).
        for var in _THREAD_LIMIT_VARS:
            os.environ.setdefault(var, "1")

        self._executor = ProcessPoolExecutor(
            max_workers=self._n_workers,
            initializer=_local_worker_init,
        )
        logger.info("LOCAL MODE: ProcessPoolExecutor with %d worker(s)", self._n_workers)

    def map(self, func, iterable, total_frames=None, max_in_flight=None):
        """Apply ``func`` to each item across worker processes; ordered results.

        ``total_frames`` is accepted for API compatibility (used only for logging
        by the MPI backend); local progress is reported per work item.

        ``max_in_flight`` bounds how many work items run concurrently. Memory-aware
        batching passes ``effective_workers`` so peak RAM stays within budget even
        when the pool has more workers than a small-RAM machine can feed. ``None``
        (or < 1) keeps the whole pool busy (all items submitted up front).
        """
        from concurrent.futures import FIRST_COMPLETED, wait

        items = list(iterable)
        n_items = len(items)
        if n_items == 0:
            return []

        window = (
            n_items
            if (max_in_flight is None or max_in_flight < 1)
            else min(int(max_in_flight), n_items)
        )

        results: list[Any] = [None] * n_items
        in_flight: dict[Any, int] = {}
        next_idx = 0

        def _submit_next():
            nonlocal next_idx
            in_flight[self._executor.submit(func, items[next_idx])] = next_idx
            next_idx += 1

        # Prime the concurrency window, then backfill as items complete so no more
        # than ``window`` tasks are ever resident at once.
        for _ in range(window):
            _submit_next()

        completed = 0
        last_pct = 0
        while in_flight:
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                idx = in_flight.pop(future)
                try:
                    results[idx] = future.result()
                except KeyboardInterrupt:
                    # A real interrupt should abort the whole run, not be swallowed.
                    raise
                except BaseException as e:
                    # Catch BaseException (not just Exception): a worker that calls
                    # sys.exit()/os._exit surfaces here as SystemExit, which would
                    # otherwise escape and silently unwind the entire batch. Treat any
                    # worker death as a failed item so the run reports it instead of
                    # exiting mysteriously. (Historically only GSAS-missing did this.)
                    logger.error(
                        "[LOCAL] Worker failed on item %d: %s: %s",
                        idx,
                        type(e).__name__,
                        e,
                    )
                    results[idx] = None
                completed += 1
                pct = int(100 * completed / n_items)
                if pct >= last_pct + 10:
                    logger.info("[PROGRESS] %d/%d work items (%d%%)", completed, n_items, pct)
                    last_pct = (pct // 10) * 10
                if next_idx < n_items:
                    _submit_next()

        return results

    def scatter_map(self, func, batches, shared_data=None):
        """Apply ``func`` to each batch, binding ``shared_data`` as keyword args.

        Mirrors ``SerialExecutor.scatter_map`` semantics but in parallel. ``func``
        must be a module-level function and ``shared_data`` values picklable so
        the ``functools.partial`` can cross the process boundary.
        """
        from functools import partial

        call = partial(func, **shared_data) if shared_data else func
        return self.map(call, batches)

    def close(self):
        """Shut down the process pool, waiting for in-flight tasks."""
        self._executor.shutdown(wait=True)

    def get_worker_count(self):
        """Number of worker processes."""
        return self._n_workers

    def is_shared_memory(self):
        """All workers share this machine's RAM — batching must respect it."""
        return True


def get_executor(
    n_workers=None, enable_dashboard=False, memory_fraction=None, force_batch_size=None
):
    """
    Get the right executor for the current environment.

    - MPI environment (HPC): Returns MPIExecutor using mpi4py.futures
      (pure MPI communication, no TCP, no Slingshot teardowns)
    - Local/workstation: Returns LocalExecutor (ProcessPool) when n_workers > 1,
      else SerialExecutor (in-process). Non-Dask.

    All executors provide: executor.map(func, iterable) → list

    Args:
        n_workers: Local worker count. When > 1 (and not under MPI), returns a
                   LocalExecutor with that many processes; None/1 → SerialExecutor.
                   Ignored under MPI (worker count is set by mpiexec -n).
        enable_dashboard: Accepted for API compatibility; ignored.

    Returns:
        MPIExecutor, LocalExecutor, or SerialExecutor instance
    """
    # DIAGNOSTIC: Print detection results
    force_mpi = os.environ.get("PRISMA_FORCE_MPI")
    mpi_detected = is_mpi_environment()
    logger.debug("[PRISMA EXECUTOR DIAGNOSTICS]")
    logger.debug("  PRISMA_FORCE_MPI env var: %r", force_mpi)
    logger.debug("  is_mpi_environment(): %s", mpi_detected)

    if mpi_detected:
        configure_hpc_environment()
        logger.info("  >>> USING: MPICommExecutor (MPI mode)")
        logger.info("HPC MODE: Using MPICommExecutor (pure MPI, no TCP)")

        try:
            from mpi4py import MPI

            comm = MPI.COMM_WORLD
            comm.Get_rank()
            size = comm.Get_size()
            logger.info(f"MPI Size: {size} processes (1 main + {size - 1} workers)")
        except ImportError:
            logger.info("MPI environment detected (creating MPICommExecutor)")

        return MPIExecutor()
    else:
        # Local / workstation. Honor an explicit worker count (>1) for real
        # multi-core parallelism via ProcessPool; otherwise stay in-process
        # serial (safe default; also what unpicklable-func callers rely on).
        if n_workers is not None and n_workers > 1:
            logger.info("  >>> USING: LocalExecutor (ProcessPool, %d workers)", n_workers)
            return LocalExecutor(
                n_workers, memory_fraction=memory_fraction, force_batch_size=force_batch_size
            )
        logger.info("  >>> USING: SerialExecutor (in-process, no MPI)")
        logger.info("LOCAL MODE: Using SerialExecutor (in-process, no MPI)")
        return SerialExecutor(memory_fraction=memory_fraction, force_batch_size=force_batch_size)


# ================== USAGE EXAMPLES ==================

if __name__ == "__main__":
    """
    Test executor selection and display environment information.
    """
    logger.info("Testing HPC Cluster Initialization")
    logger.info("=" * 60)

    # Test environment detection
    logger.info(f"MPI Environment Detected: {is_mpi_environment()}")
    logger.info(f"PBS Job ID: {os.environ.get('PBS_JOBID', 'Not in PBS job')}")
    logger.info("")

    # Select and report the executor for this environment
    executor = get_executor()
    logger.info(f"Executor: {type(executor).__name__}")
    logger.info(f"Worker count: {executor.get_worker_count()}")

    # Test basic computation through the executor interface
    logger.info("\nTesting computation:")
    results = executor.map(lambda x: x * x, range(10))
    logger.info(f"Test computation result (squares 0-9): {results}")

    executor.close()
    logger.info("\nExecutor closed successfully")
