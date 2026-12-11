<!--
Copyright © 2026, UChicago Argonne, LLC
All Rights Reserved
Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
Version: 1.2
By: Argonne National Laboratory
Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
BSD Open Source License — see the LICENSE file in the project root for the
full license text and disclaimer.
-->

# PRISMA Architecture

## Overview

**PRISMA** (Parallel Refinement and Integration System for Multi-Azimuthal XRD Analysis) is a Python-based system for processing synchrotron X-ray diffraction data. It uses GSAS-II for peak fitting, Dask/MPI for parallelization, Zarr for storage, and PyQt5 for the GUI.

**Version**: 1.2.0
**Python**: 3.11+
**Status**: Stable Release

## Module Map

```
PRISMA/
├── XRD/                        # Main package
│   ├── core/                   # Processing engine
│   │   ├── pipeline.py         # Top-level orchestration (integrate, fit, load_or_process)
│   │   ├── dispatch.py         # Library-agnostic work distribution (frame/azimuthal)
│   │   ├── refinement.py       # Staged GSAS-II refinement: convergence, validation, timeout
│   │   ├── processing_utils.py # Pure helpers: d-spacing, area estimation, peak extraction
│   │   ├── data_structures.py  # Stages enum, GSASParams, PeakParams, XRDDataset
│   │   ├── image_loader.py     # Multi-format image loading (.tif, .edf, .edf.GE5)
│   │   ├── constants.py        # Physics/algorithm constants
│   │   ├── exceptions.py       # Custom exception hierarchy
│   │   ├── io.py               # Zarr save/load
│   │   ├── logging_config.py   # Centralized logging setup
│   │   ├── gsas_processing.py  # Backward-compatibility shim (re-exports new modules)
│   │   └── gsas/               # GSAS-II abstraction layer
│   │       ├── project.py      # GSAS project setup, log_frame_error, performance config
│   │       ├── integration.py  # 2D→1D azimuthal integration
│   │       └── fitting.py      # Peak fitting / refinement entry points
│   │
│   ├── processing/             # Workflow orchestration
│   │   ├── data_generator.py   # Recipe → GSASParams → processing pipeline
│   │   ├── batch_processor.py  # Multi-recipe sequential processing
│   │   ├── recipes.py          # Recipe loading, validation, conversion
│   │   └── recipe_validator.py # Recipe JSON schema validation
│   │
│   ├── visualization/          # Output generation
│   │   ├── data_visualization.py  # Heatmap generation from Zarr datasets
│   │   └── plotting.py         # Matplotlib plotting functions
│   │
│   ├── gui/                    # PyQt5 applications
│   │   ├── main_launcher.py    # Unified 2-tab launcher
│   │   ├── recipe_builder.py   # Recipe creation GUI
│   │   ├── data_analyzer.py    # Dataset visualization GUI
│   │   ├── theme_manager.py    # GUI theming
│   │   ├── workspace_dialog.py # Workspace selection
│   │   └── widgets/            # Reusable GUI components
│   │
│   ├── hpc/                    # HPC & parallelization
│   │   └── cluster.py          # MPI/serial executor auto-detection and setup
│   │
│   ├── utils/                  # Shared utilities
│   │   ├── config_manager.py   # ~/.prisma/config.json management
│   │   ├── path_manager.py     # Centralized path generation
│   │   ├── calibration.py      # GSAS-II calibration utilities
│   │   ├── update_checker.py   # GitLab release checking
│   │   └── utils.py            # General helpers
│   │
│   └── tools/                  # Diagnostic tools
│       ├── verify_installation.py   # Installation verification
│       ├── check_zarr.py       # Zarr dataset inspection
│       └── performance_monitor.py   # Performance analysis
│
├── tests/                      # Test suite (pytest)
├── docs/                       # Documentation
├── scripts/                    # HPC deployment scripts
└── run_*.py                    # Entry points
```

## Entry Points

| Script | Purpose | Mode |
|--------|---------|------|
| `run_prisma.py` | Unified launcher (auto-detects headless) | GUI/CLI |
| `run_batch_processor.py` | Batch recipe processing | CLI |
| `run_recipe_builder.py` | Recipe creation | GUI |
| `run_data_analyzer.py` | Dataset visualization | GUI |

## Core Processing Pipeline

```
data_generator.py
    │ load recipe, create GSASParams
    ▼
pipeline.py :: load_or_process_data()
    │ check cache → fit_images()
    ▼
pipeline.py :: fit_images()
    │ discover frames → dispatch to workers (via dispatch.py)
    ▼
gsas/fitting.py :: process_frame_batch()
    │ process batch on single worker
    ▼
gsas/fitting.py :: _fit_single_histogram()
    │ GSAS-II integration → refinement → extraction (per azimuthal histogram)
    ├──► refinement.py :: perform_accurate_refinement()
    │       convergence loop with timeout protection
    └──► processing_utils.py :: extract_peak_results()
            PeakList → DataFrame
    ▼
data_structures.py :: XRDDataset
    │ assemble 4D array, compute strain/deltas
    ▼
Zarr storage (compressed, chunked)
```

## HPC Architecture

```
┌─────────────────────────────────────────┐
│  Master Process (rank 0)                │
│  ┌─────────────────────────────────┐    │
│  │ pipeline.fit_images()           │    │
│  │  ├─ discover frames             │    │
│  │  ├─ chunk frames (round-robin)  │    │
│  │  ├─ executor.map(chunks)        │    │
│  │  └─ assemble XRDDataset         │    │
│  └─────────────────────────────────┘    │
└───────────┬─────────────────────────────┘
            │ MPI / Dask
  ┌─────────┼─────────┐
  ▼         ▼         ▼
Worker 0  Worker 1  Worker N
  │         │         │
  ▼         ▼         ▼
process_frame_batch()
  process frames 0,3,6...  1,4,7...  2,5,8...
```

### Cluster Auto-Detection (`hpc/cluster.py`)

1. Check for MPI environment (`MPI_COMM_WORLD`)
2. If MPI: use `mpi4py.futures.MPICommExecutor` (returns an `MPIPoolExecutor` at rank 0); Slingshot/InfiniBand transport handled at the MPI layer
3. If no MPI: use the in-process `SerialExecutor` (runs everything sequentially in the current process)

## Configuration System

### Application Config (`~/.prisma/config.json`)

Managed by `utils/config_manager.py` (singleton, thread-safe):
- Workspace path
- GSAS-II installation path
- Update check preferences
- Window geometry persistence
- Recent recipe history

### Processing Config (Recipe JSON)

Managed by `processing/recipes.py`:
- Sample metadata (name, setting, stage)
- Input paths (images, references, calibration, mask)
- Peak configuration (positions, limits, Miller indices)
- Processing parameters (azimuths, frames, spacing)
- Detector parameters (pixel size, wavelength, detector size)

### Path Generation (`utils/path_manager.py`)

All output paths follow a standard structure:
```
{Home}/Processed/{Date}/{Sample}/Zarr/{ParamsString}/
{Home}/Analysis/{Date}/{Sample}/
{Home}/Params/recipes/
```

## Error Handling

### Exception Hierarchy (`core/exceptions.py`)

```
PRISMAError (base)
├── ConfigurationError     # Invalid params, missing files
├── ProcessingError        # GSAS-II failures, integration errors
├── FrameTimeoutError      # Single frame exceeded timeout
├── RecipeValidationError  # Invalid recipe JSON
└── DatasetError           # Zarr load/save failures
```

### Failure Strategy

1. **Per-frame**: Timeout protection (configurable), failed frames return `None`
2. **Per-recipe**: Failure rate > 10% → abort entire recipe
3. **Batch**: Error aggregation with detailed reporting, continue to next recipe
4. **HPC**: MPI heartbeat pings prove worker liveness, stale workers detected

## Dependencies

### Core Scientific
- numpy (>=2.0), pandas, scipy
- matplotlib, seaborn (visualization)
- GSAS-II (external, configured at runtime; bundled by the Windows installer)

### Parallel/HPC
- dask (base; `dask.array` backs the `XRDDataset` data model)
- mpi4py (HPC execution via `mpi4py.futures.MPICommExecutor`; in-process serial fallback locally)

### Data Storage
- zarr (>=3.0), numcodecs (>=0.12.0)

### Image Processing
- imageio, fabio (multi-frame EDF support)

### GUI
- PyQt5

## Testing

**Framework**: pytest with coverage

| Test File | Covers |
|-----------|--------|
| `test_refinement.py` | Convergence logic, parameter validation |
| `test_processing_utils.py` | d-spacing, strain, extraction |
| `test_data_generator.py` | Recipe loading, parameter creation |
| `test_gsas_integration.py` | End-to-end (requires GSAS-II) |
| `test_xrd_dataset.py` | 4D dataset operations |
| `test_image_loader.py` | Multi-format image loading |
| `test_recipes.py` | Recipe parsing and conversion |
| `test_*.py` | Additional module-specific tests |

Run: `pytest tests/ -x --tb=short`
