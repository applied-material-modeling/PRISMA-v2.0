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

# Changelog

All notable changes to PRISMA will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.2.0] - 2026-07-24

### Removed

- **Batch Processor GUI tab** (`XRD/gui/batch_processor_widget.py` and its
  `XRD/processing/batch_processor_subprocess.py` worker). The unified launcher is
  now two tabs: Recipe Builder + Data Analyzer. Batch processing remains available
  from the CLI (`run_batch_processor.py`, `XRD/processing/batch_processor.py`).
- **Second installer variant.** The Windows installer now ships a single build
  (Recipe Builder + Data Analyzer). The separate analyzer-only executable and all
  "IP-protected" framing were removed (`PRISMA-Analyzer.spec`, `build_analyzer_exe.py`,
  `run_analyzer_only.py`).
- **Docs-build / wiki infrastructure**: `scripts/sync_to_wiki.py`, `scripts/build_docs.py`,
  `docs/conf.py`, `docs/index.rst`, and the `[docs]` extra. The `docs/*.md` sources are
  now the sole canonical documentation.
- **Aurora HPC scripts and templates** (`scripts/dev/*aurora*`, the dev Aurora PBS
  templates, and the `--include-aurora` option). Crux is the validated target.
- Dead `XRD/initialize.py` (duplicated `initialize_gsas_headless.py`).
- **Orphaned GUI modules** superseded by the Data Analyzer: `XRD/gui/visualization_interface.py`,
  `XRD/gui/advanced_visualization_interface.py`, and `XRD/gui/launch_advanced_interface.py`.
- **Legacy single-frame refinement path** in `XRD/core/pipeline.py` (`gsas_parallel`,
  `gsas_batch_process`, `_process_single_frame`) — duplicated the live logic in
  `XRD/core/gsas/fitting.py`; production already routed through the batch/peak-split path.
- **Legacy test-only aliases** in `XRD/core/refinement.py` (`_validate_parameters`,
  `_correct_vals`); tests now call `_validate_and_correct` directly.
- **`setup.py`** — `pyproject.toml` is the single source of truth for packaging.
- **Root `TODO.md`** — roadmap moved to `docs/DEVELOPER_GUIDE.md`.

### Fixed

- **Console-script entry points** (`prisma`, `prisma-recipe-builder`, `prisma-batch`,
  `prisma-analyzer`) now resolve to in-package functions; previously they pointed at
  un-installed top-level modules and failed with `ModuleNotFoundError` after install.
- **Data Analyzer "Save Image"** raised `AttributeError` on a non-existent
  `analysis_panel`; it now sources parameters from the active analysis tab.
- **Selection-average** crashed (`UnboundLocalError`) in frame-number mode.
- **Silent failures eliminated** in the integration/fit path: pixel-mask generation
  and autobackground fallbacks are now logged instead of swallowed.

### Changed

- Auto-update documentation corrected to reference **GitLab** releases (the update
  checker has always queried the Argonne GitLab API).

## [1.1.0] - 2026-04-29

### Added

**Fitting & refinement**
- Convergence-based refinement with timeout protection (`XRD/core/refinement.py`)
- Goodness-of-fit (GOF) and r-factor tracking surfaced per-frame in pipeline output, persisted to Zarr metadata, and visible in the Data Analyzer GUI
- Peak-grouping by overlap with per-peak isolation for shape-only refinement stages; threshold-based convergence per parameter (`XRD/core/refinement.py`, `XRD/core/gsas/fitting.py`)
- Recipe schema validation (`XRD/processing/recipe_validator.py`)
- Reference warm-start: pulls pos/area/sigma/gamma from a prior dataset's `reference_data.zarr` to seed the next fit

**Data smoothing & comparison**
- Rolling-window mean smoothing module (`XRD/processing/rolling.py`) for noisy datasets — applied at the integration stage; metadata records window size + mode
- Side-by-side heatmap comparison (two datasets, hover-linked profiles, fitted-peak overlay, synced zoom, dynamic colorbar): `scripts/dev/peak_profile_heatmap.py`

**GUI**
- Theme manager (`XRD/gui/theme_manager.py`) with light/dark stylesheets in `XRD/gui/assets/`
- Plotting interface in `XRD/gui/advanced_visualization_interface.py`
- Reusable widgets extracted to `XRD/gui/widgets/`: `dataset_browser.py`, `analysis_tab.py`, `plot_canvas.py`
- Peak-testing tooling in the analyzer

**Developer / debug tooling**
- `scripts/dev/` directory for experimental and developer-only tooling (placeholder paths; users edit before running)
- Single-frame fit debugger: `scripts/dev/debug_single_frame.py` — staged-refinement snapshots with matplotlib overlay
- Excel export for fit results: `scripts/dev/export_fit_to_excel.py`
- Minimal intensity-zarr access example: `scripts/dev/access_intensity_example.py`
- `scripts/generate_pbs_scripts.py` — renders site-specific PBS submission scripts from templates under `scripts/templates/` (companion to `scripts/generate_run_script.py`)

### Changed

**Architecture**
- Reorganized `XRD/core/` into focused modules: `gsas/`, `refinement.py`, `processing_utils.py`, `data_structures.py`, `pipeline.py`, `dispatch.py`, `io.py`
- HPC backend switched from Dask-MPI hybrid to pure MPI (`mpi4py.futures.MPICommExecutor`) for cluster execution; local `LocalCluster` retained as the workstation/non-MPI fallback inside `get_executor()`

**Tooling alignment**
- Python requirement is now `>=3.11` everywhere (`pyproject.toml`, `setup.py`, `docs/BUILDING.md`, `docs/INSTALLATION.md`)
- Aurora HPC scripts moved to `scripts/dev/` (Aurora is dev/experimental; Crux remains the primary supported HPC target)
- Single generic `activate_local.bat` retained at repo root with placeholder `GSAS2DIR`; users edit before running

**Domain model: `Stages` enum simplified**
- Five values (`BEF`, `AFT`, `CONT`, `DELT`, `DELTDSPACING`) collapsed to two: `IN` (in-situ, time axis) and `EX` (ex-situ, depth axis). The before/after distinction was never branched on in code — only used as a label — so collapsing is loss-free for the pipeline. Filename traceability for sequential ex-situ snapshots moves to the existing `notes` field on recipes.
- Recipe parser and Zarr metadata loader accept legacy stage strings (`BEF`/`AFT`/`CONT`/`DELT`) and map them to the new enum values, so existing user recipes and saved datasets keep working without modification. New helper: `XRD.core.data_structures.stage_from_string()`.
- `is_time_based()` simplified — now just `params.stage == Stages.IN`.
- `subtract_datasets()` no longer mutates the output dataset's stage to a magic `DELT` value; the difference status is implicit in the `diff *` measurement-column names.

### Removed

**HPC-side Dask dashboard plumbing** (no longer applicable since HPC uses pure MPI)
- `scripts/tunnel_dashboard.sh` and `docs/DASHBOARD_ACCESS.md`
- "Dask Dashboard" sections in `docs/CRUX_DEPLOYMENT.md` and the `DASK DASHBOARD` echo blocks in `scripts/submit_crux_*.pbs`
- `--enable-dashboard` CLI flag from the batch processor (the function-level `enable_dashboard` kwarg in `XRD/hpc/cluster.py` remains for explicit local-mode callers)

**Group-specific testing leftovers** (the codebase originally targeted one lab's detector configurations)
- Per-setting exposure-defaults dict and `update_exposure()` method in the recipe builder — dead code (no callers, docstring confirmed "legacy, no longer auto-triggered") with hardcoded mappings for the original developers' detector configurations
- Orphan `tests/test_data/calibration/calibration_information.txt` — calibration scratch note, not referenced by any code or test

**Repo hygiene for public release**
- `development-plan/` (stale 0.3.0-beta snapshot superseded by `docs/`)
- Personal contact email and machine-specific paths from README, `setup.py`, tests, and PBS scripts
- Internal session-specific compute-node hostnames (e.g., `x1921c0s7b0n0`) replaced with `<compute-node>` placeholders
- ALCF allocation name redacted from PBS scripts (now templated under `scripts/templates/` and rendered by `scripts/generate_pbs_scripts.py`) and from `XRD/initialize_gsas_headless.py`
- Sample-specific batch configs (`XRD/batch_configs/`), processed recipes (`XRD/recipes/processed/`, `waiting/`), GUI session-state JSONs (`XRDAnalyzer_settings.json`), and three hardcoded-path tester scripts; gitignore patterns added so they cannot be re-tracked accidentally
- `RUN_PRISMA.bat`, `scripts/activate_local.bat` (duplicate launchers with hardcoded user paths)
- Stale status-tracking docs from `docs/`

### Notes

- Released under the BSD 3-Clause License (see `LICENSE`).
- Sample-name and detector-setting examples in tests/docstrings are now `Sample1`/`Setting1` style, not internal lab IDs.
- Tracked file count reduced from the 0.3.0-beta baseline; see `git ls-files | wc -l` for the current value.

---

## [0.3.0-beta] - 2025-11-24

### Added
- Unified launcher GUI: single application window with tabs for Recipe Builder, Batch Processor, and Data Analyzer
- Batch Processor GUI with progress indicators
- Auto-update checking via GitLab releases with opt-out option
- Centralized user settings and workspace management
- Workspace selection menu for choosing and managing workspace directories
- Windows installer with bundled Python and auto-GSAS-II setup
- Update checker module
- Installation verification: `prisma --verify` command
- Analyzer-only mode: separate `PRISMA-Analyzer.exe` for visualization without processing
  - IP protection for distribution to collaborators
  - Minimal dependencies (no GSAS-II, no HPC libs, no image processing)
  - Standalone executable for data visualization and export only
  - Installation type selection in Windows installer (Full Suite vs Analyzer Only)

### Changed
- Settings persistence: user preferences saved across sessions
- Build system now generates both `PRISMA.exe` (full) and `PRISMA-Analyzer.exe` (visualization-only)
- Installer: dual-mode installation wizard with separate executables per installation type

### Maintained
- HPC compatibility: headless mode still works on Crux and other HPC systems
- Backward compatibility: existing `run_*.py` scripts still functional for CLI/HPC workflows
- IP protection: processing algorithms excluded from analyzer-only distribution

---

## [0.2.0-beta] - 2025-10-XX

### Added
- Multi-frame image support (`.edf`, `.edf.GE5` formats)
- Dask-MPI HPC deployment support
- Zarr v3 BloscCodec compression
- GSAS-II caching and adaptive `blkSize`
- Performance monitoring and benchmarking scripts
- Thread management and BLAS detection for HPC
- Configurable chunking strategy

---

## [0.1.0-beta] - 2025-09-XX

### Added
- Initial beta release
- Recipe-based XRD data processing
- GSAS-II integration for peak fitting
- 4D XRDDataset structure (peaks, frames, azimuths, measurements)
- Recipe Builder GUI for creating processing recipes
- Data Analyzer GUI for visualization
- Batch processor for multi-recipe processing
- Zarr-based data persistence
- Heatmap visualization generation
- HPC support with Dask distributed

### Features
- Pilatus detector `.tif` image support
- Multi-peak fitting (110, 200, 211 Miller indices)
- Strain analysis relative to reference images
- CSV and PNG export
- Windows and Linux support
