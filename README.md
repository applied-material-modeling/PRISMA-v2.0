<!--
Copyright © 2026, UChicago Argonne, LLC
All Rights Reserved
Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
Version: 1.2.0
By: Argonne National Laboratory
Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
BSD Open Source License — see the LICENSE file in the project root for the
full license text and disclaimer.
-->

# PRISMA
## Parallel Refinement and Integration System for Multi-Azimuthal Analysis

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-green.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-v1.2.0-orange.svg)](https://git.aps.anl.gov/parkjs/PRISMA/-/releases)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-lightgrey.svg)]()
[![Docs](https://img.shields.io/badge/docs-markdown-brightgreen.svg)](docs/)

**PRISMA** is a Python application for processing X-ray diffraction (XRD) image data. It wraps GSAS-II for azimuthally-binned peak refinement, computes per-frame strain and d-spacing from those fits, and provides three PyQt5 graphical interfaces (Recipe Builder, Process, Data Analyzer) in a unified tabbed launcher. Refinement runs locally in-process or on HPC via pure MPI (mpi4py.futures).

## Features

### Core Capabilities
- **GSAS-II Integration**: Full integration with GSAS-II scripting for peak fitting and refinement
- **Multi-Format Support**: Process single-frame (.tif/.tiff) and multi-frame (.edf, .edf.GE1–.edf.GE5) diffraction images
- **4D Data Structure**: Unified data array (peaks x frames x azimuths x measurements) for efficient processing
- **Parallel Processing**: Pure-MPI parallelization on HPC with automatic environment detection (in-process serial fallback for local runs)
- **Zarr Storage**: Compressed, chunked data storage

### HPC Support
- **Pure-MPI execution**: Multi-node distribution via `mpi4py.futures.MPICommExecutor` (no TCP over Slingshot)
- **Headless Operation**: No GUI dependencies for batch processing
- **PBS Integration**: Job submission templates for HPC clusters
- **Remote submission (experimental)**: Launch and monitor remote HPC runs from the GUI **Process** tab via a Globus-based run-service layer (see [docs/GLOBUS_REMOTE.md](docs/GLOBUS_REMOTE.md))

### Analysis & Visualization
- **Strain Mapping**: Calculate and visualize strain relative to reference states
- **Multi-Peak Analysis**: Simultaneous analysis of multiple Miller indices (110, 200, 211)
- **Unified GUI**: Tabbed interface for recipe building and data analysis
- **Auto-Updates**: Automatic update checking via GitLab releases
- **Plot Output**: Heatmaps with configurable colormaps and locked limits

See [CHANGELOG.md](CHANGELOG.md) for version history.

## Installation

### Windows (Installer)

1. **Download** the latest installer from [Releases](https://git.aps.anl.gov/parkjs/PRISMA/-/releases):
   - `PRISMA-Installer-v1.2.0.exe` (~150-200 MB)

2. **Run Installer**:
   - Double-click the installer
   - Configure GSAS-II setup (automatic or manual)
   - Launch PRISMA from desktop shortcut

**Includes**:
- Recipe Builder - Create XRD processing configurations
- Process - Run recipes locally (remote HPC experimental)
- Data Analyzer - Visualize and analyze results

**System Requirements**:
- x86-64 workstation; RAM and core count should be sized to the image set being analyzed
- Windows 10/11 (64-bit)
- GSAS-II required (automatic setup available)

**Detailed instructions**: See [docs/INSTALLATION.md](docs/INSTALLATION.md)

### Manual Installation (Linux / Advanced Users)

1. **Prerequisites**:
   - Python 3.11 or higher
   - Git

2. **Clone repository**:
```bash
git clone https://git.aps.anl.gov/parkjs/PRISMA.git
cd PRISMA
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Install GSAS-II**:
```bash
git clone https://github.com/AdvancedPhotonSource/GSAS-II.git
python XRD/initialize_gsas_headless.py /path/to/GSAS-II
```

5. **Verify installation**:
```bash
python -m XRD.tools.verify_installation
```
   (or `python run_prisma.py --verify`)

6. **(Windows, optional)** Generate a personal `RUN_PRISMA.bat` double-click launcher:
```bash
python scripts/generate_run_script.py
```

7. **(HPC, optional)** Generate site-specific PBS submission scripts from templates:
```bash
python scripts/generate_pbs_scripts.py --project YOUR_ALLOCATION --email you@institution.edu
```

**Detailed instructions**: See [docs/INSTALLATION.md](docs/INSTALLATION.md)

## Usage

### Quick Start - Unified Launcher

**Windows (Installed):**
- Double-click the PRISMA desktop shortcut
- Or launch from Start Menu: **PRISMA → PRISMA**

**Command Line:**
```bash
python run_prisma.py
```

The unified launcher provides three tabs:
- **Recipe Builder** - Create XRD processing recipes
- **Process** - Run recipes locally (remote HPC experimental)
- **Data Analyzer** - Visualize and analyze results

### 1. Create a Processing Recipe

**Using GUI** (recommended):
1. Launch PRISMA
2. Go to **Recipe Builder** tab
3. Configure sample, peaks, detector settings
4. Save recipe to workspace

**Manual recipe JSON**:
```json
{
  "sample": "Sample_A",
  "setting": "Setting1",
  "stage": "EX",
  "home_dir": "/path/to/data",
  "images_path": "/path/to/images",
  "control_file": "calibration.imctrl",
  "mask_file": "mask.immask",
  "active_peaks": [...],
  "az_start": -90,
  "az_end": 90,
  "spacing": 5,
  "frame_start": 0,
  "frame_end": 100,
  "step": 1
}
```

### 2. Process Data

Run recipes from the **Process** tab in the GUI, or from the command line — locally
(in-process) or on HPC via pure MPI.

**Using GUI**:
1. Launch PRISMA
2. Go to the **Process** tab
3. Select recipes and start the run (local; remote HPC is experimental)

**Command line (local)**:
```bash
python run_batch_processor.py my_recipe.json
```

> A bare filename is resolved against the workspace `recipes/` directory; pass an
> absolute path to run a recipe stored elsewhere. Run without an argument to process
> every recipe in `recipes/`.

**HPC processing** (pure MPI via mpi4py.futures):
```bash
mpiexec -n 32 python XRD/processing/batch_processor.py
```

### 3. Analyze and Visualize

**Using GUI**:
1. Launch PRISMA
2. Go to **Data Analyzer** tab
3. Load processed Zarr dataset
4. Generate heatmaps and export data

**Command line**:

Launch the Data Analyzer:
```bash
python run_data_analyzer.py
```

For intensity plots without peak fitting, use the integration CLI:
```bash
python run_integration.py my_recipe.json --plots
```

> Strain and d-spacing heatmaps are generated through the Data Analyzer GUI. There is
> no standalone visualization CLI; for scripted use, call the `XRD.visualization` API
> (e.g. `create_visualizations_from_datasets`) directly.

## Project Structure

```
PRISMA/
├── XRD/                              # Main package
│   ├── core/                         # Core processing engine
│   │   ├── pipeline.py               # Top-level orchestration (integrate, fit, load_or_process)
│   │   ├── dispatch.py               # Library-agnostic work distribution (frame/azimuthal modes)
│   │   ├── refinement.py             # Staged GSAS-II refinement with convergence
│   │   ├── processing_utils.py       # Pure helpers: d-spacing, area estimation
│   │   ├── data_structures.py        # Stages enum, GSASParams, PeakParams, XRDDataset
│   │   ├── image_loader.py           # Multi-format image loading (.tif/.tiff, .edf, .edf.GE1–.GE5)
│   │   ├── io.py                     # Zarr save/load
│   │   ├── constants.py              # Physics/algorithm constants
│   │   ├── exceptions.py             # Custom exception hierarchy
│   │   ├── logging_config.py         # Centralized logging
│   │   ├── gsas_processing.py        # Backward-compatibility shim (re-exports new modules)
│   │   └── gsas/                     # GSAS-II abstraction layer
│   │       ├── project.py            # GSAS project setup, log_frame_error, performance config
│   │       ├── integration.py        # 2D→1D azimuthal integration
│   │       └── fitting.py            # Peak fitting / refinement entry points
│   ├── processing/                   # Workflow orchestration
│   │   ├── data_generator.py         # Recipe → processing pipeline
│   │   ├── batch_processor.py        # Multi-recipe batch processing
│   │   ├── batch_processor_subprocess.py  # Subprocess worker for GUI-driven runs
│   │   ├── recipes.py                # Recipe loading/validation
│   │   ├── recipe_validator.py       # Recipe JSON schema validation
│   │   ├── rolling.py                # Rolling-window pre-fit smoothing
│   │   └── sequence_utils.py         # Sequence utilities
│   ├── visualization/                # Output generation
│   │   ├── data_visualization.py     # Heatmap generation from Zarr
│   │   └── plotting.py               # Matplotlib plotting functions
│   ├── gui/                          # PyQt5 GUI applications
│   │   ├── main_launcher.py          # Unified 3-tab launcher (Recipe Builder, Process, Data Analyzer)
│   │   ├── recipe_builder.py         # Recipe creation GUI
│   │   ├── data_analyzer.py          # Dataset visualization GUI
│   │   ├── theme_manager.py          # GUI theming
│   │   ├── workspace_dialog.py       # Workspace selection
│   │   └── widgets/                  # Extracted GUI components
│   │       ├── dataset_browser.py    # Dataset browser widget
│   │       ├── analysis_tab.py       # Analysis tab widget
│   │       ├── plot_canvas.py        # Plot canvas widget
│   │       └── process_tab.py        # Process tab widget (local/remote run launcher)
│   ├── utils/                        # Shared utilities
│   │   ├── config_manager.py         # ~/.prisma/config.json management
│   │   ├── path_manager.py           # Centralized path generation
│   │   ├── calibration.py            # GSAS-II calibration
│   │   ├── update_checker.py         # GitLab release checking
│   │   └── utils.py                  # General helpers
│   ├── hpc/                          # HPC support
│   │   ├── cluster.py                # MPI / serial executor selection
│   │   ├── run_service.py            # Run-service facade (local/remote dispatch)
│   │   ├── local_run_service.py      # Local in-process / subprocess runs
│   │   ├── direct_run_service.py     # Direct (SSH/PBS) remote runs
│   │   ├── remote_run_service.py     # Remote run orchestration (experimental)
│   │   ├── globus_auth.py            # Globus authentication (experimental)
│   │   ├── globus_compute.py         # Globus Compute execution (experimental)
│   │   ├── globus_transfer.py        # Globus data transfer (experimental)
│   │   └── globus_flows.py           # Globus Flows orchestration (experimental)
│   ├── tools/                        # Diagnostic tools
│   │   ├── verify_installation.py    # Installation verification
│   │   ├── check_zarr.py             # Zarr dataset inspection
│   │   ├── recipe_cli.py             # Command-line recipe interface
│   │   └── performance_monitor.py    # Performance analysis
│   ├── launcher.py                   # Packaged 'prisma' console-script entry point
│   └── initialize_gsas_headless.py   # Configure GSAS-II path (headless)
├── tests/                            # Test suite
├── docs/                             # Documentation
├── installer/                        # Windows installer & build system
├── scripts/                          # HPC deployment & build scripts
├── run_prisma.py                     # Unified launcher entry point
├── run_batch_processor.py            # Batch processor CLI
├── run_recipe_builder.py             # Recipe builder launcher
├── run_data_analyzer.py              # Data analyzer launcher
├── run_integration.py                # 2D→1D integration CLI (no peak fitting)
└── pyproject.toml                    # Project configuration
```

## Data Organization

PRISMA uses a structured directory system:

```
Home/
├── Data/                          # Raw images
│   └── {MonthYear}/
│       └── {Sample}/
│           └── {Stage}/
│               ├── Images/        # Diffraction images (.tif/.tiff, .edf, .edf.GE1–.GE5)
│               └── Refs/          # Reference images (optional)
├── Processed/                     # Processed datasets
│   └── {Date}/
│       └── {Sample}/
│           ├── Zarr/              # Compressed Zarr datasets
│           └── Intensity/         # Intensity plots (integration-only runs)
├── Analysis/                      # Analysis outputs
│   └── {Date}/
│       └── {Sample}/
│           ├── *.tiff             # Heatmap visualizations
│           ├── *.csv              # Data exports
│           └── analysis_metadata.json  # Links plots to source datasets
└── Params/
    ├── recipes/                   # Processing recipes (*.json)
    └── analyzer/                  # Saved analyzer settings
```

## Performance

Verified benchmark on ALCF Crux: 20,000-image set, single-peak fit in frame mode, 44 azimuthal bins, 128 nodes x 128 workers, 48 seconds total wall time.

## Documentation

**Browse the docs:** the Markdown sources under [docs/](docs/) are the canonical documentation.

### Getting Started
- **[Installation Guide](docs/INSTALLATION.md)** - Windows installer & manual setup
- **[GSAS-II Setup](docs/GSAS_SETUP.md)** - GSAS-II configuration
- **[Building from Source](docs/BUILDING.md)** - Build & release instructions

### User Guides
- **[Refinement Guide](docs/REFINEMENT_GUIDE.md)** - Peak refinement workflow
- **[Processing Pipeline](docs/PROCESSING_PIPELINE.md)** - Pipeline reference
- **[Data Analyzer Guide](docs/DATA_ANALYZER_GUIDE.md)** - Visualization tool usage
- **[Multi-frame Support](docs/MULTIFRAME_SUPPORT.md)** - EDF/GE5 format support
- **[File Structure](docs/FILESTRUCTURE.md)** - Data organization & naming conventions

### HPC Deployment
- **[Crux Deployment](docs/CRUX_DEPLOYMENT.md)** - Full HPC deployment guide
- **[Crux Quick Start](docs/CRUX_QUICKSTART.md)** - HPC quick start
- **[Remote HPC via Globus](docs/GLOBUS_REMOTE.md)** - GUI-driven remote runs (experimental)

### Developer Reference
- **[Architecture](docs/ARCHITECTURE.md)** - Module map & data flow
- **[Data Structures](docs/DATA_STRUCTURES.md)** - Data class reference
- **[Developer Guide](docs/DEVELOPER_GUIDE.md)** - Dev setup, testing & design principles

## Authors

- **William Gonzalez** - Principal Developer
- **Cinta Lorenzo-Martin** - Materials Science / Domain Lead

## Citation

If you use PRISMA in your research, please cite (paper in progress):

```bibtex
@software{prisma2026,
  title = {PRISMA: Parallel Refinement and Integration System for Multi-Azimuthal Analysis},
  author = {Gonzalez, William and Lorenzo-Martin, Cinta},
  year = {2026},
  version = {1.2.0},
  url = {https://git.aps.anl.gov/parkjs/PRISMA}
}
```

## License

Copyright © 2026, UChicago Argonne, LLC. All Rights Reserved.

PRISMA is distributed under the BSD Open Source License (BSD-3-Clause). See the
[LICENSE](LICENSE) file for the full license text and disclaimer.

GSAS-II is a separate software package with its own license terms, developed by
the Advanced Photon Source, Argonne National Laboratory.

## Acknowledgments

- GSAS-II development team (Advanced Photon Source, Argonne National Laboratory)
- ALCF Crux for HPC testing and validation

## Support

For issues, questions, or contributions:
- **Issues**: [GitLab Issues](https://git.aps.anl.gov/parkjs/PRISMA/-/issues)
- **Documentation**: [docs/](docs/)
- **Contact**: wgonzalez@anl.gov

---

**PRISMA** v1.2.0
