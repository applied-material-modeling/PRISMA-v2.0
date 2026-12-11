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

# Data Analyzer Guide

## Overview
The **Data Analyzer** (`XRD.gui.data_analyzer`) is the primary interface for visualizing and analyzing processed XRD data in PRISMA. Refactored in v1.1 into modular widgets under `XRD/gui/widgets/` to improve maintainability and testability.

## User Guide

### 1. Loading Data
- **Single Dataset**: File > Load Dataset...
- **Batch Load**: File > Batch Load Folder... (select a directory containing multiple Zarr datasets)
  - Uses `widgets.dataset_browser.BulkLoadWorker` for background loading.
  - Progress is tracked via `widgets.dataset_browser.BulkLoadProgressDialog`.

### 2. Visualization
Each dataset can be analyzed in multiple tabs.
- **Analysis Tabs** (`widgets.analysis_tab.HeatmapTab` / `ScatterplotTab`, both subclassing `BaseAnalysisTab`):
  - **Measurement**: Choose between `pos`, `area`, `sigma`, `gamma`, `d`, `intensity`, `fwhm`, `strain`, `wR` (weighted R-factor / GOF), `chi2`, `fit_ok`, plus position/area/sigma/gamma ESDs.
  - **Transformations**: Apply Delta (vs initial time), Absolute, or Percentage change.
  - **Graphing Mode**: Standard, Robust, Log-Likelihood modes.
  - **Frame/Time Range**: Filter data by specific timepoints or frame indices.
- **Selection**:
  - Drag a box on the heatmap to select a region.
  - Average values for the selected region are displayed in the "Selection Analysis" panel.
  - Selection events are emitted via `selectionBoxRequested` signal.

### 3. Comparing Datasets
- Load multiple datasets.
- Use the **Batch Comparison** panel (left sidebar) to apply settings across all loaded datasets.
- Export aggregate statistics to CSV/Excel.

---

## Developer Reference

### Module Structure
```
XRD/gui/
├── data_analyzer.py       # Main window controller
└── widgets/
    ├── __init__.py        # Exports
    ├── analysis_tab.py    # Analysis settings & controls
    ├── dataset_browser.py # Loading & list management
    └── plot_canvas.py     # Matplotlib integration
```

### Key Components

#### `BaseAnalysisTab` (in `widgets/analysis_tab.py`)
Base class encapsulating the controls shared by a single analysis view. The
concrete tabs are `HeatmapTab` and `ScatterplotTab`, which subclass it.
- **Signals**:
  - `plotRequested(params, mode)`: Emitted when user requests a plot.
  - `selectionBoxRequested(frame_start, frame_end, az_start, az_end)`: Emitted for selection preview.
- **Usage**:
  ```python
  tab = HeatmapTab("Tab Name", dataset)
  tab.plotRequested.connect(main_window.on_plot_requested)
  layout.addWidget(tab)
  ```

#### `PlotCanvas` (in `widgets/plot_canvas.py`)
Handles Matplotlib figure and plotting logic.
- **Methods**:
  - `plot_heatmap(data, ...)`: Renders heatmap with seaborn.
  - `draw_selection_box(...)`: Overlays selection rectangle.
  - `configure_axis_formatting(...)`: Handles custom ticks for time/azimuth.

#### `DatasetListWidget` (in `widgets/dataset_browser.py`)
Manages the list of loaded datasets in the sidebar.
- **Methods**:
  - `add_dataset(path, dataset)`: Adds entry with formatted label.
  - `get_selected_datasets()`: Returns list of `XRDDataset` objects.

### Testing
Widget-level tests live alongside other GUI tests in `tests/`. Set `PRISMA_TESTING=1` to bypass GSAS-II dependencies for pure GUI logic testing.

```bash
set PRISMA_TESTING=1
pytest tests/ -v -k "widget or analyzer"
```
