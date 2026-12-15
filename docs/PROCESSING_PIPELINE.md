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

# GSAS Processing Pipeline Guide

## Overview

The PRISMA processing pipeline transforms raw X-ray diffraction (XRD) images into structured peak parameter datasets. It uses **GSAS-II** for 2D→1D integration and peak fitting, wrapped in a parallelized framework (Dask/MPI) for HPC execution.

**Output**: A 4D `XRDDataset` stored as Zarr with dimensions `(peaks × frames × azimuths × measurements)`.

## Architecture

### Core Modules

| Module | Role |
|--------|------|
| `XRD.core.pipeline` | Top-level orchestration: `integrate_images`, `fit_images`, `process_images`, `load_or_process_data`, `subtract_datasets` |
| `XRD.core.dispatch` | Library-agnostic work distribution (frame vs azimuthal modes) |
| `XRD.core.refinement` | Staged GSAS-II refinement with convergence checks (`perform_accurate_refinement`, `_safe_refine`) |
| `XRD.core.gsas.project` | GSAS-II environment + project setup, `log_frame_error`, performance config |
| `XRD.core.gsas.integration` | 2D→1D azimuthal integration |
| `XRD.core.gsas.fitting` | Peak refinement / fitting entry points |
| `XRD.core.processing_utils` | Pure helpers: file prep, d-spacing calc, result extraction |
| `XRD.core.data_structures` | `XRDDataset`, `GSASParams`, `PeakParams`, `Stages` enum |
| `XRD.core.io` | Zarr save/load |
| `XRD.core.image_loader` | Multi-format image loading (.tif, .edf, .edf.GE5) |
| `XRD.core.gsas_processing` | Backward-compatibility shim (re-exports from above modules) |

### Data Flow

```
Recipe JSON
    │
    ▼
GSASParams (configuration)
    │
    ├──► Reference Images ──► process_frame_batch() ──► Reference Values (averaged)
    │                                                          │
    │                                                          ▼
    └──► Sample Images ──► process_frame_batch() ───────► Per-frame peak DataFrames
                            (initialized with ref values)       │
                                                                ▼
                                                         XRDDataset (4D Zarr)
```

## Processing Phases

### Phase 1: Reference Processing

Reference images establish baseline peak parameters. Each reference frame is processed:

1. **Integration**: 2D image → azimuthal 1D histograms via GSAS-II `IntThetaAzMap` + `Integrate`
2. **Peak initialization**: `add_peak(1, ttheta=position)` for each active peak
3. **Background estimation**: `calc_autobkg()` computes automatic background
4. **Background peak refinement** (if background candidates exist):
   - Background intensity refinement (2 steps)
   - Background width refinement (2 steps)
   - Combined position + width refinement
5. **Staged peak refinement** (same as sample frames, see below)
6. **Extraction**: `extract_peak_results()` → DataFrame with `[pos, area, sigma, gamma, d, strain]`

Reference frames return `(peak_results, background_peaks)`. Results are averaged across all reference frames to produce:
- `reference_values`: dict of `{measurement: np.ndarray(n_peaks, n_azimuths)}`
- `ref_bkg`: azimuthally-resolved background peak parameters

### Phase 2: Sample Processing

Each sample frame is processed with reference initialization:

1. **Integration**: Same as reference
2. **Peak initialization**: `add_peak` → `calc_autobkg` → **set reference values**
   - Reference values are applied via full PeakList assignment (`PeakList = new_list`)
   - `calc_autobkg()` runs BEFORE reference assignment to prevent overwriting
3. **Background peak setup**: From reference (`ref_bkg`) or defaults
4. **Dynamic background refinement** (if enabled)
5. **Staged peak refinement** (4 stages, see below)
6. **Extraction**: Same as reference

### Phase 3: Dataset Assembly

Results are assembled into a 4D `XRDDataset`:
- Measurement columns: `['pos', 'area', 'sigma', 'gamma', 'd']`
- Strain calculated from reference d-spacings
- Delta measurements computed for all parameters
- Finalized as Dask arrays, saved to Zarr

## Staged Peak Refinement

The refinement uses a 4-stage strategy. Each stage calls `perform_accurate_refinement()` with `min_iterations=1, max_iterations=3`.

### Stage 1: Area (Intensity)

```python
ref_sequence = [{'area': True, 'pos': False, 'sig': False, 'gam': False}]
```

Fits peak intensity first. Area is the most robust parameter and provides a good foundation.

### Stage 2: Position

```python
ref_sequence = [{'area': False, 'pos': True, 'sig': False, 'gam': False}]
```

Refines peak position (2θ). This determines d-spacing and strain.

### Stage 3: Shape (Sigma → Gamma → Both)

```python
ref_sequence = [
    {'area': False, 'pos': False, 'sig': True,  'gam': False},  # sigma only
    {'area': False, 'pos': False, 'sig': False, 'gam': True},   # gamma only
    {'area': False, 'pos': False, 'sig': True,  'gam': True},   # both together
]
```

Peak shape parameters are refined separately first to avoid correlation, then together.

### Stage 4: Full Refinement

```python
ref_sequence = [{'area': True, 'pos': True, 'sig': True, 'gam': True}]
```

All parameters refined simultaneously for final optimization.

## Convergence Detection

The `perform_accurate_refinement()` function iterates until parameters stop changing:

### Thresholds

| Parameter | Key | Type | Threshold | Unit |
|-----------|-----|------|-----------|------|
| Position | `pos` | Absolute | 0.001 | degrees 2θ |
| Area | `area` | Relative | 0.01 | 1% change |
| Sigma | `sig` | Relative | 0.01 | 1% change |
| Gamma | `gam` | Relative | 0.01 | 1% change |

### Algorithm

```
for each step in ref_sequence:
    save previous_params
    for iteration in [0, max_iterations):
        run GSAS-II refinement (set_peakFlags → refine_peaks)
        validate parameters (physical bounds)
        calculate parameter changes vs previous
        if ALL flagged parameters changed < threshold AND iteration >= min_iterations:
            CONVERGED → break
        update previous_params
    final validation
```

### Key Details

- Only parameters with `True` flags are checked for convergence
- `min_iterations=1` forces at least 2 refinement cycles (iteration 0 always continues)
- Timeout protection: 600s (10 min) per refinement call via `ThreadPoolExecutor`
- Parameter validation enforces: area ≥ 0.1, sigma ≥ 0, gamma ≥ 0, position clipped to limits

## Parameter Validation

Physical bounds are enforced after every refinement iteration and as a final cleanup:

| Parameter | Index | Minimum | Check |
|-----------|-------|---------|-------|
| Position | 0 | limits[0] | Clipped to 2θ limits |
| Area | 1 | 0.1 | Must be positive |
| Sigma | 2 | 0.0 | Must be non-negative (0 = pure Lorentzian) |
| Gamma | 3 | 0.0 | Must be non-negative (0 = pure Gaussian) |

The `_validate_and_correct()` function handles all validation and correction in a single pass.

## Parallel Execution

### Batch Processing

Frames are distributed to workers via round-robin chunking:

```python
chunks = [frames[i::n_workers] for i in range(n_workers)]
# Worker 0: frames 0, 4, 8, ...
# Worker 1: frames 1, 5, 9, ...
# etc.
```

Each worker processes its batch sequentially via `process_frame_batch()`, which calls `_fit_single_histogram()` once per azimuthal histogram in each frame.

### HPC Support

- **Local**: in-process `SerialExecutor` (sequential, no MPI required)
- **HPC**: `mpi4py.futures.MPICommExecutor` (pure MPI; Crux is the supported target). Verified on Crux: 20,000-image set, single-peak fit in frame mode, 44 azimuthal bins, 128 nodes × 128 workers, 48 seconds total wall time.

### Failure Handling

- Per-frame timeout: configurable via `FRAME_TIMEOUT_SECONDS`
- Failed frames return `None` and are tracked in `dataset.failed_frames`
- Failure rate > 10% → abort the entire recipe
- MPI heartbeat pings after each frame to prove worker liveness

## Diagnostic Logging

The pipeline produces structured diagnostic logs prefixed with `[DIAG]`:

| Log Tag | Location | Shows |
|---------|----------|-------|
| `[DIAG] PeakList after add_peak` | After peak initialization | Format and default values |
| `[DIAG] PeakList after calc_autobkg` | After background estimation | Whether peaks were reset |
| `[DIAG] Setting ref values for peak N` | Reference assignment | Exact reference values being applied |
| `[DIAG] PeakList after ref assignment` | After reference application | Whether values persisted |
| `[DIAG] === Stage N ===` | Before each refinement stage | Stage identification |
| `[DIAG] After <stage>` | After each stage | All peak parameter values |
| `[DIAG] FINAL PeakList` | Before extraction | Values going into the dataset |

Inside `perform_accurate_refinement()`:
- Each step logs which parameters are being refined
- Each iteration logs current parameter values
- Convergence checks log per-parameter change vs threshold
- Final values logged after all steps complete

## Key Functions

### `process_frame_batch()` / `_fit_single_histogram()`

`process_frame_batch()` (`XRD.core.gsas.fitting`) is the frame-mode worker executed on each MPI/Dask worker. It integrates and fits a batch of frames, processing each frame fully before the next. For every frame it calls `_fit_single_histogram()` once per azimuthal histogram.

**Input**: batch of `ImageFrameInfo`, `GSASParams`, reference peak arrays, optional `peak_indices`
**Process**: Per frame — integration → (per azimuth) peak init → background → staged refinement → extraction
**Output**: list of per-frame dicts `{'peaks': [DataFrame per peak], 'powder': {...}}`

### `process_images()`

Top-level orchestrator.

**Input**: `GSASParams`, parallel executor
**Process**: Reference processing → averaging → sample processing → dataset assembly
**Output**: `XRDDataset`

### `load_or_process_data()`

Caching wrapper around `process_images()`.

**Input**: `GSASParams`, recipe name, executor
**Process**: Try loading from Zarr → if not found, process and save
**Output**: `XRDDataset`

## Usage

```python
from XRD.core.gsas_processing import load_or_process_data
from XRD.processing.recipes import create_gsas_params_from_recipe

params = create_gsas_params_from_recipe(recipe_dict)
dataset = load_or_process_data(params, "my_recipe", executor=my_executor)
print(f"Shape: {dataset.data.shape}")  # (peaks, frames, azimuths, measurements)
```

### Export a frame as a 1D pattern

The `prisma-export-pattern` command writes a selected frame from either an
integration-only `intensity_data.zarr` store or a processed dataset as a two-column
2θ/intensity `.xy` file. The default combines the frame's azimuth bins by their
mean; the recipe builder's **Auto-detect peaks** file picker can read the result.

```powershell
prisma-export-pattern "path/to/intensity_data.zarr" --list-frames
prisma-export-pattern "path/to/intensity_data.zarr" --frame-index 4 --out pattern.xy
```

Use `--frame-number` to select the stored acquisition frame label. Use
`--azimuth-index` or `--azimuth-angle` to extract one azimuth bin instead of
combining the bins. If PRISMA is being run from a source checkout without an
installed command entry point, use `python -m XRD.tools.export_pattern` with the
same arguments.

### Prepare a pattern from raw images (before any processing)

`prisma-export-pattern` above reads an already-processed Zarr dataset. To get a 1D
pattern on a **fresh** dataset — before any peaks are known or any run has happened —
use `prisma-prepare-pattern`, which runs integration only (2D→1D via GSAS-II, no
fitting) on raw detector images and writes a `.xy` for the Recipe Builder's
**Auto-detect peaks** picker. This breaks the chicken-and-egg where Auto-detect
needs a pattern but a pattern normally only exists after processing.

```powershell
prisma-prepare-pattern recipe.json --out pattern.xy
prisma-prepare-pattern --images "path/to/images" --control cal.imctrl --frame-index 0 --out pattern.xy
```

Requires GSAS-II (integration runs through it), the same as a local run.

## Testing

- `tests/test_refinement.py`: Mocks GSAS-II to test convergence logic and validation
- `tests/test_processing_utils.py`: Tests d-spacing calc, strain calc, result extraction
- `tests/test_data_generator.py`: Tests recipe loading and parameter creation
- `tests/test_gsas_integration.py`: Integration tests (requires GSAS-II binaries)
