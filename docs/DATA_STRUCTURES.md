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

# PRISMA Data Structures Reference

## Overview

This document describes all data structures used in the PRISMA pipeline, from configuration through processing to storage.

## Enums

### `Stages` (`core/data_structures.py`)

Acquisition mode for an XRD dataset. Controls whether the depth/frame axis is interpreted as time (in-situ) or position/depth (ex-situ snapshots).

| Value | Name | Description |
|-------|------|-------------|
| 0 | `IN` | In-situ — continuous acquisition during a process; Y-axis = time |
| 1 | `EX` | Ex-situ — snapshot scan(s); Y-axis = depth/position |

**Legacy names accepted on input** (recipes and saved Zarr metadata from PRISMA ≤1.1.0): `CONT` → `IN`; `BEF`, `AFT`, `DELT` → `EX`. Use `XRD.core.data_structures.stage_from_string(name)` to resolve a string from any version.

## Configuration Dataclasses

### `PeakParams` (`core/data_structures.py`)

Configuration for a single diffraction peak.

| Field | Type | Description |
|-------|------|-------------|
| `name` | `str` | Human-readable peak name (e.g., "Martensite") |
| `miller_index` | `str` | Miller index (e.g., "211") |
| `position` | `float` | Expected peak position in 2θ degrees |
| `limits` | `tuple[float, float]` | 2θ range for this peak (lower, upper) |

### `GSASParams` (`core/data_structures.py`)

Complete processing configuration. Created from recipe JSON via `create_gsas_params_from_recipe()`.

#### Required Fields

| Field | Type | Description |
|-------|------|-------------|
| `home_dir` | `str` | Root directory for output data |
| `images_path` | `str` | Path to images directory |
| `refs_path` | `Optional[str]` | Path to reference images (None if no refs) |
| `control_file` | `str` | GSAS-II calibration file (.imctrl) |
| `mask_file` | `str` | Detector mask file (.immask) |
| `intplot_export` | `Union[bool, str]` | `False` (peak-fit mode), `True` or `"plots"` (powder + plots), `"zarr_only"`/`"zarr"`/`"data_only"` (powder only) |
| `sample` | `str` | Sample identifier |
| `setting` | `str` | Experimental setting name |
| `stage` | `Stages` | Experimental stage enum |
| `notes` | `str` | Free-text notes |
| `exposure` | `str` | Exposure information |
| `active_peaks` | `List[PeakParams]` | Peaks to fit (at least 1 required) |
| `azimuths` | `tuple[float, float]` | Azimuthal range (start, end) degrees |
| `frames` | `tuple[int, int]` | Frame range (start, end); -1 = all |
| `spacing` | `int` | Azimuthal bin width in degrees |
| `step` | `int` | Frame step interval |
| `pixel_size` | `tuple[float, float]` | Detector pixel size in microns |
| `wavelength` | `float` | X-ray wavelength in Angstroms |
| `detector_size` | `tuple[int, int]` | Detector dimensions in pixels |

#### Optional Fields

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `available_peaks` | `List[PeakParams]` | `[]` | Background/interference peaks |

#### Derived Properties

| Property | Returns | Description |
|----------|---------|-------------|
| `limits` | `tuple[float, float]` | Combined 2θ limits across all peaks |
| `backgrounds` | `tuple[float, float]` | Same as limits |
| `num_peaks` | `int` | Number of active peaks |
| `miller` | `int` | Miller index of first peak |

#### Key Methods

| Method | Returns | Description |
|--------|---------|-------------|
| `get_active_peak_positions()` | `List[float]` | 2θ positions of active peaks |
| `get_background_candidates(limits)` | `List[float]` | Background peak positions within limits |
| `get_miller_indices()` | `List[str]` | Miller indices for all active peaks |
| `total_angle()` | `float` | Total azimuthal coverage |
| `image_file()` | `str` | Path to images directory |
| `ref_file()` | `str` | Path to references directory |
| `save_path(timestamp)` | `str` | Generated Zarr save path |
| `filename()` | `str` | Parameter-encoded filename string |

## GSAS-II Data Formats

### Foreground PeakList (Scriptable)

4-element list per peak, stored in `histo.PeakList`:

```
[pos, area, sigma, gamma]
```

| Index | Name | Description |
|-------|------|-------------|
| 0 | `pos` | Peak position (2θ degrees) |
| 1 | `area` | Peak area/intensity |
| 2 | `sigma` | Gaussian width parameter |
| 3 | `gamma` | Lorentzian width parameter |

Example: `[[8.45, 234.5, 0.023, 0.015], [8.62, 189.3, 0.021, 0.012]]`

### Background peaksList

8-element list per background peak, stored in `histo.Background[1]['peaksList']`:

```
[pos, refine_pos, intensity, refine_int, sigma, refine_sig, gamma, refine_gam]
```

| Index | Name | Description |
|-------|------|-------------|
| 0 | position | Peak 2θ position |
| 1 | refine flag | Boolean: refine position? |
| 2 | intensity | Peak intensity |
| 3 | refine flag | Boolean: refine intensity? |
| 4 | sigma | Gaussian width |
| 5 | refine flag | Boolean: refine sigma? |
| 6 | gamma | Lorentzian width |
| 7 | refine flag | Boolean: refine gamma? |

### Refinement Flags

Dictionary controlling which peak parameters vary during refinement:

```python
{'area': True, 'pos': False, 'sig': True, 'gam': True}
```

**Key naming convention**: Uses abbreviated names `'sig'` and `'gam'` (not `'sigma'`/`'gamma'`). This matches the convergence detection keys in `_calculate_parameter_changes()`.

### Background Refinement Flags

4-element boolean list:

```python
[refine_pos, refine_int, refine_sig, refine_gam]
```

## Processing Results

### Per-Peak DataFrame

Output from `extract_peak_results()` for one peak at one (frame, azimuth):

| Column | Type | Description |
|--------|------|-------------|
| `pos` | float | Peak position (2θ) |
| `area` | float | Peak area/intensity |
| `sigma` | float | Gaussian width |
| `gamma` | float | Lorentzian width |
| `azimuth` | float | Azimuth angle (degrees) |
| `frame` | int | Frame index |
| `d` | float | d-spacing (Angstroms) |
| `strain` | float | Strain relative to reference |

## XRDDataset (`core/data_structures.py`)

### Overview

Unified 4D data container backed by NumPy/Dask arrays and Zarr storage.

### Shape

```
(n_peaks, n_frames, n_azimuths, n_measurements)
```

Example: `(3, 100, 72, 22)` = 3 peaks, 100 frames, 72 azimuthal bins, 22 measurements

### Measurement Columns

Per-peak per-frame per-azimuth values are stored as columns in the 4D array. Pre-allocated columns:

| Column | Description |
|--------|-------------|
| `pos` | Peak position (2θ, degrees) |
| `area` | Integrated intensity |
| `sigma` | Gaussian width |
| `gamma` | Lorentzian width |
| `d` | d-spacing (Å) |
| `intensity` | Peak intensity (counts) |
| `fwhm` | Full width at half max (degrees) |
| `wR` | Weighted R-factor (per-frame goodness-of-fit) |
| `chi2` | Chi-squared statistic |
| `fit_ok` | Presence/quality flag (1.0 valid, 0.0 rejected, NaN indeterminate) |
| `pos_esd`, `area_esd`, `sigma_esd`, `gamma_esd` | Estimated standard deviations |
| `raw_snr` | Model-free peak-height SNR over the peak window (presence fallback when no area ESD) |
| `local_rwp` | Per-peak local weighted R-factor over the peak window (per-peak goodness-of-fit) |

Note: GOF/r-factor (`wR`/`chi2`) live as per-frame columns in the same 4D measurement axis, not as separate metadata.

**Peak-presence validation (suppression):** when a listed peak is not actually
present in an azimuth (or its fit is pathological), `compute_fit_ok` flags it
`fit_ok != 1`. Unless `GSASParams.suppress_rejected_peaks` is `False`, the pipeline
then writes **NaN** (the missing-data sentinel) for that cell's physical and derived
columns (`pos`, `area`, `sigma`, `gamma`, `d`, `intensity`, `fwhm`, `strain`/`delta *`)
so absent peaks never store junk. The diagnostics above (`fit_ok`, `wR`, `chi2`, the
`*_esd` columns, `raw_snr`, `local_rwp`) are retained so a *rejected* peak stays
distinguishable from one that was *never fit* (all-NaN including `fit_ok`).

Additional columns added during finalization:
- `strain`, `abs strain` — computed from d-spacing vs reference
- `delta d`, `delta strain`, `delta area`, `delta sigma`, `delta gamma`, `delta fwhm`, `delta pos`, `delta intensity` — frame-to-frame differences

### Key Attributes

| Attribute | Type | Description |
|-----------|------|-------------|
| `data` | `dask.array` | Main 4D data array (None until finalized) |
| `col_idx` | `dict` | Column name → index mapping |
| `n_peaks` | `int` | Number of peaks |
| `n_frames` | `int` | Number of frames |
| `n_azimuths` | `int` | Number of azimuthal bins |
| `measurement_cols` | `list` | Column names |
| `peak_miller_indices` | `np.ndarray` | Miller indices per peak |
| `reference_values` | `dict` | Reference measurement arrays |
| `reference_d` | `np.ndarray` | Reference d-spacings |
| `failed_frames` | `list` | Indices of failed frames |
| `params` | `GSASParams` | Processing parameters |

### Key Methods

| Method | Description |
|--------|-------------|
| `set_frame_data(peak, frame, df)` | Store DataFrame for one (peak, frame) |
| `finalize()` | Convert numpy → Dask, compute finalized arrays |
| `calculate_strain(ref_d)` | Compute strain from d-spacing |
| `calculate_delta(measurement)` | Compute delta (value - azimuthal mean) |
| `save(path)` | Save to Zarr with metadata |
| `load(path, params)` | Load from Zarr |

### Zarr Storage Format

```
{zarr_path}/
├── data.zarr/           # Main 4D array (peaks × frames × azimuths × measurements)
├── frame_numbers.zarr/  # Frame index array
├── azimuth_angles.zarr/ # Azimuth angle array
└── metadata.json        # Dataset metadata
```

#### metadata.json

```text
{
  "n_peaks": 3,
  "n_frames": 100,
  "n_azimuths": 72,
  "measurement_cols": ["pos", "area", "sigma", "gamma", "d"],
  "col_idx": {"pos": 0, "area": 1, "sigma": 2, "gamma": 3, "d": 4},
  "peak_miller_indices": ["110", "200", "211"],
  "created": "2025-10-22T14:30:22",
  "params": { ... }
}
```

## Reference Values

### Structure

Dictionary of measurement arrays, created by averaging reference frame results:

```python
reference_values = {
    'pos':   np.ndarray(n_peaks, n_azimuths),  # float32
    'area':  np.ndarray(n_peaks, n_azimuths),
    'sigma': np.ndarray(n_peaks, n_azimuths),
    'gamma': np.ndarray(n_peaks, n_azimuths),
    'd':     np.ndarray(n_peaks, n_azimuths),
}
```

### Usage

- `reference_values['pos'][peak_idx, az_idx]` → reference position for peak at azimuth
- Used to initialize sample frame PeakList before refinement
- `reference_values['d']` used separately for strain calculation

### Reference Background Peaks

```python
ref_bkg = [
    # Per-azimuth list of background peaks
    [  # Azimuth 0
        [pos, False, intensity, False, sigma, False, gamma, False],
        ...
    ],
    [  # Azimuth 1
        ...
    ],
    ...
]
```

Indexed as: `ref_bkg[azimuth_index][peak_index][parameter_index]`
