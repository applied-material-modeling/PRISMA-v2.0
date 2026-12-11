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

# PRISMA Refinement Guide

## Overview

PRISMA uses GSAS-II for peak fitting via its scriptable Python interface. The refinement system wraps GSAS-II calls with convergence detection, parameter validation, timeout protection, and structured logging.

**Key files**:
- `XRD/core/refinement.py` — Refinement logic, convergence, validation
- `XRD/core/pipeline.py` — Refinement orchestration within the processing loop (`gsas_processing.py` is a backward-compat shim)
- `XRD/core/gsas/fitting.py` — GSAS-II peak fitting entry points

## Why Staged Refinement?

Peak fitting with 4 coupled parameters (position, area, sigma, gamma) in one step often fails for noisy XRD data. The staged approach decouples parameters to improve convergence:

1. **Area first**: Most robust — scales linearly with peak intensity
2. **Position next**: Depends on area being reasonable to locate the peak center
3. **Shape last**: Sigma (Gaussian width) and gamma (Lorentzian width) are correlated; refining separately then together breaks the correlation
4. **Full refinement**: Final combined optimization with all parameters free

This produces more reliable fits than refining everything simultaneously.

## Refinement Functions

### `perform_fast_refinement(histo, peak_ref, back_ref)`

Single-pass refinement with no iteration. Used for quick initial fits.

- Sets peak flags via `histo.set_peakFlags(peak_ref)`
- Sets background flags via `histo.ref_back_peak()`
- Runs `histo.refine_peaks(mode='hold')`
- Returns `True`/`False` for success/failure

### `perform_accurate_refinement(histo, params, min_iterations, max_iterations, ref_sequence, back_sequence)`

Multi-step iterative refinement with convergence detection.

**Parameters**:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `histo` | required | GSAS-II histogram object |
| `params` | required | GSASParams (provides `limits` for validation) |
| `min_iterations` | 0 | Minimum iterations before allowing convergence |
| `max_iterations` | 5 | Maximum iterations per step |
| `ref_sequence` | all True | List of peak refinement flag dicts |
| `back_sequence` | all False | List of background refinement flag lists |

**Returns**: `True` always (failures are logged, not raised).

## Refinement Flag Format

### Peak Flags

Dictionary with abbreviated parameter names:

```python
{'area': True, 'pos': False, 'sig': True, 'gam': True}
```

**Key naming convention**: `'sig'` and `'gam'` (NOT `'sigma'`/`'gamma'`). This matches the convergence detection keys and GSAS-II's scriptable API.

### Background Flags

4-element boolean list:

```python
[refine_pos, refine_int, refine_sig, refine_gam]
```

Example: `[False, True, False, False]` — refine only background intensity.

## The 4-Stage Refinement Strategy

Each stage in `_fit_single_histogram()` (`XRD.core.gsas.fitting`) calls `perform_accurate_refinement(min_iterations=1, max_iterations=3)`:

### Stage 1: Area

```python
ref_sequence = [{'area': True, 'pos': False, 'sig': False, 'gam': False}]
```

Only peak intensity varies. Position and shape are held fixed.

### Stage 2: Position

```python
ref_sequence = [{'area': False, 'pos': True, 'sig': False, 'gam': False}]
```

Only 2θ position varies. This determines d-spacing and strain.

### Stage 3: Shape

```python
ref_sequence = [
    {'area': False, 'pos': False, 'sig': True,  'gam': False},  # Step 1: sigma only
    {'area': False, 'pos': False, 'sig': False, 'gam': True},   # Step 2: gamma only
    {'area': False, 'pos': False, 'sig': True,  'gam': True},   # Step 3: both
]
```

Three sub-steps within one `perform_accurate_refinement` call. Each sub-step gets its own convergence loop.

### Stage 4: Full

```python
ref_sequence = [{'area': True, 'pos': True, 'sig': True, 'gam': True}]
```

All parameters free for final combined optimization.

## Convergence Algorithm

```
for each step in ref_sequence:
    record previous_params from PeakList
    for iteration in [0, max_iterations):
        1. Set peak flags (set_peakFlags)
        2. Set background flags (ref_back_peak)
        3. Run GSAS-II refinement (refine_peaks mode='hold')
        4. Read current_params from PeakList
        5. Validate physical bounds
        6. Calculate parameter changes:
           - pos: |new - old|           (absolute, degrees)
           - area: |new - old| / |old|  (relative)
           - sig:  |new - old| / |old|  (relative)
           - gam:  |new - old| / |old|  (relative)
        7. For each flagged parameter:
           if change > threshold → not converged
        8. If converged AND iteration >= min_iterations → break
    final validation pass
```

### Convergence Thresholds

| Parameter | Key | Type | Threshold |
|-----------|-----|------|-----------|
| Position | `pos` | Absolute | 0.001° |
| Area | `area` | Relative | 1% (0.01) |
| Sigma | `sig` | Relative | 1% (0.01) |
| Gamma | `gam` | Relative | 1% (0.01) |

### min_iterations Behavior

With `min_iterations=1`:
- Iteration 0: always continues (0 < 1)
- Iteration 1: may converge if changes are small
- Effect: at least 2 GSAS-II refinement calls per step

## Parameter Validation

The `_validate_and_correct()` function enforces physical bounds after every iteration and as final cleanup:

| Parameter | Index | Rule | Correction |
|-----------|-------|------|------------|
| Position | 0 | `limits[0] <= pos <= limits[1]` | Clipped to nearest limit |
| Area | 1 | `area >= 0` | Set to 0.1 |
| Sigma | 2 | `sigma >= 0` | Set to 0.0 (zero = pure Lorentzian) |
| Gamma | 3 | `gamma >= 0` | Set to 0.0 (zero = pure Gaussian) |

Returns `True` if all values were valid, `False` if corrections were needed.

## Timeout Protection

Each `_safe_refine()` call wraps GSAS-II in a `ThreadPoolExecutor` with a 600-second (10-minute) timeout:

```python
with ThreadPoolExecutor(max_workers=1) as executor:
    future = executor.submit(do_refine)
    return future.result(timeout=600)
```

If GSAS-II hangs (common with bad/noisy data), the timeout fires and the step is skipped.

## Background Peak Handling

### Reference Frames

Background peaks refined in 3 stages before peak refinement:
1. Background intensity refinement (2 steps)
2. Background intensity + width refinement (2 steps)
3. Combined position + width refinement

Peak flags are ALL `False` during background-only refinement.

### Sample Frames

If reference background peaks exist (`ref_bkg`), they are applied with the averaged reference values. Otherwise, default background peaks are added.

Dynamic background refinement (if enabled) runs a limited background-only refinement before the staged peak refinement.

## Diagnostic Logging

### In `refinement.py`

All `perform_accurate_refinement()` calls produce `logger.info` output:

```
  Refinement step 1/1: refining [area]
    Before: P0[pos=8.4500 area=234.50 sig=0.0230 gam=0.0150]
    Iter 1: P0[pos=8.4500 area=267.33 sig=0.0230 gam=0.0150]
    Peak 0 area: change=0.139932 > threshold=0.01 (not converged)
    Iter 2: P0[pos=8.4500 area=271.02 sig=0.0230 gam=0.0150]
    Converged after 2 iterations
  Final values: P0[pos=8.4500 area=271.02 sig=0.0230 gam=0.0150]
```

### In `gsas_processing.py`

Diagnostic logs prefixed with `[DIAG]`:

```
[DIAG] PeakList after add_peak (frame 0, az 0): len=3, elem_len=4, values=[...]
[DIAG] PeakList after calc_autobkg (frame 0, az 0): values=[...]
[DIAG] Setting ref values for peak 0: pos=8.4523 area=267.33 sig=0.0231 gam=0.0148
[DIAG] PeakList after ref assignment (frame 0, az 0): values=[...]
[DIAG] === Stage 1: Area refinement ===
[DIAG] After area: [...]
[DIAG] === Stage 2: Position refinement ===
...
[DIAG] FINAL PeakList for extraction (frame 0, az 0): [...]
```

## Debugging Refinement Issues

### Symptoms and Likely Causes

| Symptom | Likely Cause |
|---------|-------------|
| All parameters constant across frames | PeakList assignment not persisting (property returns copy) |
| Only area varies, others constant | Reference values not applied; all frames start from same defaults |
| Sigma/gamma always at 0.001 | Values going negative, being clamped by validation |
| Very slow processing | GSAS-II hanging near timeout; check data quality |
| `FRAME_ERROR` in logs | Integration or refinement failure; check image quality |

### How to Investigate

1. Run with logging level `INFO` (default)
2. Check `[DIAG]` logs for:
   - Do PeakList values change after `add_peak`?
   - Do reference values persist after assignment?
   - Does `calc_autobkg` reset the PeakList?
   - Do values change between refinement stages?
3. Compare `[DIAG] FINAL PeakList` values across multiple frames
   - If identical → reference assignment or refinement not working
   - If area varies but others don't → check convergence thresholds
