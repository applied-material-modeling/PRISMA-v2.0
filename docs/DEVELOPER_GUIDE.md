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

# PRISMA Developer Guide

## Development Environment Setup

### Prerequisites

- Python 3.11+
- GSAS-II (installed separately, see `docs/GSAS_SETUP.md`)
- Git

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd PRISMA

# Create virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install PRISMA in development mode
pip install -e .

# Verify installation
python -m XRD.tools.verify_installation
```

### GSAS-II Configuration

GSAS-II must be installed separately and its path configured:

1. Install GSAS-II (see `docs/GSAS_SETUP.md`)
2. Set the path in `~/.prisma/config.json`:
   ```json
   {"gsas_path": "/path/to/GSAS-II"}
   ```
3. Or use the GUI: Tools → Set GSAS-II Path

## Running Tests

### Full Test Suite

```bash
pytest tests/ -x --tb=short
```

### With Coverage

```bash
pytest tests/ --cov=XRD --cov-report=html
# Open coverage_html/index.html
```

### Specific Test Files

```bash
# Core refinement logic
pytest tests/test_refinement.py -v

# Data structures
pytest tests/test_xrd_dataset.py -v

# Processing utilities
pytest tests/test_processing_utils.py -v

# Integration tests (requires GSAS-II)
pytest tests/test_gsas_integration.py -v
```

### Test Fixtures

Common fixtures in `tests/conftest.py`:
- Mock GSAS-II histogram objects
- Sample `GSASParams` configurations
- Temporary directories for test outputs

## Code Style

### Tools

Configured in `pyproject.toml`:

| Tool | Purpose | Config |
|------|---------|--------|
| **Ruff** | Fast linter + formatter | `pyproject.toml [tool.ruff]` |
| **Black** | Code formatter | `pyproject.toml [tool.black]` |
| **isort** | Import sorter | `pyproject.toml [tool.isort]` |
| **MyPy** | Static type checker | `pyproject.toml [tool.mypy]` |

### Running Linters

```bash
# Check with ruff
ruff check XRD/

# Format with black
black XRD/

# Sort imports
isort XRD/

# Type check
mypy XRD/
```

### Pre-commit Hooks

Configured in `.pre-commit-config.yaml`. Install:

```bash
pre-commit install
```

## Project Conventions

### Logging

All modules use centralized logging via `XRD.core.logging_config`:

```python
import logging
logger = logging.getLogger(__name__)

# Standard levels:
logger.debug("Internal detail")      # Developer debugging
logger.info("Processing step")       # User-visible progress
logger.warning("Recoverable issue")  # Non-fatal problems
logger.error("Failed operation")     # Errors
```

**Diagnostic logs** use `[DIAG]` prefix and `logger.info` level:
```python
logger.info(f"[DIAG] PeakList after refinement: {values}")
```

**Frame errors** use `log_frame_error()` for consistent `FRAME_ERROR:` prefix:
```python
from XRD.core.gsas.project import log_frame_error
log_frame_error(frame_index, "Integration failed: ...")
```

### Exception Handling

Use custom exceptions from `XRD.core.exceptions`:

```python
from XRD.core.exceptions import ConfigurationError, ProcessingError

raise ConfigurationError(
    "Invalid peak configuration",
    details={"peak": peak_name, "position": pos}
)
```

### Import Ordering

1. Standard library
2. Third-party packages
3. `XRD` package imports

Heavy dependencies (GSAS-II, matplotlib) use lazy imports:
```python
def my_function():
    from XRD.visualization.plotting import plot_intensity_patterns
    ...
```

### Data Conventions

- Peak parameters: `[pos, area, sigma, gamma]` — indices 0,1,2,3
- Refinement flag keys: `'pos'`, `'area'`, `'sig'`, `'gam'` (abbreviated)
- Data column names: `'pos'`, `'area'`, `'sigma'`, `'gamma'`, `'d'`, `'strain'` (full names)
- Background peak format: `[pos, flag, int, flag, sig, flag, gam, flag]` (8-element)

## Design Principles

These principles guide how we improve and maintain the codebase.

### 1. Fail Fast, Fail Loud

The codebase must NEVER silently fail. Every function should validate inputs at the boundary, raise clear exceptions with actionable messages immediately, and never proceed in an invalid state.

```python
# BAD - silent for 2 hours on HPC
def process_images(images_path):
    frames = ImageLoader.discover_frames(images_path)
    for frame in frames:  # silently does nothing if empty
        ...

# GOOD - fails immediately with clear message
def process_images(images_path):
    if not os.path.exists(images_path):
        raise PathNotFoundError(f"images_path does not exist: {images_path}")
    frames = ImageLoader.discover_frames(images_path)
    if not frames:
        raise NoImagesFoundError(f"No supported images in: {images_path}")
    ...
```

### 2. Validate at Boundaries, Trust Internally

- **Public functions**: Validate all inputs, raise on invalid
- **Private functions**: Can assume valid inputs (caller validated)
- **Entry points (CLI, GUI, API)**: Strictest validation
- **HPC/Long-running**: Validate EVERYTHING before expensive operations

### 3. Errors Must Be Actionable

Bad: `"Error processing data"`
Good: `"No .tif files found in /eagle/project/data/raw-images/. Expected 100+ frames."`

### 4. Never Swallow Exceptions Silently

```python
# BAD
try:
    risky_operation()
except Exception:
    pass

# GOOD
try:
    risky_operation()
except SpecificError as e:
    logger.warning(f"Non-critical failure: {e}")
```

### 5. Idempotency — Same Input = Same Output

Operations should be safely re-runnable. If a job crashes and restarts, it should detect already-processed data and skip it, not create duplicates or corrupt state.

```python
# BAD - appends every time, duplicates on restart
with open(output, 'a') as f:
    f.write(result)

# GOOD - overwrites atomically
with open(output + '.tmp', 'w') as f:
    f.write(result)
os.replace(output + '.tmp', output)
```

### 6. Progress Visibility for Long Operations

For any operation >5 seconds, report progress (X of Y, percentage, ETA) and log checkpoints.

```python
for i, frame in enumerate(frames):
    if i % 100 == 0:
        logger.info(f"Processing frame {i}/{len(frames)} ({100*i/len(frames):.1f}%)")
    process(frame)
```

### 7. Reproducibility — Scientific Imperative

Same inputs must produce same outputs. Track versions in output metadata, use deterministic processing order, and log all parameters.

```python
metadata = {
    "prisma_version": __version__,
    "gsas_version": G2sc.__version__,
    "python_version": sys.version,
    "processing_params": params.to_dict(),
    "timestamp": datetime.utcnow().isoformat(),
}
```

### 8. Clean Resource Management

Always clean up files, connections, memory, and Dask clusters using context managers or `try/finally`.

```python
# GOOD - guaranteed cleanup
from XRD.hpc.cluster import get_executor
from XRD.core.pipeline import load_or_process_data

with get_executor() as executor:
    load_or_process_data(params, executor=executor)
```

### 9. Single Source of Truth

Don't duplicate configuration or state. One place to define, everywhere else references it.

```python
# GOOD - centralized in constants.py
from XRD.core.constants import DETECTOR_PRESETS
preset = DETECTOR_PRESETS["Pilatus_2M"]
```

### 10. Defensive Data Handling

Protect against corrupt/unexpected data from external sources (GSAS-II, user files).

```python
d_spacing = gsas_result.get('d')
if d_spacing is None or not np.isfinite(d_spacing):
    logger.warning(f"Invalid d-spacing from GSAS: {d_spacing}")
    return None
if d_spacing <= 0:
    raise ValueError(f"Non-physical d-spacing: {d_spacing}")
```

### 11. Modularity — Composable Pipelines

Each processing step should be self-contained, swappable, and composable. This enables replacing components (e.g., a faster integrator) without rewriting the pipeline, and prevents code duplication across processing modes.

## Common Development Tasks

### Adding a New Peak Type

1. Define the peak in a recipe JSON under `active_peaks`:
   ```json
   {
     "name": "Austenite",
     "miller_index": "111",
     "position": 6.5,
     "limits": [6.0, 7.0]
   }
   ```
2. Add to `available_peaks` in recipe if it should be treated as a background peak for other measurements

No code changes needed — the system handles arbitrary peaks via the `PeakParams` dataclass.

### Adding a New Measurement Column

1. Update `measurement_cols` in `XRD.core.pipeline.fit_images()`:
   ```python
   measurement_cols = ['pos', 'area', 'sigma', 'gamma', 'd', 'new_col']
   ```
2. Populate it in `extract_peak_results()` (`XRD.core.processing_utils`)
3. Update `XRDDataset` initialization (`XRD.core.data_structures`) to handle the new column
4. Add tests for the new column

### Modifying the Refinement Strategy

The refinement sequence is in `XRD.core.gsas.fitting._fit_single_histogram()`:

```python
# To add a new stage:
perform_accurate_refinement(current_histo, params, 1, 3,
    ref_sequence=[{'area': True, 'pos': True, 'sig': False, 'gam': False}],
    back_sequence=[[False, False, False, False]])
```

Convergence thresholds are in `perform_accurate_refinement()` in `XRD.core.refinement`:
```python
thresholds = {'pos': 0.001, 'area': 0.01, 'sig': 0.01, 'gam': 0.01}
```

### Debugging Processing Failures

1. **Check logs**: Processing produces detailed `[DIAG]` logs at INFO level
2. **Run single frame**: Use `XRD.core.gsas.fitting.process_frame_batch()` directly with verbose logging
3. **Common issues**:
   - `FRAME_ERROR: Integration failed` → Bad image or wrong calibration file
   - `Refinement exceeded 10 minute timeout` → Noisy data causing GSAS-II to hang
   - `Too many frames failed (>10%)` → Systematic data quality issue
4. **Zarr inspection**: Use `XRD/tools/check_zarr.py` to inspect saved datasets

### Running on HPC

See `docs/CRUX_DEPLOYMENT.md` for Crux setup.

Key differences from local execution:
- `cluster.py` auto-detects MPI and uses `mpi4py.futures.MPICommExecutor` (yields an `MPIPoolExecutor` at rank 0); the local fallback is the in-process `SerialExecutor`
- GSAS-II output suppressed (`SetPrintLevel("none")`) to avoid I/O bottleneck
- Frame timeout protection uses `signal.SIGALRM` (Unix only)
- Slingshot/InfiniBand transport is handled at the MPI layer

## File Organization

See `docs/FILESTRUCTURE.md` for the complete output directory structure.

Key paths:
- **Zarr output**: `{Home}/Processed/{Date}/{Sample}/Zarr/{ParamsString}/`
- **Analysis**: `{Home}/Analysis/{Date}/{Sample}/`
- **Recipes**: `{Home}/Params/recipes/`
- **Logs**: `{Home}/logs/`

## Release Process

1. Update version in `XRD/__init__.py`
2. Update `CHANGELOG.md`
3. Run full test suite: `pytest tests/`
4. Tag release: `git tag v{version}`
5. Create a GitLab release with the installer attached

## Roadmap

Planned refactors to improve maintainability (none affect user-facing behavior):

- **Controller split**: extract `DataController` and `InteractionController` from
  `XRD/gui/data_analyzer.py` to separate data handling from UI interaction.
- **UI decomposition**: break `DataAnalyzer.setup_ui()` into smaller, reusable
  layout components.
