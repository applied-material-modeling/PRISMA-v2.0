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

# GSAS-II Setup Guide for PRISMA

PRISMA requires a local installation of GSAS-II to perform diffraction analysis.
This page is a focused GSAS-II reference; for the full end-to-end install (PRISMA
+ Python deps + GSAS-II), see [INSTALLATION.md](INSTALLATION.md).

## 1. Install GSAS-II

Clone GSAS-II from the official repository:

```bash
git clone https://github.com/AdvancedPhotonSource/GSAS-II.git
```

Note the resulting directory (e.g. `C:\GSAS-II` or `~/GSAS-II`).

## 2. Register GSAS-II with PRISMA (recommended)

Run the headless initializer once, pointing it at your GSAS-II directory. This
validates the installation, installs the `G2script` import shortcut, and records
the path in `~/.prisma/config.json` so PRISMA finds GSAS-II automatically on
every launch:

```bash
python XRD/initialize_gsas_headless.py /path/to/GSAS-II
```

Run without an argument to be prompted interactively.

## 3. Environment-variable override (HPC / headless)

PRISMA also honors the `GSAS2DIR` environment variable, which takes precedence
and is convenient on clusters where a shared GSAS-II build is used:

### Linux / macOS
Add to your `.bashrc` or `.zshrc`:
```bash
export GSAS2DIR="/path/to/GSAS-II"
```

### Windows (PowerShell)
```powershell
[System.Environment]::SetEnvironmentVariable('GSAS2DIR', 'C:\GSAS-II', 'User')
```
*Restart the shell after setting this.*

## 4. Verification

Confirm PRISMA can locate and import GSAS-II:

```bash
python -m XRD.tools.verify_installation
```

## 5. Troubleshooting

**ImportError: No module named `G2script`**
- Re-run the initializer (Step 2), or ensure `GSAS2DIR` points to the folder
  containing `GSASIIscriptable.py`.
- Ensure your Python architecture matches the GSAS-II build (usually 64-bit).
