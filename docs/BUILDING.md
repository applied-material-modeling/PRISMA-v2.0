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

# Building PRISMA from Source

Guide for developers who want to build PRISMA executables and installer from source code.

---

## Table of Contents
- [Prerequisites](#prerequisites)
- [Building PRISMA.exe](#building-prismaexe)
- [Building PRISMA-Installer.exe](#building-prisma-installerexe)
- [Complete Release Build](#complete-release-build)
- [Build Artifacts](#build-artifacts)
- [Troubleshooting](#troubleshooting)

---

## Prerequisites

### Required Software

1. **Python 3.11 or later**
   ```bash
   python --version
   ```

2. **PyInstaller**
   ```bash
   pip install pyinstaller
   ```

3. **Pillow** (for icon generation)
   ```bash
   pip install Pillow
   ```

4. **Inno Setup 6.2+** (Windows only)
   - Download from: https://jrsoftware.org/isdl.php
   - Install to default location

5. **Git**
   ```bash
   git --version
   ```

### PRISMA Dependencies

Install all PRISMA dependencies:
```bash
pip install -r requirements.txt
pip install -r installer/requirements_build.txt
```

### GSAS-II must be importable at build time (critical)

`PRISMA.spec` bundles GSAS-II into the executable **only if `import GSASII` succeeds
in the build environment**. If it does not, the spec prints a warning, skips the
GSAS-II bundle, and produces an exe that launches but reports "GSAS-II unavailable"
on any processing step. Before building, confirm:

```bash
python -c "import GSASII; from GSASII import GSASIIpath; GSASIIpath.SetBinaryPath(); import GSASII.GSASIIscriptable; print('GSAS-II OK', GSASIIpath.binaryPath)"
```

This must print `GSAS-II OK` and a non-empty binary path. If `GSASII` is installed but
not on the build interpreter's path, add its root to the environment (e.g. a `.pth`
file in the venv's `site-packages` pointing at the GSAS-II checkout, or set
`PYTHONPATH`). The build interpreter's Python version **must match** the GSAS-II
compiled binaries (the `GSASII-bin/*_p3.13_*` directory implies a Python 3.13 build).
A successful build prints `[PRISMA.spec] Bundling GSAS-II package: ...` and
`Bundling GSAS-II binaries: ...`; the warning `GSAS-II NOT bundled` means the exe will
not be able to process data.

### Directory Structure

Ensure you're in the PRISMA root directory:
```
PRISMA/
├── XRD/
├── installer/
├── scripts/
├── run_prisma.py
└── requirements.txt
```

---

## Building PRISMA.exe

The main application executable.

### Quick Build

```bash
cd installer
python build_exe.py
```

### Clean Build

```bash
python build_exe.py --clean
```

### Build Process

1. **Checks Prerequisites**
   - Auto-installs any missing runtime dependencies (numpy, pandas, dask, mpi4py, matplotlib, PyInstaller, …) before building
   - Verifies PyInstaller is installed
   - Creates application icon if missing (via `create_icon.py`)

2. **Runs PyInstaller**
   - Uses `PRISMA.spec` configuration
   - Bundles all Python dependencies
   - Creates standalone executable

3. **Output**
   - `dist/PRISMA.exe` (~50-100MB)
   - One-file mode (single executable)

### Manual Build (Advanced)

If you need to customize the build:

1. Edit `installer/PRISMA.spec` as needed
2. Run PyInstaller directly:
   ```bash
   pyinstaller installer/PRISMA.spec --clean
   ```

### Build Configuration

Key settings in `PRISMA.spec`:

```python
# One-file vs one-dir mode
# Current: One-file (single .exe)
# Alternative: Uncomment COLLECT block for one-dir

# Console mode
console=False  # Windowed (no console)
# console=True  # Show console for debugging

# UPX compression
upx=True  # Compress executable
# upx=False  # Faster build, larger file

# Hidden imports
# Add modules that PyInstaller misses
hiddenimports=[...]
```

---

## Building PRISMA-Installer.exe

The Windows installer that packages PRISMA.exe.

### Prerequisites

**PRISMA.exe must be built first!**
```bash
cd installer
python build_exe.py
```

Verify it exists:
```bash
dir ..\dist\PRISMA.exe
```

### Quick Build

```bash
cd installer
python build_installer.py
```

### Build Process

1. **Checks Prerequisites**
   - Verifies PRISMA.exe exists
   - Finds Inno Setup compiler
   - Creates LICENSE file if missing

2. **Runs Inno Setup**
   - Compiles `prisma_installer.iss`
   - Packages `PRISMA.exe` plus the setup helpers `setup_gsas.py` (GSAS-II auto-clone) and `bundle_python.py` (portable-Python bundler) into `{app}\setup`, used by the GSAS-II wizard / first-run setup
   - Creates wizard-based installer

3. **Output**
   - `installer/Output/PRISMA-Installer-v1.2.0.exe` (~150-200MB)
   - SHA256 checksum file

### Manual Build (Advanced)

Using Inno Setup directly:

```bash
"C:\Program Files (x86)\Inno Setup 6\ISCC.exe" installer\prisma_installer.iss
```

### Installer Configuration

Key settings in `prisma_installer.iss`:

```ini
#define MyAppVersion "1.2.0"  // Update for new versions

[Setup]
PrivilegesRequired=lowest                    // Per-user install by default (no admin needed)
PrivilegesRequiredOverridesAllowed=dialog    // User may choose an all-users (admin) install
Compression=lzma2/max                        // Maximum compression
SolidCompression=yes                         // Faster installation

[Tasks]
// Desktop shortcut — checked by default (Inno Setup tasks default to checked; there is no "checked" flag)
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Code]
// Custom GSAS-II setup wizard
// See script for full details
```

---

## Complete Release Build

Build everything in one command (recommended for releases).

### Full Release Build

```bash
cd scripts
python build_release.py
```

### What It Does

1. **Builds PRISMA.exe**
   - Runs `build_exe.py --clean`
   - Validates output

2. **Builds Installer**
   - Runs `build_installer.py`
   - Generates checksum

3. **Creates Release Package**
   - Copies to `releases/v1.2.0/`
   - Generates release notes
   - Lists all artifacts

### Build Options

```bash
# Build specific version
python build_release.py --version 1.2.0

# Skip PRISMA.exe build (use existing)
python build_release.py --skip-exe

# Skip installer build
python build_release.py --skip-installer
```

### Output

```
releases/v1.2.0/
├── PRISMA-Installer-v1.2.0.exe      (~150-200 MB)
├── PRISMA-Installer-v1.2.0.exe.sha256
└── RELEASE_NOTES.md
```

---

## Build Artifacts

### Directory Structure After Build

```
PRISMA/
├── build/                     # PyInstaller build cache
│   └── PRISMA/
├── dist/                      # Built executable
│   ├── PRISMA.exe            # Main application
│   └── README.txt
├── installer/
│   ├── Output/               # Installer output
│   │   ├── PRISMA-Installer-v1.2.0.exe
│   │   └── PRISMA-Installer-v1.2.0.exe.sha256
│   └── prisma_icon.ico       # Generated icon
└── releases/
    └── v1.2.0/          # Release package
        ├── PRISMA-Installer-v1.2.0.exe
        ├── PRISMA-Installer-v1.2.0.exe.sha256
        └── RELEASE_NOTES.md
```

### Cleaning Build Artifacts

```bash
# Remove all build artifacts
rmdir /s build dist
rmdir /s installer\Output
rmdir /s releases

# PyInstaller cache cleanup
python -m PyInstaller --clean installer\PRISMA.spec
```

---

## Troubleshooting

### PRISMA.exe Build Issues

#### "PyInstaller not found"
```bash
pip install pyinstaller
```

#### "Module not found" during build
Add to `hiddenimports` in `PRISMA.spec`:
```python
hiddenimports=[
    ...,
    'your_missing_module',
]
```

#### "Failed to execute script" when running exe
- Test in console mode first:
  ```python
  # In PRISMA.spec
  console=True  # Enable console
  ```
- Run exe from command line to see errors

#### Exe is too large (>200MB)
- Disable UPX: `upx=False`
- Check `excludes` list in `PRISMA.spec`
- Remove unnecessary data files

### Installer Build Issues

#### "Inno Setup not found"
- Install from: https://jrsoftware.org/isdl.php
- Add to PATH or use default location

#### "PRISMA.exe not found"
Build PRISMA.exe first:
```bash
cd installer
python build_exe.py
```

#### "LICENSE file not found"
Build script creates placeholder automatically, or add your own:
```bash
echo "Your License Text" > LICENSE
```

#### Compilation errors in .iss script
Check Inno Setup syntax:
- Run ISCC with /Q flag for detailed errors
- Open `prisma_installer.iss` in Inno Setup IDE

### Runtime Issues

#### PRISMA.exe crashes on launch
1. Test Python version:
   ```bash
   python run_prisma.py
   ```

2. Check dependencies:
   ```bash
   python -m XRD.tools.verify_installation
   ```

3. Rebuild with console mode to see errors

#### "DLL not found" errors
- Missing Visual C++ Redistributable
- Download: https://aka.ms/vs/17/release/vc_redist.x64.exe

#### Icons not showing
- Ensure `prisma_icon.ico` exists
- Regenerate:
  ```bash
  cd installer
  python create_icon.py
  ```

---

## Advanced Topics

### Custom Icons

Replace default icon with professional design:

1. Create `prisma_icon.ico` (256x256, 128x128, 64x64, 48x48, 32x32, 16x16)
2. Place in `installer/prisma_icon.ico`
3. Rebuild

### Version Resource (Windows)

Add version information to PRISMA.exe:

1. Create `version_info.txt`:
   ```python
   VSVersionInfo(
     ffi=FixedFileInfo(
       filevers=(1, 1, 0, 0),
       prodvers=(1, 1, 0, 0),
       ...
     ),
     ...
   )
   ```

2. Update `PRISMA.spec`:
   ```python
   exe = EXE(
       ...,
       version='version_info.txt',
       ...
   )
   ```

### Code Signing (Optional)

For production releases, sign executables:

1. Obtain code signing certificate
2. Sign PRISMA.exe:
   ```bash
   signtool sign /f certificate.pfx /p password PRISMA.exe
   ```

3. Sign installer:
   ```bash
   signtool sign /f certificate.pfx /p password PRISMA-Installer.exe
   ```

### Cross-Platform Builds

**Note**: PRISMA currently targets Windows only.

For Linux support (future):
- Modify `PRISMA.spec` for Linux
- Use different installer (AppImage, deb, rpm)
- Test on target platforms

---

## Continuous Integration

PRISMA is hosted on GitLab (`git.aps.anl.gov`) and uses **GitLab CI**. The
repo-root [`.gitlab-ci.yml`](../.gitlab-ci.yml) runs automatically on every push
and merge request. Three stages are hard gates — `lint` (ruff check + format),
`test` (pytest with coverage), and `typecheck` (mypy on the fully-annotated
`XRD/core` and `XRD/processing`). Tool versions are pinned to match
`.pre-commit-config.yaml`, so what passes locally passes in CI.

The pipeline targets a **shell-executor** runner (no Docker image). Because the
runner host only ships Python 3.9, each job bootstraps [`uv`](https://docs.astral.sh/uv/)
with the system Python and uses it to provision a standalone CPython 3.11 for a
throwaway virtualenv. Qt tests run headless via `QT_QPA_PLATFORM=offscreen`. If
the runner ever gains a native Python 3.11 (e.g. `dnf install python3.11`), the
`.setup` preamble in `.gitlab-ci.yml` can be simplified to use it directly.

### Building the installer in CI (optional)

The default pipeline only lints and tests; it does not build the Windows
installer, because that requires a **Windows GitLab runner** (the executable and
Inno Setup installer are Windows-only). If a tagged Windows runner is available,
add a tag-triggered build job like the following:

```yaml
build-installer:
  stage: build
  tags: [windows]          # requires a Windows runner registered with this tag
  rules:
    - if: '$CI_COMMIT_TAG =~ /^v/'   # run only on version tags (e.g. v1.2.0)
  script:
    - pip install -r requirements.txt
    - pip install -r installer/requirements_build.txt
    - python scripts/build_release.py
  artifacts:
    paths:
      - releases/*/PRISMA-Installer-*.exe
      - releases/*/PRISMA-Installer-*.exe.sha256
```

> Note: add `build` to the top-level `stages:` list for this job to run — the default
> pipeline defines only `lint`, `test`, and `typecheck`.

---

## Release Checklist

End-to-end checklist for cutting a new release. Replace `vX.Y.Z` with the
actual version (e.g. `v1.2.0`).

### 1. Update version & changelog

- [ ] Bump version in `XRD/__init__.py`
- [ ] Bump version in `pyproject.toml` (`[project] version`)
- [ ] Bump version in `installer/prisma_installer.iss`
- [ ] Add a new section to `CHANGELOG.md` describing the changes
- [ ] Commit: `git commit -m "Release vX.Y.Z"`

### 2. Build & test

- [ ] Clean previous builds
- [ ] Run full release build: `python scripts/build_release.py`
- [ ] Test `PRISMA.exe` manually
- [ ] Test the installer on a clean Windows VM
- [ ] Verify all functionality works
- [ ] Confirm SHA256 checksums are generated

### 3. Tag the release

```bash
git tag -a vX.Y.Z -m "Release vX.Y.Z"
git push origin main
git push origin vX.Y.Z
```

### 4. Publish on GitLab

- [ ] Create a GitLab release at `Deploy → Releases → New release`
  - Tag: `vX.Y.Z` (already exists from step 3)
  - Add release notes (paste from `CHANGELOG.md`)
- [ ] Upload `PRISMA-Installer-vX.Y.Z.exe` and its `.sha256` as release artifacts

---

## Getting Help

### Build Issues

- Check this guide first
- Search [GitLab Issues](https://git.aps.anl.gov/parkjs/PRISMA/-/issues)
- Create new issue with build logs

### Contributing

- Fork the repository
- Create a feature branch
- Make changes and test builds
- Submit a merge request

---

**Last Updated**: April 2026
**Version**: 1.2.0
