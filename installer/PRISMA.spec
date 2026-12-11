# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller Specification File for PRISMA
==========================================
Builds standalone PRISMA.exe from run_prisma.py

Usage:
    pyinstaller PRISMA.spec

Output:
    dist/PRISMA.exe - Standalone executable (~50-100MB)

Requirements:
    - PyInstaller installed: pip install pyinstaller
    - All PRISMA dependencies installed
    - Run from PRISMA root directory

    ***  MUST BE BUILT WITH PYTHON 3.13  ***
    GSAS-II is bundled into the exe (see the "GSAS-II bundling" block below), and
    its compiled binaries are cpXY-version-specific (`*.cp313-win_amd64.pyd`). A
    build interpreter that does not match the GSAS-II binaries produces an exe
    that cannot import GSAS-II — local processing then fails in every worker.
    Build from the Python 3.13 environment where `import GSASII` succeeds (the
    same interpreter GSAS-II was installed for). installer/build_exe.py enforces
    this with a hard version check.

Author: William Gonzalez
Date: April 2026
Version: 1.2.0
"""

import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

# ---------------------------------------------------------------------------
# Conda DLL search path (fixes "_ctypes: DLL load failed" on launch)
# ---------------------------------------------------------------------------
# A Python 3.13 GSAS-II environment is conda-based, and conda splits its shared
# libraries into `<env>/Library/bin` (e.g. `ffi-8.dll` for _ctypes,
# `libcrypto-3-x64.dll`/`libssl-3-x64.dll` for _ssl, sqlite3/lzma/bz2, …). These
# dirs are NOT on PyInstaller's default dependency-scan path, so those DLLs are
# left out and the frozen exe dies importing _ctypes before any app code runs.
# Prepend the base-interpreter DLL directories to PATH so PyInstaller's binary
# dependency walker finds and bundles them. Covers both a direct conda build and
# a venv-on-conda build (sys.base_prefix points at the conda root).
_dll_search_dirs = []
for _base in dict.fromkeys([sys.prefix, sys.base_prefix]):  # dedup, preserve order
    for _sub in ('', 'DLLs', 'Library/bin', 'Library/mingw-w64/bin', 'Library/usr/bin'):
        _d = os.path.join(_base, *_sub.split('/')) if _sub else _base
        if os.path.isdir(_d):
            _dll_search_dirs.append(_d)
if _dll_search_dirs:
    os.environ['PATH'] = os.pathsep.join(_dll_search_dirs) + os.pathsep + os.environ.get('PATH', '')
    print(f'[PRISMA.spec] Added {len(_dll_search_dirs)} conda DLL dir(s) to PATH for dependency scan')

# Determine paths
spec_root = Path(SPECPATH).parent  # PRISMA root directory
xrd_path = spec_root / 'XRD'

# Collect all XRD package modules
xrd_modules = []
for subdir in ['core', 'gui', 'hpc', 'processing', 'tools', 'utils', 'visualization']:
    module_path = xrd_path / subdir
    if module_path.exists():
        xrd_modules.append((str(module_path), f'XRD/{subdir}'))

# Hidden imports (modules not detected by PyInstaller)
hidden_imports = [
    # XRD subpackages
    'XRD.core.gsas_processing',
    'XRD.core.image_loader',
    'XRD.gui.main_launcher',
    'XRD.gui.workspace_dialog',
    'XRD.gui.recipe_builder',
    'XRD.gui.data_analyzer',
    'XRD.hpc.cluster',
    'XRD.processing.data_generator',
    'XRD.processing.recipes',
    'XRD.utils.config_manager',
    'XRD.utils.update_checker',
    'XRD.utils.path_manager',
    'XRD.visualization.data_visualization',
    'XRD.tools.verify_installation',

    # PySide6 plugins
    'PySide6.QtPrintSupport',
    'PySide6.QtSvg',

    # Dask (base only — dask.array backs the data model; execution is pure-MPI)
    'dask',
    'dask.array',

    # Zarr and compression (v3 structure)
    'zarr',
    'zarr.core',
    'zarr.core.buffer',
    'zarr.core.common',
    'zarr.storage',
    'zarr.storage.common',
    'zarr.storage.local',
    'zarr.codecs',
    'zarr.codecs.blosc',
    'zarr.codecs.bytes',
    'zarr.codecs.crc32c',
    'zarr.codecs.gzip',
    'zarr.codecs.pipeline',
    'zarr.codecs.registry',
    'zarr.codecs.sharding',
    'zarr.codecs.transpose',
    'zarr.codecs.zstd',
    'zarr.abc',
    'zarr.abc.codec',
    'zarr.abc.store',
    'numcodecs',
    'numcodecs.blosc',
    'numcodecs.compat',
    'numcodecs.zstd',

    # Scientific libraries
    'numpy',
    'pandas',
    'scipy',
    'scipy.special',
    'scipy.optimize',
    'matplotlib',
    'matplotlib.backends.backend_qt5agg',
    'seaborn',

    # Image processing
    'fabio',
    'imageio',

    # Utilities
    'tqdm',
    'openpyxl',
    'pybaselines',
    'bokeh',
    'psutil',
    'threadpoolctl',
]

# Remote HPC (Globus one-click). Only the client SDK ships with the app;
# globus-compute-sdk is the maintainer-only 'deploy' extra and is NOT bundled.
hidden_imports += [
    'XRD.hpc.run_service',
    'XRD.hpc.local_run_service',
    'XRD.hpc.remote_run_service',
    'XRD.hpc.globus_auth',
    'XRD.hpc.globus_transfer',
    'XRD.hpc.globus_flows',
    'XRD.gui.widgets.process_tab',
    'XRD.processing.batch_processor_subprocess',
    '_cffi_backend',  # cryptography backend used by globus-sdk TLS (safety net)
]
hidden_imports += collect_submodules('globus_sdk')
# FABIO loads its format readers (e.g. pilatusimage) dynamically, so PyInstaller
# cannot see them by static analysis; collect them all explicitly.
hidden_imports += collect_submodules('fabio')

# Data files to include
datas = [
    # Documentation
    (str(spec_root / 'README.md'), '.'),
    (str(spec_root / 'CHANGELOG.md'), '.'),
    (str(spec_root / 'LICENSE'), '.'),  # Temporary license (now exists)

    # Configuration files
    (str(spec_root / 'requirements.txt'), '.'),

    # GUI assets (stylesheets)
    (str(xrd_path / 'gui' / 'assets'), 'XRD/gui/assets'),

    # Material-ID reference data (non-.py files, so PyInstaller's module analysis
    # does NOT pick them up): bundled crystal structures (.cif) and the RRUFF mineral
    # catalog (.txt). default_catalog() globs these at runtime; without them the phase
    # catalog silently shrinks to the built-in cubic phases only.
    (str(xrd_path / 'core' / 'structures'), 'XRD/core/structures'),
    (str(xrd_path / 'core' / 'rruff_data'), 'XRD/core/rruff_data'),
]

# Add docs if they exist
docs_dir = spec_root / 'docs'
if docs_dir.exists():
    datas.append((str(docs_dir), 'docs'))

# Globus client SDK reads its own version via importlib.metadata, and needs
# certifi's CA bundle for TLS; bundle both or FlowsClient/TransferClient fail at
# runtime in the frozen build (PackageNotFoundError / SSL verification error).
datas += copy_metadata('globus-sdk')
datas += copy_metadata('requests')
datas += collect_data_files('certifi')

# ---------------------------------------------------------------------------
# GSAS-II bundling  (REQUIRES a Python 3.13 build — see header note)
# ---------------------------------------------------------------------------
# GSAS-II is imported by the processing pipeline and, critically, by every local
# ProcessPool worker. It is NOT pip-metadata-installed; its compiled binaries
# live in a sibling `GSASII-bin/<platform>_p<pyver>_n<npver>/` directory next to
# the `GSASII` package. We bundle the package + its data files, and co-locate the
# compiled binaries INSIDE the bundled `GSASII/` package dir so that
# `from GSASII import pypowder` succeeds at runtime — which makes
# GSASIIpath.SetBinaryPath() set binaryPath=None and skip all path hacking
# (see GSASII/GSASIIpath.py:SetBinaryPath). The binaries are cpXY-specific, so
# the build interpreter MUST match the GSAS-II binary build (Python 3.13).
binaries = []
gsas_pathex = []  # extra module search paths so bare GSAS sibling imports resolve
try:
    import GSASII  # noqa: E402  (build-time import to locate the package)

    _gsas_pkg = Path(GSASII.__file__).parent            # .../GSAS-II/GSASII
    hidden_imports += collect_submodules('GSASII')
    hidden_imports += ['GSASII.GSASIIscriptable']
    datas += collect_data_files('GSASII')

    # GSAS-II readers do a few *bare* (non-package) imports of sibling modules —
    # e.g. the TIFF reader G2img_1TIF does `import ReadMarCCDFrame`. Those resolve
    # in source (the GSASII dir is on sys.path) but NOT in the frozen bundle, where
    # the modules exist only as GSASII.<name>. When the bare import fails, the
    # reader raises, GSAS silently falls back to a generic reader that does NOT set
    # Image Controls['size'], and every frame then fails with KeyError 'size'.
    # Bundle these as top-level modules and put the GSASII dir on pathex so
    # PyInstaller can find them. (nistlat is package-only — relative imports — so it
    # is intentionally NOT listed here.)
    hidden_imports += ['ReadMarCCDFrame', 'Substances', 'defaultIparms']
    gsas_pathex.append(str(_gsas_pkg))

    _pyver = f'p{sys.version_info.major}.{sys.version_info.minor}'
    _gsas_bin_root = _gsas_pkg.parent / 'GSASII-bin'
    _bin_dirs = (
        sorted(_gsas_bin_root.glob(f'*_{_pyver}_*')) if _gsas_bin_root.exists() else []
    )
    if not _bin_dirs:
        raise RuntimeError(
            f'No GSASII-bin directory for {_pyver} under {_gsas_bin_root} — '
            f'build interpreter ({sys.version.split()[0]}) must match the GSAS-II binaries.'
        )
    _bindir = _bin_dirs[0]
    # Co-locate .pyd (compiled modules) + .dll (mingw fortran runtime) in GSASII/.
    for _f in sorted(_bindir.glob('*.pyd')) + sorted(_bindir.glob('*.dll')):
        binaries.append((str(_f), 'GSASII'))
    print(f'[PRISMA.spec] Bundling GSAS-II package: {_gsas_pkg}')
    print(f'[PRISMA.spec] Bundling GSAS-II binaries: {_bindir} '
          f'({len(binaries)} files -> GSASII/)')
except Exception as _gsas_exc:  # noqa: BLE001 - build-time diagnostic
    print(f'[PRISMA.spec] WARNING: GSAS-II NOT bundled: {_gsas_exc}')
    print('[PRISMA.spec] The built exe will NOT be able to process data. Build with '
          'Python 3.13 in an environment where `import GSASII` succeeds.')

# ---------------------------------------------------------------------------
# Safety net: explicitly bundle conda runtime DLLs used by CPython stdlib
# extensions (ffi-8 -> _ctypes, libssl/libcrypto -> _ssl/_hashlib, sqlite3,
# lzma, bz2). The PATH tweak at the top lets PyInstaller discover these as
# dependencies; adding them explicitly (to the bundle root) guarantees a stdlib
# import can never fail at launch with "DLL load failed" on a conda build.
# ---------------------------------------------------------------------------
_essential_dll_globs = (
    'ffi-*.dll', 'libffi-*.dll',
    'libcrypto-*.dll', 'libssl-*.dll',
    'sqlite3.dll', 'liblzma.dll', 'libbz2.dll',
)
_bundled_dll = set()
for _dir in _dll_search_dirs:
    for _pat in _essential_dll_globs:
        for _dll in Path(_dir).glob(_pat):
            if _dll.name.lower() not in _bundled_dll:
                _bundled_dll.add(_dll.name.lower())
                binaries.append((str(_dll), '.'))
if _bundled_dll:
    print(f'[PRISMA.spec] Bundled {len(_bundled_dll)} essential runtime DLL(s): '
          f'{sorted(_bundled_dll)}')

# Binary dependencies to exclude (reduce size)
excludes = [
    # Test frameworks
    'pytest',
    # NOTE: Do NOT exclude 'unittest' - pyparsing.testing (used by matplotlib) requires it

    # Development tools
    'black',
    'flake8',
    'mypy',

    # Jupyter
    'jupyter',
    'ipython',
    'notebook',

    # Unused backends
    'tkinter',
    'PySide2',
    'PyQt5',
    'PyQt6',
]

# Analysis
a = Analysis(
    [str(spec_root / 'run_prisma.py')],
    pathex=[str(spec_root), *gsas_pathex],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=None,
    noarchive=False,
)

# PYZ (Python zip archive)
pyz = PYZ(
    a.pure,
    a.zipped_data,
    cipher=None
)

# EXE (Windows executable)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='PRISMA',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,  # Compress with UPX
    upx_exclude=[
        # UPX can corrupt native crypto/cffi binaries used by globus-sdk's TLS.
        'libcrypto-*.dll',
        'libssl-*.dll',
        '_cffi_backend*.pyd',
        'vcruntime140.dll',
    ],
    runtime_tmpdir=None,
    console=False,  # Windowed mode (no console)
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(spec_root / 'installer' / 'prisma_icon.ico'),  # Application icon
    version_file=None,  # Can add version info resource later
)

# Optional: Create COLLECT for one-dir mode (uncomment if needed)
# coll = COLLECT(
#     exe,
#     a.binaries,
#     a.zipfiles,
#     a.datas,
#     strip=False,
#     upx=True,
#     upx_exclude=[],
#     name='PRISMA',
# )
