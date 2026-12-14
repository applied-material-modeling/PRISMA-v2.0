# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""Headless GUI smoke tests.

These construct the PyQt5 windows under the offscreen platform so refactors to the
GUI (e.g. moving work onto background threads) are caught if they break window
construction or wiring. They deliberately do NOT require GSAS-II or a display.

Run: pytest tests/test_gui_smoke.py -o addopts="" -q
"""

import os

# Must be set before any QApplication is created so Qt needs no display.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402  (import after setting QT_QPA_PLATFORM, by design)

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QMainWindow  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    """A single offscreen QApplication for the module (skips if one can't be made)."""
    app = QApplication.instance()
    if app is None:
        try:
            app = QApplication([])
        except Exception as e:  # pragma: no cover - only on headless-incompatible envs
            pytest.skip(f"Cannot create a QApplication in this environment: {e}")
    return app


def test_data_analyzer_constructs(qapp):
    """The Data Analyzer main window builds without error, with its plot canvas."""
    from XRD.gui.data_analyzer import DataAnalyzer

    window = DataAnalyzer()
    try:
        assert isinstance(window, QMainWindow)
        assert hasattr(window, "plot_canvas")
    finally:
        window.close()
        window.deleteLater()


def test_heatmap_with_string_exposure_in_situ(qapp, make_dataset, real_gsas_params, monkeypatch):
    """Regression: plotting an in-situ dataset whose exposure is a string must not fail.

    GSASParams.exposure is stored as a string (e.g. "0.5"). In-situ plotting converts
    frames to time via ``frames * exposure``; under NumPy 2.x that raised a "string
    multiply ufunc" error for a numeric array times a str. The Data Analyzer catches
    the exception and shows a QMessageBox.critical("Plot Error", ...), so here we fail
    if that dialog is raised.
    """
    import dataclasses

    import numpy as np
    from PySide6.QtWidgets import QMessageBox

    from XRD.core.data_structures import Stages
    from XRD.gui.data_analyzer import DataAnalyzer

    # In-situ params with a STRING exposure — the exact shape of the bug.
    params_in = dataclasses.replace(real_gsas_params, exposure="0.5", stage=Stages.IN)

    cols = ["pos", "area", "d", "strain"]
    data = np.full((1, 5, 4, len(cols)), 0.001, dtype="float32")
    ds = make_dataset(
        n_peaks=1,
        n_frames=5,
        n_azimuths=4,
        measurement_cols=cols,
        data=data,
        finalize=False,
        params=params_in,
    )
    ds._numpy_frame_numbers[0] = np.arange(5)
    ds._numpy_azimuth_angles[0] = np.array([-90.0, -30.0, 30.0, 90.0], dtype="float32")
    ds.finalize()

    # Record any critical ("Plot Error") dialogs instead of popping them.
    dialogs: list = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: dialogs.append(a))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: dialogs.append(("warning", *a)))

    window = DataAnalyzer()
    try:
        window.current_dataset = ds
        params = {
            "measurement": "strain",
            "peak_idx": 0,
            "range_type": "full",
            "mode": "Standard",
            "auto_scale": True,
            "vmin": None,
            "vmax": None,
            "colormap": "viridis",
            "sliding_avg": False,
            "azimuth_start": -180,
            "azimuth_end": 180,
            "show_frame_ticks": False,
            "theme": "light",
        }
        window.plot_heatmap(params)

        plot_errors = [d for d in dialogs if len(d) > 1 and d[1] == "Plot Error"]
        assert not plot_errors, f"plot_heatmap raised a Plot Error dialog: {plot_errors}"
        # It actually rendered (an axes exists on the canvas figure).
        assert len(window.plot_canvas.figure.axes) > 0
    finally:
        window.close()
        window.deleteLater()


def test_heatmap_sliding_average(qapp, make_dataset, real_gsas_params, monkeypatch):
    """Regression: the heatmap 'Sliding Average' option must not crash under pandas 3.x.

    plot_heatmap smoothed with df.rolling(axis=0); pandas 3.x removed the axis=
    kwarg, so enabling Sliding Average raised and showed a 'Plot Error' dialog.
    """
    import numpy as np
    from PySide6.QtWidgets import QMessageBox

    from XRD.gui.data_analyzer import DataAnalyzer

    cols = ["pos", "area", "d", "strain"]
    data = np.full((1, 6, 4, len(cols)), 0.001, dtype="float32")
    ds = make_dataset(
        n_peaks=1,
        n_frames=6,
        n_azimuths=4,
        measurement_cols=cols,
        data=data,
        finalize=False,
        params=real_gsas_params,
    )
    ds._numpy_frame_numbers[0] = np.arange(6)
    ds._numpy_azimuth_angles[0] = np.array([-90.0, -30.0, 30.0, 90.0], dtype="float32")
    ds.finalize()

    dialogs: list = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: dialogs.append(a))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: dialogs.append(("warning", *a)))

    window = DataAnalyzer()
    try:
        window.current_dataset = ds
        params = {
            "measurement": "strain",
            "peak_idx": 0,
            "range_type": "full",
            "mode": "Standard",
            "auto_scale": True,
            "vmin": None,
            "vmax": None,
            "colormap": "viridis",
            "sliding_avg": True,
            "sliding_avg_window": 3,
            "azimuth_start": -180,
            "azimuth_end": 180,
            "show_frame_ticks": False,
            "theme": "light",
        }
        window.plot_heatmap(params)

        plot_errors = [d for d in dialogs if len(d) > 1 and d[1] == "Plot Error"]
        assert not plot_errors, f"sliding-average heatmap raised a Plot Error: {plot_errors}"
        assert len(window.plot_canvas.figure.axes) > 0
    finally:
        window.close()
        window.deleteLater()


def test_export_and_batch_operations(qapp, make_dataset, real_gsas_params, monkeypatch, tmp_path):
    """Smoke/regression: CSV export + Run Batch (+ its CSV/Excel export) run under pandas 3/numpy 2.

    These compute-and-write paths are prone to the same newer-library breakage as the
    exposure and sliding-average fixes; this guards them end-to-end, headlessly.
    """
    import numpy as np
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    from XRD.gui.data_analyzer import DataAnalyzer

    csv_path = tmp_path / "out.csv"
    xlsx_path = tmp_path / "out.xlsx"

    def _save(parent, title, default="", filt="", *a, **k):
        is_xlsx = "xlsx" in (default or "") or "Excel" in (filt or "")
        return (str(xlsx_path) if is_xlsx else str(csv_path)), filt

    monkeypatch.setattr(QFileDialog, "getSaveFileName", _save)
    dialogs: list = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: dialogs.append(a))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)

    cols = ["pos", "area", "d", "strain"]
    data = np.full((1, 6, 4, len(cols)), 0.003, dtype="float32")
    ds = make_dataset(
        n_peaks=1,
        n_frames=6,
        n_azimuths=4,
        measurement_cols=cols,
        data=data,
        finalize=False,
        params=real_gsas_params,
    )
    ds._numpy_frame_numbers[0] = np.arange(6)
    ds._numpy_azimuth_angles[0] = np.array([-90.0, -30.0, 30.0, 90.0], dtype="float32")
    ds.finalize()
    ds.reference_values = {c: np.full((1, 4), 0.005, dtype="float32") for c in cols}

    window = DataAnalyzer()
    try:
        window.current_dataset = ds
        base = {
            "measurement": "strain",
            "peak_idx": 0,
            "range_type": "full",
            "mode": "Standard",
            "auto_scale": True,
            "vmin": None,
            "vmax": None,
            "colormap": "viridis",
            "sliding_avg": False,
            "sliding_avg_window": 3,
            "azimuth_start": -180,
            "azimuth_end": 180,
            "show_frame_ticks": False,
            "theme": "light",
        }
        window.analysis_tabs.currentWidget().get_params = lambda: dict(base)

        window.export_csv()
        assert csv_path.exists(), "export_csv did not write a file"

        window.run_batch_analysis()
        assert window.batch_results, "run_batch_analysis produced no results"

        window.export_batch_csv()
        window.export_batch_excel()
        assert xlsx_path.exists(), "export_batch_excel did not write a file"

        errs = [d for d in dialogs if len(d) > 1 and "Error" in str(d[1])]
        assert not errs, f"export/batch raised error dialog(s): {errs}"
    finally:
        window.close()
        window.deleteLater()


def test_recipe_builder_round_trip(qapp, tmp_path, monkeypatch):
    """Smoke: Recipe Builder constructs, builds a recipe dict, and round-trips it via load."""
    import json

    from PySide6.QtWidgets import QFileDialog, QMessageBox

    from XRD.gui.recipe_builder import RecipeBuilder

    rj = tmp_path / "r.json"
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(rj), ""))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    crit: list = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: crit.append(a))

    rb = RecipeBuilder(workspace_path=str(tmp_path))
    try:
        rb.add_peak()
        data = rb.collect_form_data()
        assert isinstance(data, dict) and "active_peaks" in data
        rj.write_text(json.dumps(data))
        rb.load_recipe()
        rb.clear_form()
        assert not crit, f"recipe builder raised a critical dialog: {crit}"
    finally:
        rb.close()
        rb.deleteLater()


def test_process_tab_recipe_listing(qapp, tmp_path, monkeypatch):
    """Smoke: Process tab constructs and lists recipes from the workspace."""
    import json

    from PySide6.QtWidgets import QMessageBox

    from XRD.gui.widgets.process_tab import ProcessTab

    crit: list = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: crit.append(a))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)

    recdir = tmp_path / "Params" / "recipes"
    recdir.mkdir(parents=True)
    (recdir / "r1.json").write_text(
        json.dumps(
            {
                "sample": "S",
                "active_peaks": [
                    {"name": "M", "miller_index": "211", "position": 6.78, "limits": [6.5, 7.1]}
                ],
            }
        )
    )

    pt = ProcessTab(workspace_path=str(tmp_path))
    try:
        pt.refresh_recipes()
        _ = pt._checked_recipes()
        assert not crit, f"process tab raised a critical dialog: {crit}"
    finally:
        pt.close()
        pt.deleteLater()
