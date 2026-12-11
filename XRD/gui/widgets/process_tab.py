# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Process Tab
===========
The single home for launching a PRISMA batch run — either LOCALLY on a
multi-core workstation or on the CRUX supercomputer (via Globus) — and watching
it to completion.

This widget talks ONLY to the backend-agnostic run-service facade
(:mod:`XRD.hpc.run_service`). It never imports ``subprocess``, ``globus``, MPI,
or any cluster client directly; the facade decides how a run is actually
executed. A ``StubRunService`` stands in whenever a real backend has not been
wired yet, so the tab is fully demoable today.

Threading follows the ``BulkLoadWorker`` idiom used elsewhere in the GUI: every
service call (``start`` / ``poll`` / ``cancel`` / ``close``) happens on a
``QThread`` worker so the GUI thread never blocks, with a cooperative
stop flag for cancellation.

Author(s): William Gonzalez
Version: 1.2.0
"""

import contextlib
import glob
import json
import os
import shutil

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from XRD.hpc.run_service import RunSpec, RunState, make_run_service
from XRD.utils.config_manager import get_config_manager


def looks_like_recipe(path: str) -> bool:
    """Light structural check that a file is a PRISMA recipe.

    Parses the JSON and confirms it is an object containing ``active_peaks``.
    Intentionally does NOT run the full ``RecipeValidator`` — that checks path
    existence, and recipes authored for Crux (``/eagle/...`` paths) will not
    resolve on the local machine yet are still valid to stage for a remote run.
    """
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and "active_peaks" in data


def import_recipe_files(
    paths: list[str], dest_dir: str, *, overwrite: bool = False
) -> tuple[list[str], list[str], list[str]]:
    """Copy recipe ``.json`` files into ``dest_dir``.

    Pure (no Qt) so it can be unit-tested directly. Returns
    ``(copied, invalid, collisions)`` where each is a list of basenames/paths:

    - ``copied``: basenames now present in ``dest_dir`` (freshly copied, or
      already there when the source equals the destination).
    - ``invalid``: source paths that are not ``.json`` or don't look like recipes.
    - ``collisions``: basenames that already existed and were left untouched
      because ``overwrite`` is False.
    """
    os.makedirs(dest_dir, exist_ok=True)
    copied: list[str] = []
    invalid: list[str] = []
    collisions: list[str] = []
    for src in paths:
        if not src.lower().endswith(".json") or not looks_like_recipe(src):
            invalid.append(src)
            continue
        base = os.path.basename(src)
        dest = os.path.join(dest_dir, base)
        if os.path.exists(dest) and not overwrite:
            if os.path.abspath(src) == os.path.abspath(dest):
                copied.append(base)  # already staged; selectable as-is
            else:
                collisions.append(base)
            continue
        shutil.copy2(src, dest)
        copied.append(base)
    return copied, invalid, collisions


class RunProgressWorker(QThread):
    """Worker thread that starts a run and polls it to a terminal state.

    All :class:`~XRD.hpc.run_service.RunService` calls (``start``, ``poll``,
    ``cancel``, ``close``) run here so the GUI thread stays responsive even when
    the backend does blocking I/O. Cancellation is cooperative: the GUI sets a
    stop flag via :meth:`stop`, and the worker performs ``cancel`` itself on this
    thread before finishing.

    Signals:
        status_updated: (RunStatus) emitted on every poll snapshot.
        run_finished:   (RunStatus | None) final terminal snapshot, or None if
                        the run stopped before any terminal status.
        run_failed:     (str) the run could not be started / polled.
    """

    status_updated = Signal(object)
    run_finished = Signal(object)
    run_failed = Signal(str)

    def __init__(self, service, spec: RunSpec, poll_interval_ms: int = 1000):
        super().__init__()
        self.service = service
        self.spec = spec
        self._poll_interval_ms = poll_interval_ms
        self.should_stop = False
        self.handle = None

    def run(self):
        """Start the run, then poll until terminal / stopped (worker thread)."""
        final = None
        try:
            try:
                self.handle = self.service.start(self.spec)
            except Exception as exc:  # surface any backend failure to the GUI
                self.run_failed.emit(str(exc))
                return

            while True:
                # Cooperative cancellation: cancel on this thread, then report.
                if self.should_stop:
                    # Best-effort, idempotent cancel on this (worker) thread.
                    with contextlib.suppress(Exception):
                        self.service.cancel(self.handle)
                    try:
                        final = self.service.poll(self.handle)
                        self.status_updated.emit(final)
                    except Exception:
                        final = None
                    break

                try:
                    status = self.service.poll(self.handle)
                except Exception as exc:
                    self.run_failed.emit(f"Polling error: {exc}")
                    return

                self.status_updated.emit(status)
                if status.is_terminal:
                    final = status
                    break

                self._interruptible_sleep()

            self.run_finished.emit(final)
        finally:
            # Release backend resources on the worker thread (idempotent).
            with contextlib.suppress(Exception):
                self.service.close()

    def _interruptible_sleep(self):
        """Sleep for the poll interval in small slices so stop stays snappy."""
        slept = 0
        while slept < self._poll_interval_ms and not self.should_stop:
            self.msleep(50)
            slept += 50

    def stop(self):
        """Signal the worker to cancel and finish (called from the GUI thread)."""
        self.should_stop = True


class ProcessTab(QWidget):
    """Batch-run launcher: choose target, size the allocation, pick recipes, go.

    Accepts ``workspace_path`` in ``__init__`` and exposes ``set_workspace`` so
    the main launcher can push workspace changes, mirroring the other tabs.
    """

    def __init__(self, workspace_path: str | None = None, parent=None):
        super().__init__(parent)
        self.workspace_path = workspace_path
        self.config = get_config_manager()

        self.worker: RunProgressWorker | None = None
        self._recipe_rows: list[tuple[QCheckBox, str]] = []
        self._last_log_key: tuple | None = None
        self._last_output_path: str | None = None  # results dir of the last successful run
        # Suppress config writes triggered by widget signals during construction
        # (e.g. setChecked -> toggled -> _on_target_changed). Only genuine user
        # interaction after construction should persist settings to disk.
        self._loading = True

        self._build_ui()
        self._load_from_config()
        self.refresh_recipes()
        self._loading = False

        # Accept recipe .json files dropped anywhere on the tab (see dropEvent).
        self.setAcceptDrops(True)

    # ------------------------------------------------------------------ #
    # UI construction
    # ------------------------------------------------------------------ #

    def _build_ui(self):
        root = QHBoxLayout(self)

        # --- Left column: configuration ---------------------------------- #
        left = QVBoxLayout()
        left.addWidget(self._build_target_group())
        left.addWidget(self._build_processing_group())
        left.addWidget(self._build_local_group())
        left.addWidget(self._build_remote_group())
        left.addWidget(self._build_globus_group())
        left.addStretch(1)

        left_container = QWidget()
        left_container.setLayout(left)
        left_container.setMaximumWidth(440)

        # --- Right column: recipes + run controls + progress + log ------- #
        right = QVBoxLayout()
        right.addWidget(self._build_recipe_group(), 3)
        right.addLayout(self._build_controls_row())
        right.addWidget(self._build_progress_group(), 2)

        root.addWidget(left_container, 0)
        root.addLayout(right, 1)

    def _build_target_group(self) -> QGroupBox:
        group = QGroupBox("Run target")
        layout = QVBoxLayout()

        self.local_radio = QRadioButton("Run locally")
        self.remote_radio = QRadioButton("Supercomputer (Crux)")

        self.target_buttons = QButtonGroup(self)
        self.target_buttons.addButton(self.local_radio, 0)
        self.target_buttons.addButton(self.remote_radio, 1)

        # local_radio.toggled fires on every switch (both directions).
        self.local_radio.toggled.connect(self._on_target_changed)

        layout.addWidget(self.local_radio)
        layout.addWidget(self.remote_radio)
        group.setLayout(layout)
        return group

    def _build_processing_group(self) -> QGroupBox:
        """What sort of processing to run — mirrors the CLI/wrapper flags.

        These fields are backend-agnostic (they live on ``RunSpec``), so the
        group applies to both local and Crux runs.
        """
        group = QGroupBox("Processing options")
        form = QFormLayout()

        # Output mode -> RunSpec.output (canonical value stored as item data).
        self.output_combo = QComboBox()
        self.output_combo.addItem("Peak fitting → Zarr", "zarr")
        self.output_combo.addItem("Intensity only", "intensity")
        self.output_combo.addItem("Fitting + full powder", "full")
        self.output_combo.setToolTip(
            "zarr: fit the recipe's peaks (default).\n"
            "intensity: skip fitting, save the integrated 2θ pattern per azimuth bin.\n"
            "full: peak fitting plus full-resolution powder patterns."
        )
        self.output_combo.currentIndexChanged.connect(self._save_processing_options)
        form.addRow("Processing", self.output_combo)

        # Dispatch mode -> RunSpec.dispatch.
        self.dispatch_combo = QComboBox()
        self.dispatch_combo.addItem("Auto", "auto")
        self.dispatch_combo.addItem("Frame", "frame")
        self.dispatch_combo.addItem("Azimuthal", "azimuthal")
        self.dispatch_combo.setToolTip(
            "How work is distributed across workers. 'Auto' picks a strategy "
            "based on frame/worker counts."
        )
        self.dispatch_combo.currentIndexChanged.connect(self._save_processing_options)
        form.addRow("Dispatch", self.dispatch_combo)

        # Sequence -> RunSpec.sequence.
        self.sequence_check = QCheckBox("Sequence (isolate each peak)")
        self.sequence_check.setToolTip(
            "Process each peak in its own refinement group (smaller Jacobian, "
            "often more accurate multi-peak fits). Ignored for intensity mode."
        )
        self.sequence_check.toggled.connect(self._save_processing_options)
        form.addRow("", self.sequence_check)

        # Keep recipes -> inverse of RunSpec.move_recipes.
        self.keep_recipes_check = QCheckBox("Keep recipes after run")
        self.keep_recipes_check.setToolTip(
            "Leave recipes in place instead of moving them to processed/ once "
            "they finish (maps to --no-move)."
        )
        self.keep_recipes_check.toggled.connect(self._save_processing_options)
        form.addRow("", self.keep_recipes_check)

        group.setLayout(form)
        return group

    def _build_local_group(self) -> QGroupBox:
        self.local_group = QGroupBox("Local allocation")
        layout = QVBoxLayout()

        cpu = os.cpu_count() or 1
        default_workers = self.config.get_local_workers() or max(1, cpu - 1)
        self.workers_slider, self.workers_spin = self._add_slider_row(
            layout,
            "Worker processes",
            1,
            cpu,
            default_workers,
            on_commit=self._save_local_workers,
        )

        hint = QLabel(f"1–{cpu} process(es) on this machine.")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.local_group.setLayout(layout)
        return self.local_group

    def _build_remote_group(self) -> QGroupBox:
        self.remote_group = QGroupBox("Remote allocation (Crux)")
        layout = QVBoxLayout()

        nodes, workers_per_node, walltime = self.config.get_remote_allocation()
        self.nodes_slider, self.nodes_spin = self._add_slider_row(
            layout, "Nodes", 1, 184, nodes, on_commit=self._save_remote_allocation
        )
        self.wpn_slider, self.wpn_spin = self._add_slider_row(
            layout,
            "Workers/node",
            1,
            128,
            workers_per_node,
            on_commit=self._save_remote_allocation,
        )
        self.walltime_slider, self.walltime_spin = self._add_slider_row(
            layout,
            "Walltime (hours)",
            1,
            24,
            walltime,
            on_commit=self._save_remote_allocation,
        )

        note = QLabel(
            "Exact Crux queue limits are validated at submit; ranges here are only clamped."
        )
        note.setWordWrap(True)
        layout.addWidget(note)

        self.remote_group.setLayout(layout)
        return self.remote_group

    def _build_globus_group(self) -> QGroupBox:
        self.globus_group = QGroupBox("Remote / Globus")
        outer = QVBoxLayout()

        # Transport: Direct (a single-user endpoint you own — works today) vs
        # Flow (the shared, non-account beta path via a deployed Globus Flow).
        # Label on its own line with the two options stacked beneath it, so the
        # long radio labels can never clip regardless of theme font / display
        # scaling (they would not both fit beside the label on one line).
        transport_box = QVBoxLayout()
        transport_box.setSpacing(4)
        transport_box.addWidget(QLabel("Transport:"))
        self.transport_direct_radio = QRadioButton("Direct (my endpoint)")
        self.transport_flow_radio = QRadioButton("Flow (beta/shared)")
        self.transport_buttons = QButtonGroup(self)
        self.transport_buttons.addButton(self.transport_direct_radio, 0)
        self.transport_buttons.addButton(self.transport_flow_radio, 1)
        self.transport_direct_radio.toggled.connect(self._on_transport_changed)
        transport_box.addWidget(self.transport_direct_radio)
        transport_box.addWidget(self.transport_flow_radio)
        outer.addLayout(transport_box)

        # Direct-mode fields (endpoint you own + optional Transfer staging).
        self.direct_box = QWidget()
        direct_form = QFormLayout(self.direct_box)
        direct_form.setContentsMargins(0, 0, 0, 0)
        direct_form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        # Stack each field under its label so the long UUID placeholders get the
        # full column width instead of being squeezed beside the label.
        direct_form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        self.endpoint_id_edit = QLineEdit()
        self.endpoint_id_edit.setPlaceholderText("Globus Compute endpoint UUID")
        self.endpoint_id_edit.editingFinished.connect(
            lambda: self.config.set(
                "globus_endpoint_id", self.endpoint_id_edit.text().strip() or None
            )
        )
        self.dest_collection_edit = QLineEdit()
        self.dest_collection_edit.setPlaceholderText("UUID (blank = compute-only)")
        self.dest_collection_edit.setToolTip(
            "Crux destination collection UUID (leave blank for compute-only)"
        )
        self.dest_collection_edit.editingFinished.connect(
            lambda: self.config.set(
                "globus_dest_collection", self.dest_collection_edit.text().strip() or None
            )
        )
        self.remote_home_edit = QLineEdit()
        self.remote_home_edit.setPlaceholderText("/eagle/<project>/prisma")
        self.remote_home_edit.editingFinished.connect(
            lambda: self.config.set("remote_home_dir", self.remote_home_edit.text().strip() or None)
        )
        direct_form.addRow("Compute endpoint UUID:", self.endpoint_id_edit)
        direct_form.addRow("Dest collection UUID:", self.dest_collection_edit)
        direct_form.addRow("Remote home dir:", self.remote_home_edit)
        outer.addWidget(self.direct_box)

        # Flow-mode fields (beta/shared).
        self.flow_box = QWidget()
        flow_form = QFormLayout(self.flow_box)
        flow_form.setContentsMargins(0, 0, 0, 0)
        flow_form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        flow_form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        self.flow_id_edit = QLineEdit()
        self.flow_id_edit.setPlaceholderText("Globus Flow UUID")
        self.flow_id_edit.editingFinished.connect(
            lambda: self.config.set_globus_flow_id(self.flow_id_edit.text().strip())
        )
        flow_form.addRow("Globus Flow ID:", self.flow_id_edit)
        outer.addWidget(self.flow_box)

        # Local Globus Connect Personal collection — the Transfer source for both
        # transports (leave blank in Direct mode to run compute-only).
        common_form = QFormLayout()
        common_form.setContentsMargins(0, 0, 0, 0)
        common_form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        common_form.setRowWrapPolicy(QFormLayout.WrapAllRows)
        self.collection_edit = QLineEdit()
        self.collection_edit.setPlaceholderText("GCP collection UUID")
        self.collection_edit.setToolTip("Your Globus Connect Personal collection UUID")
        self.collection_edit.editingFinished.connect(
            lambda: self.config.set_globus_local_collection(self.collection_edit.text().strip())
        )
        common_form.addRow("Your GCP collection UUID:", self.collection_edit)
        outer.addLayout(common_form)

        self.globus_group.setLayout(outer)
        return self.globus_group

    def _build_recipe_group(self) -> QGroupBox:
        group = QGroupBox("Recipes")
        layout = QVBoxLayout()

        button_row = QHBoxLayout()
        self.select_all_btn = QPushButton("Select All")
        self.select_none_btn = QPushButton("Select None")
        self.refresh_btn = QPushButton("Refresh")
        self.select_all_btn.clicked.connect(lambda: self._set_all_recipes(True))
        self.select_none_btn.clicked.connect(lambda: self._set_all_recipes(False))
        self.refresh_btn.clicked.connect(self.refresh_recipes)
        button_row.addWidget(self.select_all_btn)
        button_row.addWidget(self.select_none_btn)
        button_row.addWidget(self.refresh_btn)
        button_row.addStretch(1)
        layout.addLayout(button_row)

        self.recipe_scroll = QScrollArea()
        self.recipe_scroll.setWidgetResizable(True)
        self.recipe_container = QWidget()
        self.recipe_vbox = QVBoxLayout(self.recipe_container)
        self.recipe_vbox.addStretch(1)  # keep checkboxes top-aligned
        self.recipe_scroll.setWidget(self.recipe_container)
        layout.addWidget(self.recipe_scroll)

        self.recipe_status_label = QLabel("")
        layout.addWidget(self.recipe_status_label)

        drop_hint = QLabel("Drag recipe .json files here to add them to this workspace.")
        drop_hint.setWordWrap(True)
        drop_hint.setObjectName("hintLabel")
        layout.addWidget(drop_hint)

        group.setLayout(layout)
        return group

    def _build_controls_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.run_btn = QPushButton("Run Selected Recipes")
        # Distinct object name so QSS themes can style the primary action;
        # the text also matches the existing themes' blue "action button" rule.
        self.run_btn.setObjectName("primaryButton")
        self.run_btn.clicked.connect(self._on_run_clicked)

        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setObjectName("secondaryButton")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._on_stop_clicked)

        # Appears after a successful run; opens the results folder.
        self.open_results_btn = QPushButton("Open results")
        self.open_results_btn.setObjectName("secondaryButton")
        self.open_results_btn.setVisible(False)
        self.open_results_btn.clicked.connect(self._open_last_results)

        row.addWidget(self.run_btn, 1)
        row.addWidget(self.stop_btn)
        row.addWidget(self.open_results_btn)
        return row

    def _build_progress_group(self) -> QGroupBox:
        group = QGroupBox("Progress")
        layout = QVBoxLayout()

        self.phase_label = QLabel("Phase: —")
        layout.addWidget(self.phase_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        self.status_label = QLabel("Idle.")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        layout.addWidget(self.log_view)

        group.setLayout(layout)
        return group

    def _add_slider_row(
        self,
        layout: QVBoxLayout,
        label_text: str,
        minimum: int,
        maximum: int,
        default: int,
        on_commit=None,
    ) -> tuple[QSlider, QSpinBox]:
        """Add a labelled QSlider paired with a QSpinBox, kept in sync both ways.

        Returns the (slider, spinbox) pair. ``on_commit`` (optional) is called
        when the user finishes changing the value (slider release / spinbox
        edit), for low-frequency persistence.
        """
        default = max(minimum, min(maximum, int(default)))

        row = QHBoxLayout()
        label = QLabel(label_text)
        label.setMinimumWidth(120)

        slider = QSlider(Qt.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(default)

        spin = QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setValue(default)
        spin.setMaximumWidth(80)

        # Two-way binding. setValue only re-emits on an actual change, so this
        # settles immediately instead of looping.
        slider.valueChanged.connect(spin.setValue)
        spin.valueChanged.connect(slider.setValue)

        if on_commit is not None:
            slider.sliderReleased.connect(on_commit)
            spin.editingFinished.connect(on_commit)

        row.addWidget(label)
        row.addWidget(slider, 1)
        row.addWidget(spin)
        layout.addLayout(row)
        return slider, spin

    # ------------------------------------------------------------------ #
    # Config load / persistence
    # ------------------------------------------------------------------ #

    def _load_from_config(self):
        mode = self.config.get_run_mode() or "local"
        if mode == "remote":
            self.remote_radio.setChecked(True)
        else:
            self.local_radio.setChecked(True)
        # Ensure group visibility reflects the mode even if the initial
        # setChecked did not emit a toggle.
        self._on_target_changed()

        # Remote transport + its fields.
        if (self.config.get_remote_transport() or "direct") == "flow":
            self.transport_flow_radio.setChecked(True)
        else:
            self.transport_direct_radio.setChecked(True)
        self._on_transport_changed()

        self.endpoint_id_edit.setText(self.config.get("globus_endpoint_id") or "")
        self.dest_collection_edit.setText(self.config.get("globus_dest_collection") or "")
        self.remote_home_edit.setText(self.config.get("remote_home_dir") or "")
        self.flow_id_edit.setText(self.config.get_globus_flow_id() or "")
        self.collection_edit.setText(self.config.get_globus_local_collection() or "")

        # Processing options (fall back to the first item if a stored value is
        # unknown, so findData == -1 never leaves the combo blank).
        out_idx = self.output_combo.findData(self.config.get("process.output_mode", "zarr"))
        self.output_combo.setCurrentIndex(out_idx if out_idx >= 0 else 0)
        disp_idx = self.dispatch_combo.findData(self.config.get("process.dispatch_mode", "auto"))
        self.dispatch_combo.setCurrentIndex(disp_idx if disp_idx >= 0 else 0)
        self.sequence_check.setChecked(bool(self.config.get("process.sequence", False)))
        self.keep_recipes_check.setChecked(bool(self.config.get("process.keep_recipes", False)))

    def _save_processing_options(self, *_args):
        if self._loading:
            return
        self.config.set("process.output_mode", self.output_combo.currentData())
        self.config.set("process.dispatch_mode", self.dispatch_combo.currentData())
        self.config.set("process.sequence", self.sequence_check.isChecked())
        self.config.set("process.keep_recipes", self.keep_recipes_check.isChecked())

    def _save_local_workers(self):
        self.config.set_local_workers(self.workers_spin.value())

    def _save_remote_allocation(self):
        self.config.set_remote_allocation(
            self.nodes_spin.value(),
            self.wpn_spin.value(),
            self.walltime_spin.value(),
        )

    # ------------------------------------------------------------------ #
    # Workspace + recipes
    # ------------------------------------------------------------------ #

    def set_workspace(self, path: str | None):
        """Point the tab at a new workspace and reload its recipe list."""
        self.workspace_path = path
        self.refresh_recipes()

    def refresh_recipes(self):
        """(Re)populate the recipe checkbox list from <workspace>/Params/recipes/."""
        # Clear existing checkbox rows (keep the trailing stretch item).
        for checkbox, _path in self._recipe_rows:
            self.recipe_vbox.removeWidget(checkbox)
            checkbox.deleteLater()
        self._recipe_rows = []

        if not self.workspace_path:
            self.recipe_status_label.setText("No workspace selected.")
            return

        recipes_dir = os.path.join(self.workspace_path, "Params", "recipes")
        if not os.path.isdir(recipes_dir):
            self.recipe_status_label.setText(f"No recipes directory:\n{recipes_dir}")
            return

        paths = sorted(glob.glob(os.path.join(recipes_dir, "*.json")))
        if not paths:
            self.recipe_status_label.setText(f"No recipes (*.json) in {recipes_dir}")
            return

        for path in paths:
            checkbox = QCheckBox(os.path.basename(path))
            checkbox.setToolTip(path)
            # Insert before the trailing stretch so rows stay top-aligned.
            self.recipe_vbox.insertWidget(self.recipe_vbox.count() - 1, checkbox)
            self._recipe_rows.append((checkbox, os.path.abspath(path)))

        self.recipe_status_label.setText(f"{len(paths)} recipe(s) found.")

    def _set_all_recipes(self, checked: bool):
        for checkbox, _path in self._recipe_rows:
            checkbox.setChecked(checked)

    def _checked_recipes(self) -> list[str]:
        return [path for checkbox, path in self._recipe_rows if checkbox.isChecked()]

    # ------------------------------------------------------------------ #
    # Drag-and-drop recipe import
    # ------------------------------------------------------------------ #

    @staticmethod
    def _dropped_json_paths(event) -> list[str]:
        """Local ``.json`` file paths carried by a drag/drop event (may be empty)."""
        mime = event.mimeData()
        if not mime.hasUrls():
            return []
        return [
            url.toLocalFile()
            for url in mime.urls()
            if url.isLocalFile() and url.toLocalFile().lower().endswith(".json")
        ]

    def dragEnterEvent(self, event):
        if self._dropped_json_paths(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if self._dropped_json_paths(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        paths = self._dropped_json_paths(event)
        if not paths:
            event.ignore()
            return
        self._import_dropped_recipes(paths)
        event.acceptProposedAction()

    def _import_dropped_recipes(self, paths: list[str]):
        """Copy dropped recipe files into the workspace and auto-select them."""
        if not self.workspace_path:
            QMessageBox.warning(
                self,
                "No workspace",
                "Select a workspace before adding recipes — dropped files are "
                "copied into <workspace>/Params/recipes/.",
            )
            return

        dest_dir = os.path.join(self.workspace_path, "Params", "recipes")
        copied, invalid, collisions = import_recipe_files(paths, dest_dir)

        if collisions:
            resp = QMessageBox.question(
                self,
                "Overwrite recipes?",
                "These recipes already exist in the workspace:\n\n"
                + "\n".join(f"• {c}" for c in collisions)
                + "\n\nOverwrite them?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if resp == QMessageBox.Yes:
                colliding_sources = [p for p in paths if os.path.basename(p) in set(collisions)]
                more, _, _ = import_recipe_files(colliding_sources, dest_dir, overwrite=True)
                copied.extend(more)
                collisions = []

        self.refresh_recipes()

        # Auto-check the freshly imported recipes.
        copied_set = set(copied)
        for checkbox, path in self._recipe_rows:
            if os.path.basename(path) in copied_set:
                checkbox.setChecked(True)

        parts = []
        if copied:
            parts.append(f"Added {len(copied)} recipe(s).")
        if invalid:
            parts.append(f"Ignored {len(invalid)} non-recipe file(s).")
        if collisions:
            parts.append(f"Skipped {len(collisions)} existing.")
        if parts:
            message = " ".join(parts)
            self.recipe_status_label.setText(message)
            self._log(f"Drag-and-drop: {message}")

    # ------------------------------------------------------------------ #
    # Target switching
    # ------------------------------------------------------------------ #

    def _on_target_changed(self, *_args):
        local = self.local_radio.isChecked()
        self.local_group.setVisible(local)
        self.remote_group.setVisible(not local)
        self.globus_group.setVisible(not local)
        if not self._loading:
            self.config.set_run_mode("local" if local else "remote")

    def _on_transport_changed(self, *_args):
        """Toggle Direct vs Flow field visibility and persist the transport."""
        direct = self.transport_direct_radio.isChecked()
        self.direct_box.setVisible(direct)
        self.flow_box.setVisible(not direct)
        if not self._loading:
            self.config.set_remote_transport("direct" if direct else "flow")

    # ------------------------------------------------------------------ #
    # Run / stop
    # ------------------------------------------------------------------ #

    def _on_run_clicked(self):
        if self.worker is not None and self.worker.isRunning():
            return

        local = self.local_radio.isChecked()
        recipes = self._checked_recipes()
        workers = self.workers_spin.value()

        if local:
            num_nodes = workers_per_node = walltime_hours = None
        else:
            num_nodes = self.nodes_spin.value()
            workers_per_node = self.wpn_spin.value()
            walltime_hours = self.walltime_spin.value()

        spec = RunSpec(
            recipes=recipes,
            home=self.workspace_path or "",
            workers=workers,
            num_nodes=num_nodes,
            workers_per_node=workers_per_node,
            walltime_hours=walltime_hours,
            output=self.output_combo.currentData(),
            dispatch=self.dispatch_combo.currentData(),
            sequence=self.sequence_check.isChecked(),
            move_recipes=not self.keep_recipes_check.isChecked(),
        )

        errors = spec.validate()
        if errors:
            QMessageBox.warning(
                self,
                "Cannot start run",
                "Please fix the following before running:\n\n"
                + "\n".join(f"• {e}" for e in errors),
            )
            return

        # Persist the allocation used for this run (belt-and-suspenders; the
        # sliders also persist on commit).
        if local:
            self._save_local_workers()
        else:
            self._save_remote_allocation()

        mode = "local" if local else "remote"
        try:
            service = make_run_service(mode, self.config)
        except NotImplementedError:
            # Real backend not wired yet — fall back to the scripted stub so the
            # tab is still fully demoable, and tell the user the run is simulated.
            service = make_run_service("stub")
            self._log(
                f"Note: the '{mode}' backend is not wired yet — running a "
                f"SIMULATED (stub) run instead."
            )
            self.status_label.setText(f"Simulated {mode} run (backend unavailable).")
        except Exception as exc:
            QMessageBox.critical(
                self, "Backend error", f"Could not create the run service:\n\n{exc}"
            )
            return

        summary = f"{len(recipes)} recipe(s), output={spec.output}, workers={workers}"
        if not local:
            summary += (
                f", nodes={num_nodes}, workers/node={workers_per_node}, "
                f"walltime={walltime_hours}h"
            )
        self._log(f"Starting {mode} run: {summary}")

        # Enter running state.
        self.run_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.open_results_btn.setVisible(False)  # hidden until this run produces output
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.phase_label.setText("Phase: starting")
        self._last_log_key = None

        self.worker = RunProgressWorker(service, spec)
        self.worker.status_updated.connect(self._on_status)
        self.worker.run_finished.connect(self._on_run_finished)
        self.worker.run_failed.connect(self._on_run_failed)
        self.worker.start()

    def _on_stop_clicked(self):
        if self.worker is not None and self.worker.isRunning():
            self.stop_btn.setEnabled(False)
            self.status_label.setText("Stopping…")
            self._log("Stop requested — cancelling run.")
            self.worker.stop()  # sets flag; worker cancels on its own thread

    # ------------------------------------------------------------------ #
    # Worker signal handlers (GUI thread)
    # ------------------------------------------------------------------ #

    def _on_status(self, status):
        progress = getattr(status, "progress", -1.0)
        if progress is not None and progress >= 0:
            if self.progress_bar.maximum() == 0:
                self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(int(progress * 100))
        else:
            # Unknown progress → busy / indeterminate bar.
            self.progress_bar.setRange(0, 0)

        self.status_label.setText(status.message or status.state)
        self.phase_label.setText(f"Phase: {status.phase}")

        key = (status.state, status.phase)
        if key != self._last_log_key:
            self._last_log_key = key
            self._log(f"[{status.state}] {status.phase}: {status.message}")

    def _on_run_finished(self, status):
        self.progress_bar.setRange(0, 100)
        if status is None:
            self.status_label.setText("Stopped.")
            self.phase_label.setText("Phase: —")
            self._reset_run_ui()
            return

        detail = getattr(status, "detail", None) or {}
        if status.state == RunState.SUCCEEDED:
            self.progress_bar.setValue(100)
        self.status_label.setText(status.message or status.state)
        self.phase_label.setText(f"Phase: {status.phase}")
        self._log(f"Run finished: {status.state} — {status.message}")

        if status.state == RunState.SUCCEEDED:
            # Reveal an "Open results" link to where the data landed.
            output_path = detail.get("output_path")
            if output_path:
                self._last_output_path = output_path
                self.open_results_btn.setVisible(True)
                self._log(f"Results saved to: {output_path}")
            log_path = detail.get("log_path")
            if log_path:
                self._log(f"Run log: {log_path}")
        elif status.state == RunState.FAILED:
            # Point the user at the saved crash log (if the backend wrote one).
            # The log itself is NOT streamed into this panel — just a pointer.
            self._notify_failure(status.message or "The batch run failed.", detail.get("log_path"))

        self._reset_run_ui()

    def _open_last_results(self):
        """Open the results folder from the most recent successful run."""
        if self._last_output_path:
            self._open_path(self._last_output_path)

    def _notify_failure(self, message: str, log_path: str | None):
        """Surface a failed run with a concise dialog pointing at the crash log."""
        if not log_path:
            QMessageBox.warning(self, "Local run failed", message)
            return

        self._log(f"A full crash log was saved to: {log_path}")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Warning)
        box.setWindowTitle("Local run failed")
        box.setText("The batch run failed before completing.")
        box.setInformativeText(f"A full log was saved to:\n{log_path}")
        open_log_btn = box.addButton("Open log", QMessageBox.ActionRole)
        open_dir_btn = box.addButton("Open folder", QMessageBox.ActionRole)
        box.addButton(QMessageBox.Close)
        box.exec()

        clicked = box.clickedButton()
        if clicked is open_log_btn:
            self._open_path(log_path)
        elif clicked is open_dir_btn:
            self._open_path(os.path.dirname(log_path))

    @staticmethod
    def _open_path(path: str):
        """Open a file or folder with the OS default handler (Qt-native, no subprocess)."""
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _on_run_failed(self, error: str):
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.status_label.setText("Run failed to start.")
        self.phase_label.setText("Phase: —")
        self._log(f"ERROR: {error}")
        QMessageBox.critical(self, "Run failed", error)
        self._reset_run_ui()

    def _reset_run_ui(self):
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _log(self, message: str):
        self.log_view.append(message)
