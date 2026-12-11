# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Dataset Browser Widgets
=======================
Widgets for loading and browsing Zarr datasets.

Extracted from data_analyzer.py for modularity.
"""

import json
import os

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
)


class BulkLoadWorker(QThread):
    """Worker thread for loading multiple Zarr datasets.

    Signals:
        progress_updated: (progress_value, current_dataset_name)
        dataset_loaded: (dataset_path, dataset_object)
        load_error: (dataset_path, error_message)
        finished: (loaded_count, total_count)
    """

    progress_updated = Signal(int, str)
    dataset_loaded = Signal(str, object)
    load_error = Signal(str, str)
    finished = Signal(int, int)

    def __init__(self, zarr_dirs):
        super().__init__()
        self.zarr_dirs = zarr_dirs
        self.should_stop = False

    def run(self):
        """Load datasets in background thread."""
        loaded_count = 0
        total_count = len(self.zarr_dirs)

        for i, zarr_dir in enumerate(self.zarr_dirs):
            if self.should_stop:
                break

            try:
                dataset_name = os.path.basename(zarr_dir)
                self.progress_updated.emit(i, dataset_name)

                # Load the dataset
                metadata_path = os.path.join(zarr_dir, "metadata.json")
                if not os.path.exists(metadata_path):
                    raise ValueError("No metadata.json found")

                with open(metadata_path) as f:
                    metadata = json.load(f)

                from XRD.core.gsas_processing import (
                    GSASParams,
                    PeakParams,
                    Stages,
                    XRDDataset,
                    stage_from_string,
                )

                # Load parameters from metadata
                params_data = metadata.get("params", {})

                # Reconstruct active_peaks from metadata
                active_peaks = []
                if "active_peaks" in params_data and params_data["active_peaks"]:
                    for peak_data in params_data["active_peaks"]:
                        peak = PeakParams(
                            name=peak_data.get("name", "Unknown Peak"),
                            miller_index=peak_data.get("miller_index", "211"),
                            position=peak_data.get("position", 8.46),
                            limits=tuple(peak_data.get("limits", [8.2, 8.8])),
                        )
                        active_peaks.append(peak)
                else:
                    # Fallback: detect peaks from dataset shape
                    n_peaks = metadata.get("n_peaks", 3)
                    for j in range(n_peaks):
                        peak = PeakParams(f"Unknown {j+1}", f"hkl{j+1}", 8.0, (7.5, 8.5))
                        active_peaks.append(peak)

                # Get stage from metadata (accepts current names + legacy BEF/AFT/CONT/DELT)
                stage = stage_from_string(params_data.get("stage"), default=Stages.IN)

                # Create GSASParams with all required fields
                params = GSASParams(
                    home_dir="",
                    images_path="",
                    refs_path=None,
                    control_file="",
                    mask_file="",
                    intplot_export=False,
                    sample=params_data.get("sample", "Unknown"),
                    setting=params_data.get("setting", "Unknown"),
                    stage=stage,
                    notes=params_data.get("notes", ""),
                    exposure=params_data.get("exposure", "019"),
                    active_peaks=active_peaks,
                    azimuths=tuple(params_data.get("azimuths", (-110, 110))),
                    frames=tuple(params_data.get("frames", (0, 100))),
                    spacing=params_data.get("spacing", 5),
                    step=1,
                    pixel_size=(172.0, 172.0),
                    wavelength=0.1726,
                    detector_size=(1475, 1679),
                )

                # Load dataset
                dataset = XRDDataset.load(zarr_dir, params)

                # Basic validation
                if dataset.data.shape[0] == 0:
                    raise ValueError("Dataset has no peaks")

                self.dataset_loaded.emit(zarr_dir, dataset)
                loaded_count += 1

            except Exception as e:
                self.load_error.emit(zarr_dir, str(e))

        self.finished.emit(loaded_count, total_count)

    def stop(self):
        """Stop the loading process."""
        self.should_stop = True


class BulkLoadProgressDialog(QDialog):
    """Progress dialog for bulk loading Zarr datasets."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Loading Zarr Datasets")
        self.setModal(True)
        self.setFixedSize(400, 200)

        # Layout
        layout = QVBoxLayout(self)

        # Progress info
        self.status_label = QLabel("Preparing to load datasets...")
        layout.addWidget(self.status_label)

        # Progress bar
        self.progress_bar = QProgressBar()
        layout.addWidget(self.progress_bar)

        # Current dataset label
        self.current_dataset_label = QLabel("")
        self.current_dataset_label.setStyleSheet("font-size: 10px; color: #666;")
        layout.addWidget(self.current_dataset_label)

        # Error summary
        self.error_summary = QTextEdit()
        self.error_summary.setMaximumHeight(80)
        self.error_summary.setVisible(False)
        layout.addWidget(self.error_summary)

        # Buttons
        button_layout = QHBoxLayout()
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.accept)
        self.close_btn.setVisible(False)

        button_layout.addStretch()
        button_layout.addWidget(self.cancel_btn)
        button_layout.addWidget(self.close_btn)
        layout.addLayout(button_layout)

        # Track errors
        self.errors = []

    def update_progress(self, current, total, current_dataset):
        """Update the progress display."""
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current + 1)
        self.status_label.setText(f"Loading {current + 1} of {total} datasets...")
        self.current_dataset_label.setText(f"Current: {current_dataset}")

    def add_error(self, dataset_path, error_message):
        """Add an error to the summary."""
        dataset_name = os.path.basename(dataset_path)
        self.errors.append(f"{dataset_name}: {error_message}")

        if not self.error_summary.isVisible():
            self.error_summary.setVisible(True)
            self.setFixedSize(400, 300)

        self.error_summary.setText("\n".join(self.errors))

    def loading_finished(self, loaded_count, total_count):
        """Handle loading completion."""
        self.progress_bar.setValue(total_count)

        if loaded_count == total_count:
            self.status_label.setText(f"Successfully loaded all {total_count} datasets!")
            self.close_btn.setStyleSheet(
                "QPushButton { background-color: #4CAF50; color: white; font-weight: bold; }"
            )
            QTimer.singleShot(3000, self.accept)
        else:
            failed_count = total_count - loaded_count
            self.status_label.setText(
                f"Loaded {loaded_count} of {total_count} datasets ({failed_count} failed)"
            )

        self.cancel_btn.setVisible(False)
        self.close_btn.setVisible(True)
        self.current_dataset_label.setText("Loading complete.")


class DatasetListWidget(QListWidget):
    """Widget for managing loaded datasets."""

    def __init__(self):
        super().__init__()
        self.datasets = {}
        self.setSelectionMode(QListWidget.ExtendedSelection)

    def add_dataset(self, dataset_path: str, dataset):
        """Add a dataset to the list.

        Args:
            dataset_path: Path to the Zarr dataset
            dataset: XRDDataset instance
        """
        # Create display name
        os.path.basename(dataset_path)
        if dataset.params.notes:
            note_text = dataset.params.notes
        else:
            stage_labels = {"IN": "In-Situ", "EX": "Ex-Situ"}
            note_text = stage_labels.get(dataset.params.stage.name, dataset.params.stage.name)
        display_name = f"{dataset.params.sample} - {note_text}"
        if hasattr(dataset.params, "active_peaks"):
            peak_names = [peak.miller_index for peak in dataset.params.active_peaks[:2]]
            display_name += f" - {'/'.join(peak_names)}"

        # Append date if available
        if hasattr(dataset, "created_timestamp") and dataset.created_timestamp:
            try:
                # Parse ISO timestamp (YYYY-MM-DDTHH:MM:SS.mmmmmm)
                # We want: [YYYY-MM-DD HH:MM]
                ts = str(dataset.created_timestamp)
                if "T" in ts:
                    date_part, time_part = ts.split("T")
                    # Take HH:MM from time part
                    time_short = time_part.split(".")[0].rsplit(":", 1)[0]
                    display_name += f" [{date_part} {time_short}]"
                else:
                    display_name += f" [{ts}]"
            except Exception:
                pass  # Fail silently on date format error
        else:
            # Explicitly mark legacy datasets
            display_name += " [No Date]"

        # Add to list
        item = QListWidgetItem(display_name)
        item.setData(Qt.UserRole, dataset_path)
        self.addItem(item)

        # Store dataset
        self.datasets[dataset_path] = dataset

    def get_selected_datasets(self):
        """Get currently selected datasets."""
        selected = []
        for item in self.selectedItems():
            path = item.data(Qt.UserRole)
            if path in self.datasets:
                selected.append(self.datasets[path])
        return selected

    def clear_datasets(self):
        """Clear all datasets."""
        self.clear()
        self.datasets.clear()
