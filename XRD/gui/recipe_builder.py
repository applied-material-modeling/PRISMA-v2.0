#!/usr/bin/env python3
# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
XRD Recipe Builder
==================
Simple GUI for creating JSON recipe files for XRD data processing.
Stays open to allow creation of multiple recipes for batch processing.

This replaces the old interface.py with a cleaner, focused approach.
Recipes are saved to the recipes/ directory for batch processing.

Author(s): William Gonzalez, Adrian Guzman, Luke Davenport, Cinta Lorenzo-Martin
"""

import json
import os
import sys
from datetime import datetime

from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


class PeakWidget(QWidget):
    """Widget for managing a single peak configuration."""

    def __init__(self, peak_data=None):
        super().__init__()
        self.setup_ui()
        if peak_data:
            self.load_peak_data(peak_data)

    def setup_ui(self):
        layout = QHBoxLayout()

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Peak Name (e.g., Martensite 211)")

        self.miller_edit = QLineEdit()
        self.miller_edit.setPlaceholderText("Miller Index (e.g., 211)")

        self.position_spin = QDoubleSpinBox()
        self.position_spin.setRange(0.1, 20.0)
        self.position_spin.setDecimals(3)
        self.position_spin.setSingleStep(0.001)

        self.min_limit_spin = QDoubleSpinBox()
        self.min_limit_spin.setRange(0.1, 20.0)
        self.min_limit_spin.setDecimals(3)
        self.min_limit_spin.setSingleStep(0.001)

        self.max_limit_spin = QDoubleSpinBox()
        self.max_limit_spin.setRange(0.1, 20.0)
        self.max_limit_spin.setDecimals(3)
        self.max_limit_spin.setSingleStep(0.001)

        self.remove_btn = QPushButton("Remove")
        self.remove_btn.setMaximumWidth(80)

        layout.addWidget(QLabel("Name:"))
        layout.addWidget(self.name_edit)
        layout.addWidget(QLabel("Miller:"))
        layout.addWidget(self.miller_edit)
        layout.addWidget(QLabel("Position:"))
        layout.addWidget(self.position_spin)
        layout.addWidget(QLabel("Min:"))
        layout.addWidget(self.min_limit_spin)
        layout.addWidget(QLabel("Max:"))
        layout.addWidget(self.max_limit_spin)
        layout.addWidget(self.remove_btn)

        self.setLayout(layout)

    def load_peak_data(self, data):
        self.name_edit.setText(data.get("name", ""))
        self.miller_edit.setText(data.get("miller_index", ""))
        self.position_spin.setValue(data.get("position", 8.0))
        limits = data.get("limits", [7.5, 8.5])
        self.min_limit_spin.setValue(limits[0])
        self.max_limit_spin.setValue(limits[1])

    def get_peak_data(self):
        return {
            "name": self.name_edit.text(),
            "miller_index": self.miller_edit.text(),
            "position": self.position_spin.value(),
            "limits": [self.min_limit_spin.value(), self.max_limit_spin.value()],
        }


class ResponsiveFormWidget(QWidget):
    """Widget that arranges QGroupBox children in a responsive grid layout.
    Switches between single-column and two-column based on available width.
    """

    COLUMN_THRESHOLD_UP = 900
    COLUMN_THRESHOLD_DOWN = 850

    def __init__(self, parent=None):
        super().__init__(parent)
        self._is_two_column = None
        self._grid_layout = QGridLayout()
        self._grid_layout.setSpacing(10)
        self._grid_layout.setContentsMargins(10, 10, 10, 10)
        self.setLayout(self._grid_layout)

        self._full_width_top = []
        self._paired_groups = []
        self._full_width_bottom = []

    def set_groups(self, full_width_top, paired, full_width_bottom):
        """Register groups for layout management.

        full_width_top: list of QGroupBox that always span full width (top)
        paired: list of (left, right) tuples for two-column pairing
        full_width_bottom: list of QGroupBox that always span full width (bottom)
        """
        self._full_width_top = full_width_top
        self._paired_groups = paired
        self._full_width_bottom = full_width_bottom
        self._apply_layout(self.width() >= self.COLUMN_THRESHOLD_UP)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        w = event.size().width()
        if self._is_two_column:
            want_two_col = w >= self.COLUMN_THRESHOLD_DOWN
        else:
            want_two_col = w >= self.COLUMN_THRESHOLD_UP
        if want_two_col != self._is_two_column:
            self._apply_layout(want_two_col)

    def _apply_layout(self, two_column):
        self._is_two_column = two_column

        while self._grid_layout.count():
            self._grid_layout.takeAt(0)

        row = 0

        for group in self._full_width_top:
            self._grid_layout.addWidget(group, row, 0, 1, 2)
            row += 1

        if two_column:
            for left, right in self._paired_groups:
                self._grid_layout.addWidget(left, row, 0)
                self._grid_layout.addWidget(right, row, 1)
                row += 1
            self._grid_layout.setColumnStretch(0, 1)
            self._grid_layout.setColumnStretch(1, 1)
        else:
            for left, right in self._paired_groups:
                self._grid_layout.addWidget(left, row, 0, 1, 2)
                row += 1
                self._grid_layout.addWidget(right, row, 0, 1, 2)
                row += 1
            self._grid_layout.setColumnStretch(0, 1)
            self._grid_layout.setColumnStretch(1, 0)

        for group in self._full_width_bottom:
            self._grid_layout.addWidget(group, row, 0, 1, 2)
            row += 1


class RecipeBuilder(QMainWindow):
    def __init__(self, workspace_path=None):
        super().__init__()
        self.setWindowTitle("XRD Recipe Builder v3.0")
        self.setGeometry(100, 100, 900, 700)

        # Store workspace path
        self.workspace_path = workspace_path

        # Default values
        self.default_values = {
            "home_dir": workspace_path
            if workspace_path
            else os.getcwd(),  # Use workspace if provided
            "images_path": "",  # User must specify
            "refs_path": "",  # Optional
            "sample": "A1",
            "setting": "Standard",
            "stage": "IN",
            "step": 1,
            "spacing": 360,
            "frame_start": 0,
            "frame_end": -1,
            "az_start": -180,
            "az_end": 180,
            "exposure": "019",
            "notes": "",
        }

        self.peak_widgets = []
        self.setup_ui()
        self.load_defaults()

    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # Main layout
        main_layout = QVBoxLayout()

        # Scroll area for the form
        scroll = QScrollArea()
        self._responsive_form = ResponsiveFormWidget()

        # Home Directory Group (for outputs)
        home_group = QGroupBox("Output Directory")
        home_layout = QVBoxLayout()

        home_dir_layout = QHBoxLayout()
        self.home_dir_edit = QLineEdit()
        self.home_dir_edit.setPlaceholderText(
            "Select root directory for processed data and analysis"
        )
        self.home_dir_btn = QPushButton("Browse")
        self.home_dir_btn.clicked.connect(lambda: self.browse_folder(self.home_dir_edit))
        home_dir_layout.addWidget(QLabel("Home Directory:"))
        home_dir_layout.addWidget(self.home_dir_edit)
        home_dir_layout.addWidget(self.home_dir_btn)

        home_layout.addLayout(home_dir_layout)
        home_layout.addWidget(
            QLabel(
                "Note: Processed data will be saved to {home}/Processed/, analysis to {home}/Analysis/"
            )
        )

        home_group.setLayout(home_layout)

        # Data Locations Group (NEW - explicit paths)
        data_group = QGroupBox("Input Data Locations")
        data_layout = QVBoxLayout()

        # Images path
        images_layout = QHBoxLayout()
        self.images_path_edit = QLineEdit()
        self.images_path_edit.setPlaceholderText("Select directory containing diffraction images")
        self.images_path_btn = QPushButton("Browse")
        self.images_path_btn.clicked.connect(lambda: self.browse_folder(self.images_path_edit))
        images_layout.addWidget(QLabel("Images Directory:"))
        images_layout.addWidget(self.images_path_edit)
        images_layout.addWidget(self.images_path_btn)

        # Refs path (optional)
        refs_layout = QHBoxLayout()
        self.refs_path_edit = QLineEdit()
        self.refs_path_edit.setPlaceholderText(
            "Optional: Select directory containing reference images"
        )
        self.refs_path_btn = QPushButton("Browse")
        self.refs_path_btn.clicked.connect(lambda: self.browse_folder(self.refs_path_edit))
        self.refs_path_clear_btn = QPushButton("Clear")
        self.refs_path_clear_btn.clicked.connect(lambda: self.refs_path_edit.clear())
        self.refs_path_clear_btn.setMaximumWidth(60)
        refs_layout.addWidget(QLabel("References Directory:"))
        refs_layout.addWidget(self.refs_path_edit)
        refs_layout.addWidget(self.refs_path_btn)
        refs_layout.addWidget(self.refs_path_clear_btn)

        self.no_refs_checkbox = QCheckBox(
            "No reference images (strain calculation will be disabled)"
        )
        self.no_refs_checkbox.stateChanged.connect(self.toggle_refs_input)

        data_layout.addLayout(images_layout)
        data_layout.addLayout(refs_layout)
        data_layout.addWidget(self.no_refs_checkbox)
        data_layout.addWidget(
            QLabel("Note: If no references provided, strain analysis will be skipped")
        )

        data_group.setLayout(data_layout)

        # Test Metadata Group
        metadata_group = QGroupBox("Test Metadata")
        metadata_layout = QGridLayout()

        self.sample_edit = QLineEdit()
        self.stage_edit = QLineEdit()
        self.stage_edit.setPlaceholderText("e.g. in-situ, ex-situ")
        self.setting_edit = QLineEdit()
        self.exposure_edit = QLineEdit()
        self.y_axis_label_edit = QLineEdit()
        self.y_axis_label_edit.setPlaceholderText("e.g. Time (min), Depth (μm)")

        metadata_layout.addWidget(QLabel("Sample:"), 0, 0)
        metadata_layout.addWidget(self.sample_edit, 0, 1)
        metadata_layout.addWidget(QLabel("Stage:"), 0, 2)
        metadata_layout.addWidget(self.stage_edit, 0, 3)
        metadata_layout.addWidget(QLabel("Setting:"), 1, 0)
        metadata_layout.addWidget(self.setting_edit, 1, 1)
        metadata_layout.addWidget(QLabel("Exposure:"), 1, 2)
        metadata_layout.addWidget(self.exposure_edit, 1, 3)
        metadata_layout.addWidget(QLabel("Y-Axis:"), 2, 0)
        metadata_layout.addWidget(self.y_axis_label_edit, 2, 1)

        metadata_group.setLayout(metadata_layout)

        # Calibration Group (merged files + options)
        calibration_group = QGroupBox("Calibration")
        calibration_layout = QVBoxLayout()

        # Control file row
        control_layout = QHBoxLayout()
        self.control_file_edit = QLineEdit()
        self.control_file_btn = QPushButton("Browse")
        self.control_file_btn.clicked.connect(
            lambda: self.browse_file(self.control_file_edit, "Control Files (*.imctrl)")
        )
        control_layout.addWidget(QLabel("Control File:"))
        control_layout.addWidget(self.control_file_edit)
        control_layout.addWidget(self.control_file_btn)
        calibration_layout.addLayout(control_layout)

        # Mask file row (legacy — .immask files have GSAS-II bugs)
        mask_layout = QHBoxLayout()
        self.mask_file_edit = QLineEdit()
        self.mask_file_edit.setPlaceholderText("Optional — use threshold masking below instead")
        self.mask_file_btn = QPushButton("Browse")
        self.mask_file_btn.clicked.connect(
            lambda: self.browse_file(self.mask_file_edit, "Mask Files (*.immask)")
        )
        mask_layout.addWidget(QLabel("Mask File:"))
        mask_layout.addWidget(self.mask_file_edit)
        mask_layout.addWidget(self.mask_file_btn)
        calibration_layout.addLayout(mask_layout)

        # Threshold-based masking (replaces broken .immask approach)
        threshold_layout = QHBoxLayout()
        self.mask_threshold_min_spin = QDoubleSpinBox()
        self.mask_threshold_min_spin.setRange(0, 1e9)
        self.mask_threshold_min_spin.setDecimals(0)
        self.mask_threshold_min_spin.setSpecialValueText("None")
        self.mask_threshold_min_spin.setValue(0)  # 0 = "None" (special value)
        self.mask_threshold_max_spin = QDoubleSpinBox()
        self.mask_threshold_max_spin.setRange(0, 1e9)
        self.mask_threshold_max_spin.setDecimals(0)
        self.mask_threshold_max_spin.setSpecialValueText("None")
        self.mask_threshold_max_spin.setValue(0)
        self.mask_sigma_spin = QDoubleSpinBox()
        self.mask_sigma_spin.setRange(0, 100)
        self.mask_sigma_spin.setDecimals(1)
        self.mask_sigma_spin.setSpecialValueText("None")
        self.mask_sigma_spin.setValue(0)  # 0 = "None"
        threshold_layout.addWidget(QLabel("Mask Min:"))
        threshold_layout.addWidget(self.mask_threshold_min_spin)
        threshold_layout.addWidget(QLabel("Max:"))
        threshold_layout.addWidget(self.mask_threshold_max_spin)
        threshold_layout.addWidget(QLabel("Sigma:"))
        threshold_layout.addWidget(self.mask_sigma_spin)
        calibration_layout.addLayout(threshold_layout)

        # Auto-calibrate checkbox
        self.auto_calibrate_checkbox = QCheckBox("Auto-calibrate from ceria images")
        self.auto_calibrate_checkbox.stateChanged.connect(self.toggle_calibration_inputs)
        calibration_layout.addWidget(self.auto_calibrate_checkbox)

        # Ceria folder row (grayed until auto-calibrate checked)
        ceria_layout = QHBoxLayout()
        self.ceria_folder_edit = QLineEdit()
        self.ceria_folder_edit.setEnabled(False)
        self.ceria_folder_btn = QPushButton("Browse")
        self.ceria_folder_btn.setEnabled(False)
        self.ceria_folder_btn.clicked.connect(lambda: self.browse_folder(self.ceria_folder_edit))
        ceria_layout.addWidget(QLabel("Ceria Folder:"))
        ceria_layout.addWidget(self.ceria_folder_edit)
        ceria_layout.addWidget(self.ceria_folder_btn)
        calibration_layout.addLayout(ceria_layout)

        # Calibrant + Beam center on one row (grayed until auto-calibrate checked)
        calib_detail_layout = QHBoxLayout()
        self.calibrant_combo = QComboBox()
        self.calibrant_combo.addItems(["CeO2", "Si SRM640c", "LaB6", "Al2O3"])
        self.calibrant_combo.setEnabled(False)
        self.beam_center_x_spin = QDoubleSpinBox()
        self.beam_center_x_spin.setRange(0, 5000)
        self.beam_center_x_spin.setDecimals(1)
        self.beam_center_x_spin.setValue(737.5)
        self.beam_center_x_spin.setEnabled(False)
        self.beam_center_y_spin = QDoubleSpinBox()
        self.beam_center_y_spin.setRange(0, 5000)
        self.beam_center_y_spin.setDecimals(1)
        self.beam_center_y_spin.setValue(839.5)
        self.beam_center_y_spin.setEnabled(False)
        calib_detail_layout.addWidget(QLabel("Calibrant:"))
        calib_detail_layout.addWidget(self.calibrant_combo)
        calib_detail_layout.addWidget(QLabel("Beam Center:"))
        calib_detail_layout.addWidget(self.beam_center_x_spin)
        calib_detail_layout.addWidget(QLabel("\u00d7"))
        calib_detail_layout.addWidget(self.beam_center_y_spin)
        calibration_layout.addLayout(calib_detail_layout)

        calibration_group.setLayout(calibration_layout)

        # Detector & Beam Parameters Group (compact)
        detector_group = QGroupBox("Detector & Beam Parameters")
        detector_layout = QGridLayout()

        self.pixel_x_spin = QDoubleSpinBox()
        self.pixel_x_spin.setRange(1.0, 500.0)
        self.pixel_x_spin.setDecimals(1)
        self.pixel_x_spin.setValue(172.0)
        self.pixel_x_spin.setSuffix(" \u03bcm")

        self.pixel_y_spin = QDoubleSpinBox()
        self.pixel_y_spin.setRange(1.0, 500.0)
        self.pixel_y_spin.setDecimals(1)
        self.pixel_y_spin.setValue(172.0)
        self.pixel_y_spin.setSuffix(" \u03bcm")

        self.wavelength_spin = QDoubleSpinBox()
        self.wavelength_spin.setRange(0.05, 5.0)
        self.wavelength_spin.setDecimals(4)
        self.wavelength_spin.setValue(0.2400)
        self.wavelength_spin.setSuffix(" \u00c5")

        self.detector_x_spin = QSpinBox()
        self.detector_x_spin.setRange(100, 5000)
        self.detector_x_spin.setValue(1475)
        self.detector_x_spin.setSuffix(" px")

        self.detector_y_spin = QSpinBox()
        self.detector_y_spin.setRange(100, 5000)
        self.detector_y_spin.setValue(1679)
        self.detector_y_spin.setSuffix(" px")

        # Row 0: Pixel size + Wavelength
        detector_layout.addWidget(QLabel("Pixel Size:"), 0, 0)
        detector_layout.addWidget(self.pixel_x_spin, 0, 1)
        detector_layout.addWidget(QLabel("\u00d7"), 0, 2)
        detector_layout.addWidget(self.pixel_y_spin, 0, 3)
        detector_layout.addWidget(QLabel("Wavelength:"), 0, 4)
        detector_layout.addWidget(self.wavelength_spin, 0, 5)

        # Row 1: Detector dimensions
        detector_layout.addWidget(QLabel("Detector:"), 1, 0)
        detector_layout.addWidget(self.detector_x_spin, 1, 1)
        detector_layout.addWidget(QLabel("\u00d7"), 1, 2)
        detector_layout.addWidget(self.detector_y_spin, 1, 3)

        # Row 2: Preset buttons
        pilatus300k_btn = QPushButton("Pilatus 300K")
        pilatus300k_btn.clicked.connect(lambda: self.set_detector_preset("Pilatus 300K"))
        pilatus1m_btn = QPushButton("Pilatus 1M")
        pilatus1m_btn.clicked.connect(lambda: self.set_detector_preset("Pilatus 1M"))
        pilatus2m_btn = QPushButton("Pilatus 2M")
        pilatus2m_btn.clicked.connect(lambda: self.set_detector_preset("Pilatus 2M"))
        detector_layout.addWidget(pilatus300k_btn, 2, 0, 1, 2)
        detector_layout.addWidget(pilatus1m_btn, 2, 2, 1, 2)
        detector_layout.addWidget(pilatus2m_btn, 2, 4, 1, 2)

        detector_group.setLayout(detector_layout)

        # Processing Parameters Group (compact)
        processing_group = QGroupBox("Processing Parameters")
        processing_layout = QGridLayout()

        self.step_spin = QSpinBox()
        self.step_spin.setRange(1, 100)

        self.spacing_spin = QSpinBox()
        self.spacing_spin.setRange(1, 360)

        self.frame_start_spin = QSpinBox()
        self.frame_start_spin.setRange(0, 999999)

        self.frame_end_spin = QSpinBox()
        self.frame_end_spin.setRange(-1, 999999)

        self.az_start_spin = QSpinBox()
        self.az_start_spin.setRange(-360, 360)

        self.az_end_spin = QSpinBox()
        self.az_end_spin.setRange(-360, 360)

        processing_layout.addWidget(QLabel("Step:"), 0, 0)
        processing_layout.addWidget(self.step_spin, 0, 1)
        processing_layout.addWidget(QLabel("Spacing:"), 0, 2)
        processing_layout.addWidget(self.spacing_spin, 0, 3)
        processing_layout.addWidget(QLabel("Frames:"), 1, 0)
        processing_layout.addWidget(self.frame_start_spin, 1, 1)
        processing_layout.addWidget(QLabel("to"), 1, 2)
        processing_layout.addWidget(self.frame_end_spin, 1, 3)
        processing_layout.addWidget(QLabel("Azimuth:"), 2, 0)
        processing_layout.addWidget(self.az_start_spin, 2, 1)
        processing_layout.addWidget(QLabel("to"), 2, 2)
        processing_layout.addWidget(self.az_end_spin, 2, 3)

        processing_group.setLayout(processing_layout)

        # Peaks Group
        peaks_group = QGroupBox("Peak Configuration")
        peaks_layout = QVBoxLayout()

        # Peak action buttons: manual add + automatic detection + material-ID
        peak_btn_row = QHBoxLayout()

        add_peak_btn = QPushButton("Add Peak")
        add_peak_btn.clicked.connect(self.add_peak)
        peak_btn_row.addWidget(add_peak_btn)

        prepare_btn = QPushButton("Prepare pattern from images…")
        prepare_btn.setToolTip(
            "Integrate the raw images in 'Images Directory' using the selected "
            "control (.imctrl) file into a 1D pattern (no fitting), then detect "
            "peaks on it. Use this when you have raw images but no pattern file yet."
        )
        prepare_btn.clicked.connect(self.prepare_pattern_from_images)
        peak_btn_row.addWidget(prepare_btn)

        auto_detect_btn = QPushButton("Auto-detect from pattern…")
        auto_detect_btn.setToolTip(
            "Run automatic peak detection on a 1D pattern file "
            "(two columns: 2-theta, intensity) and fill the peak list."
        )
        auto_detect_btn.clicked.connect(self.auto_detect_peaks)
        peak_btn_row.addWidget(auto_detect_btn)

        identify_btn = QPushButton("Identify materials")
        identify_btn.setToolTip(
            "Search-match the current peak positions against the built-in phase "
            "catalog (steel phases, oxides, RRUFF minerals) and suggest phase names."
        )
        identify_btn.clicked.connect(self.identify_materials)
        peak_btn_row.addWidget(identify_btn)

        peaks_layout.addLayout(peak_btn_row)

        # Fully-automatic mode: when checked, PRISMA detects the peaks itself from the
        # measured pattern each time the recipe is processed — no manual peaks needed.
        self.auto_peaks_checkbox = QCheckBox(
            "Auto-detect peaks when processing (no manual peaks needed)"
        )
        self.auto_peaks_checkbox.setToolTip(
            "When checked, the recipe runs peak detection automatically on the "
            "integrated pattern during processing. The manual peak list below becomes "
            "optional — leave it empty to let PRISMA find every peak."
        )
        self.auto_peaks_checkbox.stateChanged.connect(self._on_auto_peaks_toggled)
        peaks_layout.addWidget(self.auto_peaks_checkbox)

        # Peaks container
        self.peaks_container = QWidget()
        self.peaks_layout = QVBoxLayout()
        self.peaks_container.setLayout(self.peaks_layout)
        peaks_layout.addWidget(self.peaks_container)

        peaks_group.setLayout(peaks_layout)

        # Notes Group
        notes_group = QGroupBox("Notes")
        notes_layout = QVBoxLayout()

        self.notes_edit = QTextEdit()
        self.notes_edit.setMinimumHeight(40)
        self.notes_edit.setMaximumHeight(80)
        notes_layout.addWidget(self.notes_edit)

        notes_group.setLayout(notes_layout)

        # Register groups with responsive layout manager
        self._responsive_form.set_groups(
            full_width_top=[home_group, data_group],
            paired=[
                (metadata_group, processing_group),
                (calibration_group, detector_group),
            ],
            full_width_bottom=[peaks_group, notes_group],
        )

        scroll.setWidget(self._responsive_form)
        scroll.setWidgetResizable(True)

        # Buttons
        button_layout = QHBoxLayout()

        save_btn = QPushButton("Save Recipe")
        save_btn.clicked.connect(self.save_recipe)

        load_btn = QPushButton("Load Recipe")
        load_btn.clicked.connect(self.load_recipe)

        clear_btn = QPushButton("Clear Form")
        clear_btn.clicked.connect(self.clear_form)

        button_layout.addWidget(save_btn)
        button_layout.addWidget(load_btn)
        button_layout.addWidget(clear_btn)
        button_layout.addStretch()

        # Add to main layout
        main_layout.addWidget(scroll)
        main_layout.addLayout(button_layout)

        central_widget.setLayout(main_layout)

    def toggle_refs_input(self, state):
        """Enable/disable refs input based on checkbox."""
        disabled = state == 2  # Qt.Checked == 2
        self.refs_path_edit.setDisabled(disabled)
        self.refs_path_btn.setDisabled(disabled)
        self.refs_path_clear_btn.setDisabled(disabled)
        if disabled:
            self.refs_path_edit.clear()

    def load_defaults(self):
        """Load default values into the form."""
        self.home_dir_edit.setText(self.default_values["home_dir"])
        self.images_path_edit.setText(self.default_values["images_path"])
        self.refs_path_edit.setText(self.default_values["refs_path"])
        self.sample_edit.setText(self.default_values["sample"])
        self.setting_edit.setText(self.default_values["setting"])
        self.stage_edit.setText(self.default_values["stage"])
        self.step_spin.setValue(self.default_values["step"])
        self.spacing_spin.setValue(self.default_values["spacing"])
        self.frame_start_spin.setValue(self.default_values["frame_start"])
        self.frame_end_spin.setValue(self.default_values["frame_end"])
        self.az_start_spin.setValue(self.default_values["az_start"])
        self.az_end_spin.setValue(self.default_values["az_end"])
        self.exposure_edit.setText(self.default_values["exposure"])
        self.notes_edit.setPlainText(self.default_values["notes"])

        # Add default peak
        self.add_peak(
            {
                "name": "Martensite 211",
                "miller_index": "211",
                "position": 8.46,
                "limits": [8.2, 8.8],
            }
        )

    def set_detector_preset(self, preset):
        """Set detector parameters based on preset selection."""
        presets = {
            "Pilatus 300K": {"pixel_size": (172.0, 172.0), "detector_size": (1475, 1679)},
            "Pilatus 1M": {"pixel_size": (172.0, 172.0), "detector_size": (1043, 981)},
            "Pilatus 2M": {"pixel_size": (172.0, 172.0), "detector_size": (1679, 1475)},
        }

        if preset in presets:
            config = presets[preset]
            self.pixel_x_spin.setValue(config["pixel_size"][0])
            self.pixel_y_spin.setValue(config["pixel_size"][1])
            self.detector_x_spin.setValue(config["detector_size"][0])
            self.detector_y_spin.setValue(config["detector_size"][1])
            # Update default beam center to detector center
            self.beam_center_x_spin.setValue(config["detector_size"][0] / 2.0)
            self.beam_center_y_spin.setValue(config["detector_size"][1] / 2.0)

    def toggle_calibration_inputs(self, state):
        """Enable/disable calibration inputs based on checkbox state."""
        enabled = state == 2  # Qt.Checked == 2
        self.ceria_folder_edit.setEnabled(enabled)
        self.ceria_folder_btn.setEnabled(enabled)
        self.calibrant_combo.setEnabled(enabled)
        self.beam_center_x_spin.setEnabled(enabled)
        self.beam_center_y_spin.setEnabled(enabled)
        # Disable manual control file when auto-calibrate is enabled
        self.control_file_edit.setEnabled(not enabled)
        self.control_file_btn.setEnabled(not enabled)

    def browse_folder(self, line_edit):
        """Browse for folder and update line edit."""
        folder = QFileDialog.getExistingDirectory(self, "Select Folder")
        if folder:
            line_edit.setText(folder.replace("\\", "/"))

    def browse_file(self, line_edit, file_filter):
        """Browse for file and update line edit."""
        file_path, _ = QFileDialog.getOpenFileName(self, "Select File", "", file_filter)
        if file_path:
            line_edit.setText(file_path.replace("\\", "/"))

    def add_peak(self, peak_data=None):
        """Add a new peak widget."""
        peak_widget = PeakWidget(peak_data)
        peak_widget.remove_btn.clicked.connect(lambda: self.remove_peak(peak_widget))

        self.peak_widgets.append(peak_widget)
        self.peaks_layout.addWidget(peak_widget)

    def _on_auto_peaks_toggled(self, _state):
        """Grey out the manual peak list when fully-automatic detection is on."""
        auto = self.auto_peaks_checkbox.isChecked()
        self.peaks_container.setEnabled(not auto)

    def remove_peak(self, peak_widget):
        """Remove a peak widget."""
        # With automatic detection on, the manual peak list may be emptied entirely.
        auto = getattr(self, "auto_peaks_checkbox", None) and self.auto_peaks_checkbox.isChecked()
        if len(self.peak_widgets) <= 1 and not auto:
            QMessageBox.warning(self, "Warning", "At least one peak must be configured.")
            return

        self.peak_widgets.remove(peak_widget)
        self.peaks_layout.removeWidget(peak_widget)
        peak_widget.deleteLater()

    # ------------------------------------------------------------------ #
    # Automatic peak detection + material identification
    # ------------------------------------------------------------------ #

    @staticmethod
    def _read_xy(path):
        """Read a two-column (2-theta, intensity) file; comma or whitespace sep."""
        import numpy as np

        for delim in (",", None):
            try:
                arr = np.loadtxt(path, delimiter=delim, comments="#")
            except Exception:
                continue
            if arr.ndim == 2 and arr.shape[1] >= 2:
                return arr[:, 0].astype(float), arr[:, 1].astype(float)
        raise ValueError("Could not read two numeric columns (2-theta, intensity) from this file.")

    def prepare_pattern_from_images(self):
        """Integrate the raw images in the form into a 1D pattern, then detect peaks.

        Breaks the chicken-and-egg: Auto-detect needs a 1D pattern file, but on a
        fresh dataset none exists yet. This runs integration only (no fitting) on the
        images + control file already entered in the form, writes a .xy beside the
        output directory, and offers to detect peaks on it immediately.
        """
        images = self.images_path_edit.text().strip()
        control = self.control_file_edit.text().strip()
        if not images or not control:
            QMessageBox.warning(
                self,
                "Prepare pattern",
                "Fill in both 'Images Directory' and 'Control File' first.",
            )
            return

        out_dir = self.home_dir_edit.text().strip() or images
        out_path = os.path.join(out_dir, "prepared_pattern.xy")
        try:
            from XRD.tools.prepare_pattern import prepare_pattern

            written = prepare_pattern(
                images=images, control=control, output_path=out_path, frame_index=0
            )
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Prepare pattern failed",
                f"Could not integrate images into a pattern:\n{exc}",
            )
            return

        QMessageBox.information(
            self,
            "Prepare pattern",
            f"Wrote a 1D pattern to:\n{written}\n\nNow detecting peaks on it…",
        )
        self._detect_peaks_from_file(str(written))

    def auto_detect_peaks(self):
        """Pick a 1D pattern file, detect peaks, and populate the peak list."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select 1D pattern (2-theta, intensity)",
            self.home_dir_edit.text() or "",
            "Patterns (*.csv *.xy *.txt *.dat);;All Files (*)",
        )
        if not path:
            return
        self._detect_peaks_from_file(path)

    def _detect_peaks_from_file(self, path: str):
        """Detect peaks from a 1D pattern file and populate the peak list.

        Shared by auto_detect_peaks (file picked by the user) and
        prepare_pattern_from_images (file just integrated from raw images).
        """
        try:
            from XRD.core.peak_detection import detect_peak_params

            two_theta, intensity = self._read_xy(path)
            peaks = detect_peak_params(two_theta, intensity)
        except Exception as exc:
            QMessageBox.critical(self, "Auto-detect failed", f"Could not detect peaks:\n{exc}")
            return

        if not peaks:
            QMessageBox.information(self, "Auto-detect", "No peaks were detected in this pattern.")
            return

        reply = QMessageBox.question(
            self,
            "Auto-detect peaks",
            f"Detected {len(peaks)} peak(s).\n\n"
            "Replace the current peak list with the detected peaks?\n"
            "(Choose No to append them instead.)",
            QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
            QMessageBox.Yes,
        )
        if reply == QMessageBox.Cancel:
            return
        if reply == QMessageBox.Yes:
            self._clear_all_peaks()

        for p in peaks:
            self.add_peak(
                {
                    "name": p.name,
                    "miller_index": p.miller_index,
                    "position": p.position,
                    "limits": list(p.limits),
                }
            )

    def identify_materials(self):
        """Search-match the current peak positions against the phase catalog."""
        positions = []
        for widget in self.peak_widgets:
            try:
                positions.append(float(widget.position_spin.value()))
            except Exception:
                continue
        positions = [p for p in positions if p > 0.0]
        if not positions:
            QMessageBox.information(
                self,
                "Identify materials",
                "Add or detect some peaks first, then identify materials.",
            )
            return

        wavelength = float(self.wavelength_spin.value())
        if wavelength <= 0.0:
            QMessageBox.warning(
                self,
                "Identify materials",
                "Set a valid wavelength (Calibration section) before identifying.",
            )
            return

        elements_text, ok = QInputDialog.getText(
            self,
            "Sample chemistry (optional)",
            "Elements present, comma-separated (e.g. Fe, O, Cr) — leave blank to "
            "search all phases:",
        )
        if not ok:
            return
        elements = [e.strip() for e in elements_text.split(",") if e.strip()] or None

        try:
            from XRD.core.phase_id import search_match

            result = search_match(
                positions,
                wavelength=wavelength,
                elements=elements,
                tol=0.06,
                max_phases=6,
                min_score=0.5,
            )
        except Exception as exc:
            QMessageBox.critical(self, "Identify materials failed", f"Search-match error:\n{exc}")
            return

        lines = [f"Searched {result.get('considered', 0)} catalog phases.", ""]
        if result["identified"]:
            lines.append("Likely phases present:")
            for r in result["identified"]:
                delta = r.get("mean_abs_delta")
                dtxt = f", mean |Δ2θ| {delta:.3f}°" if delta is not None else ""
                lines.append(
                    f"  • {r['phase']}  (score {r['score']:.2f}, "
                    f"{len(r['explains'])} peaks{dtxt})"
                )
        else:
            lines.append("No phase matched above the confidence threshold.")
        if result["unexplained"]:
            lines.append("")
            lines.append(
                f"{len(result['unexplained'])} peak(s) unexplained: "
                + ", ".join(f"{v:.3f}" for v in result["unexplained"])
            )
        lines.append("")
        lines.append(
            "Note: search-match ranks candidates by position; confirm with Rietveld "
            "refinement before reporting a definitive phase."
        )
        QMessageBox.information(self, "Material identification", "\n".join(lines))

    def _clear_all_peaks(self):
        """Remove every peak widget (used before populating auto-detected peaks)."""
        for widget in list(self.peak_widgets):
            self.peaks_layout.removeWidget(widget)
            widget.deleteLater()
        self.peak_widgets = []

    def collect_form_data(self):
        """Collect all form data into a dictionary."""
        # Collect peaks data
        peaks_data = []
        for widget in self.peak_widgets:
            peak_data = widget.get_peak_data()
            if peak_data["name"] and peak_data["miller_index"]:
                peaks_data.append(peak_data)

        auto_peaks = self.auto_peaks_checkbox.isChecked()
        if not peaks_data and not auto_peaks:
            raise ValueError(
                "At least one valid peak must be configured, or enable "
                "'Auto-detect peaks when processing'."
            )

        # Get refs path (None if checkbox is checked or field is empty)
        refs_path = self.refs_path_edit.text().strip()
        if self.no_refs_checkbox.isChecked() or not refs_path:
            refs_path = None

        # Build recipe dictionary
        recipe = {
            "home_dir": self.home_dir_edit.text(),
            "images_path": self.images_path_edit.text(),
            "refs_path": refs_path,
            "sample": self.sample_edit.text(),
            "setting": self.setting_edit.text(),
            "stage": self.stage_edit.text(),
            "control_file": self.control_file_edit.text(),
            "mask_file": self.mask_file_edit.text(),
            "mask_threshold_min": self.mask_threshold_min_spin.value()
            if self.mask_threshold_min_spin.value() > 0
            else None,
            "mask_threshold_max": self.mask_threshold_max_spin.value()
            if self.mask_threshold_max_spin.value() > 0
            else None,
            "mask_sigma": self.mask_sigma_spin.value()
            if self.mask_sigma_spin.value() > 0
            else None,
            "exposure": self.exposure_edit.text(),
            "y_axis_label": self.y_axis_label_edit.text() or None,
            "step": self.step_spin.value(),
            "spacing": self.spacing_spin.value(),
            "frame_start": self.frame_start_spin.value(),
            "frame_end": self.frame_end_spin.value(),
            "az_start": self.az_start_spin.value(),
            "az_end": self.az_end_spin.value(),
            "active_peaks": peaks_data,
            "auto_peaks": auto_peaks,
            "notes": self.notes_edit.toPlainText(),
            # Detector parameters (REQUIRED)
            "detector_params": {
                "pixel_size": [self.pixel_x_spin.value(), self.pixel_y_spin.value()],
                "wavelength": self.wavelength_spin.value(),
                "detector_size": [self.detector_x_spin.value(), self.detector_y_spin.value()],
            },
        }

        # Add calibration configuration if auto-calibrate is enabled
        if self.auto_calibrate_checkbox.isChecked():
            recipe["calibration"] = {
                "auto_calibrate": True,
                "ceria_folder": self.ceria_folder_edit.text(),
                "calibrant": self.calibrant_combo.currentText(),
                "initial_params": {
                    "center": [self.beam_center_x_spin.value(), self.beam_center_y_spin.value()],
                    "pixLimit": 2,
                    "cutoff": 5.0,
                    "DetDepth": 0.03,
                    "calibdmin": 0.5,
                },
            }
        else:
            recipe["calibration"] = {"auto_calibrate": False}

        return recipe

    def save_recipe(self):
        """Save the current recipe to a JSON file."""
        try:
            data = self.collect_form_data()

            # Validate required fields
            required_fields = [
                "home_dir",
                "images_path",
                "sample",
                "setting",
                "stage",
                "control_file",
            ]
            missing_fields = [field for field in required_fields if not data.get(field)]

            if missing_fields:
                QMessageBox.warning(
                    self, "Missing Data", f"Please fill in: {', '.join(missing_fields)}"
                )
                return

            # Fail-fast path validation: verify paths exist before saving
            validation_errors = []

            # Validate images_path exists and is a directory
            images_path = data["images_path"]
            if not os.path.exists(images_path):
                validation_errors.append(f"Images directory does not exist:\n  {images_path}")
            elif not os.path.isdir(images_path):
                validation_errors.append(f"Images path is not a directory:\n  {images_path}")

            # Validate control_file exists
            control_file = data["control_file"]
            if not os.path.exists(control_file):
                validation_errors.append(f"Control file does not exist:\n  {control_file}")

            # Validate mask_file exists
            mask_file = data["mask_file"]
            if not os.path.exists(mask_file):
                validation_errors.append(f"Mask file does not exist:\n  {mask_file}")

            # Validate refs_path if provided (not None)
            refs_path = data.get("refs_path")
            if refs_path and not os.path.exists(refs_path):
                validation_errors.append(f"References directory does not exist:\n  {refs_path}")

            # Validate home_dir exists
            home_dir = data["home_dir"]
            if not os.path.exists(home_dir):
                validation_errors.append(f"Home directory does not exist:\n  {home_dir}")

            if validation_errors:
                reply = QMessageBox.warning(
                    self,
                    "Path Validation Warning",
                    "The following paths could not be found:\n\n"
                    + "\n\n".join(validation_errors)
                    + "\n\nSave anyway? (Select Yes if these paths exist on another system)",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                if reply != QMessageBox.Yes:
                    return

            # Generate filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            peak_names = "_".join([peak["miller_index"] for peak in data["active_peaks"]])
            filename = (
                f"{data['sample']}_{data['setting']}_{data['stage']}_{peak_names}_{timestamp}"
            )
            notes = data.get("notes", "").strip()
            if notes:
                from XRD.utils.path_manager import clean_name_for_filename

                filename += f"_{clean_name_for_filename(notes)}"
            filename += ".json"

            # Save to recipes directory within home_dir (use new path structure)
            from XRD.utils.path_manager import ensure_directory_exists, get_recipes_path

            recipe_dir = get_recipes_path(data["home_dir"])
            ensure_directory_exists(recipe_dir)

            recipe_path = os.path.join(recipe_dir, filename)

            with open(recipe_path, "w") as f:
                json.dump(data, f, indent=4)

            QMessageBox.information(
                self, "Success", f"Recipe saved as:\n{filename}\n\nLocation:\n{recipe_path}"
            )

        except ValueError as e:
            QMessageBox.warning(self, "Error", str(e))
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save recipe:\n{e!s}")

    def load_recipe(self):
        """Load a recipe from a JSON file."""
        # Default to recipes directory in current working directory
        default_dir = "recipes/"
        if hasattr(self, "home_dir_edit") and self.home_dir_edit.text():
            from XRD.utils.path_manager import get_recipes_path

            default_dir = get_recipes_path(self.home_dir_edit.text())

        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load Recipe", default_dir, "JSON Files (*.json)"
        )

        if not file_path:
            return

        try:
            with open(file_path) as f:
                data = json.load(f)

            # Clear existing peaks
            for widget in self.peak_widgets[:]:
                self.remove_peak_force(widget)

            # Load home directory and data paths
            self.home_dir_edit.setText(data.get("home_dir", os.getcwd()))
            self.images_path_edit.setText(data.get("images_path", ""))

            # Load refs path (handle None)
            refs_path = data.get("refs_path", "")
            if refs_path is None or refs_path == "":
                self.refs_path_edit.setText("")
                self.no_refs_checkbox.setChecked(True)
            else:
                self.refs_path_edit.setText(refs_path)
                self.no_refs_checkbox.setChecked(False)

            # Load basic data
            self.sample_edit.setText(data.get("sample", ""))
            self.setting_edit.setText(data.get("setting", "Standard"))
            self.stage_edit.setText(data.get("stage", ""))
            self.control_file_edit.setText(data.get("control_file", ""))
            self.mask_file_edit.setText(data.get("mask_file", ""))
            self.mask_threshold_min_spin.setValue(data.get("mask_threshold_min") or 0)
            self.mask_threshold_max_spin.setValue(data.get("mask_threshold_max") or 0)
            self.mask_sigma_spin.setValue(data.get("mask_sigma") or 0)
            self.exposure_edit.setText(data.get("exposure", ""))
            self.y_axis_label_edit.setText(data.get("y_axis_label", ""))
            self.step_spin.setValue(data.get("step", 1))
            self.spacing_spin.setValue(data.get("spacing", 5))
            self.frame_start_spin.setValue(data.get("frame_start", 0))
            self.frame_end_spin.setValue(data.get("frame_end", -1))
            self.az_start_spin.setValue(data.get("az_start", -110))
            self.az_end_spin.setValue(data.get("az_end", 110))
            self.notes_edit.setPlainText(data.get("notes", ""))

            # Load detector parameters
            detector_params = data.get("detector_params", {})
            pixel_size = detector_params.get("pixel_size", [172.0, 172.0])
            detector_size = detector_params.get("detector_size", [1475, 1679])
            self.pixel_x_spin.setValue(pixel_size[0])
            self.pixel_y_spin.setValue(pixel_size[1])
            self.wavelength_spin.setValue(detector_params.get("wavelength", 0.240))
            self.detector_x_spin.setValue(detector_size[0])
            self.detector_y_spin.setValue(detector_size[1])

            # Load calibration configuration
            calibration_config = data.get("calibration", {})
            auto_calibrate = calibration_config.get("auto_calibrate", False)
            self.auto_calibrate_checkbox.setChecked(auto_calibrate)
            if auto_calibrate:
                self.ceria_folder_edit.setText(calibration_config.get("ceria_folder", ""))
                self.calibrant_combo.setCurrentText(calibration_config.get("calibrant", "CeO2"))
                initial_params = calibration_config.get("initial_params", {})
                center = initial_params.get(
                    "center", [detector_size[0] / 2.0, detector_size[1] / 2.0]
                )
                self.beam_center_x_spin.setValue(center[0])
                self.beam_center_y_spin.setValue(center[1])

            # Load automatic-detection toggle (before peaks so the enabled-state is right)
            self.auto_peaks_checkbox.setChecked(bool(data.get("auto_peaks", False)))

            # Load peaks
            for peak_data in data.get("active_peaks", []):
                self.add_peak(peak_data)

            QMessageBox.information(self, "Success", "Recipe loaded successfully.")

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load recipe:\n{e!s}")

    def remove_peak_force(self, peak_widget):
        """Force remove a peak widget without validation."""
        if peak_widget in self.peak_widgets:
            self.peak_widgets.remove(peak_widget)
            self.peaks_layout.removeWidget(peak_widget)
            peak_widget.deleteLater()

    def clear_form(self):
        """Clear the form and reset to defaults."""
        # Clear existing peaks
        for widget in self.peak_widgets[:]:
            self.remove_peak_force(widget)

        # Reset to defaults
        self.load_defaults()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")  # Modern look

    window = RecipeBuilder()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
