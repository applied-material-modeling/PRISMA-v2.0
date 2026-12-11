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
XRD Data Analyzer
=================
Clean, focused GUI for analyzing and visualizing processed XRD data.
Replaces the old complex visualization interfaces with a streamlined approach.

Features:
- Load and browse Zarr datasets
- Create heatmaps and plots
- Export CSV data
- Compare multiple datasets
- Simple, intuitive interface

Author(s): William Gonzalez, Adrian Guzman, Luke Davenport, Cinta Lorenzo-Martin
"""

import contextlib
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from PySide6 import QtCore, QtGui
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

with contextlib.suppress(ImportError):
    pass

# Import data processing components
from contextlib import contextmanager

from XRD.core.data_structures import is_time_based, stage_from_string
from XRD.core.gsas_processing import XRDDataset
from XRD.core.logging_config import get_logger
from XRD.gui.theme_manager import ThemeManager
from XRD.gui.widgets import (
    BulkLoadProgressDialog,
    BulkLoadWorker,
    DatasetListWidget,
    HeatmapTab,
    PlotCanvas,
    ScatterplotTab,
)

logger = get_logger(__name__)


@contextmanager
def busy_cursor(status_msg=None, status_bar=None):
    """Show wait cursor and optional status bar message during blocking work."""
    QApplication.setOverrideCursor(Qt.WaitCursor)
    if status_bar and status_msg:
        status_bar.showMessage(status_msg)
    QApplication.processEvents()
    try:
        yield
    finally:
        QApplication.restoreOverrideCursor()
        if status_bar:
            status_bar.showMessage("Ready", 3000)


class SettingsManager:
    """Manages persistent application settings using JSON storage."""

    def __init__(self, app_name="XRDAnalyzer"):
        self.app_name = app_name
        self.settings_file = self.get_settings_path()
        self.default_settings = self.get_default_settings()

    def get_settings_path(self):
        """Get the path to the settings file."""
        # Use the same directory as the script for simplicity
        script_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(script_dir, f"{self.app_name}_settings.json")

    def get_default_settings(self):
        """Return the default settings structure."""
        return {
            "version": "3.0",
            "window": {"size": [1400, 900], "position": [100, 100]},
            "analysis_defaults": {
                "measurement": "strain",
                "delta_enabled": False,
                "abs_enabled": False,
                "pct_enabled": False,
                "graphing_mode": "heatmap",
                "colormap": "icefire",
                "vmin": -0.005,
                "vmax": 0.005,
                "auto_scale": True,
                "show_frame_ticks": False,
                "range_type": "full",
                "start_time": 0.0,
                "end_time": 1000.0,
                "start_frame": 0,
                "end_frame": 999999,
            },
            "batch_analysis": {
                "frame_start": 150,
                "frame_end": 160,
                "azimuth_ranges": [
                    {"name": "Near Loading", "lower": -5, "upper": 5},
                    {"name": "Transverse 1", "lower": 85, "upper": 95},
                    {"name": "Opposite Loading", "lower": 175, "upper": 185},
                    {"name": "Transverse 2", "lower": -95, "upper": -85},
                ],
            },
            "paths": {"last_zarr_folder": ""},
            "ui_preferences": {"gallery_view_mode": "grid"},
        }

    def load_settings(self):
        """Load settings from file, return defaults if file doesn't exist or is corrupted."""
        try:
            if os.path.exists(self.settings_file):
                with open(self.settings_file) as f:
                    settings = json.load(f)
                    # Merge with defaults to handle missing keys
                    return self.merge_with_defaults(settings)
            else:
                logger.warning("Settings file not found, using defaults: %s", self.settings_file)
                return self.default_settings.copy()
        except (OSError, json.JSONDecodeError) as e:
            logger.error("Error loading settings, using defaults: %s", e)
            return self.default_settings.copy()

    def save_settings(self, settings):
        """Save settings to file."""
        try:
            # Create backup of existing settings
            if os.path.exists(self.settings_file):
                backup_file = self.settings_file + ".backup"
                import shutil

                shutil.copy2(self.settings_file, backup_file)

            with open(self.settings_file, "w") as f:
                json.dump(settings, f, indent=2)
            return True
        except OSError as e:
            logger.error("Error saving settings: %s", e)
            return False

    def merge_with_defaults(self, settings):
        """Merge loaded settings with defaults to handle missing keys."""

        def deep_merge(default, loaded):
            result = default.copy()
            for key, value in loaded.items():
                if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                    result[key] = deep_merge(result[key], value)
                else:
                    result[key] = value
            return result

        return deep_merge(self.default_settings, settings)

    def reset_to_defaults(self):
        """Reset settings to factory defaults."""
        return self.default_settings.copy()


class AspectRatioWidget(QWidget):
    """Container that forces Fixed width on child to maintain aspect ratio, allowing perfect centering."""

    def __init__(self, widget, parent=None):
        super().__init__(parent)
        self.widget = widget

        # Use VBox with AlignCenter - works perfectly if child has Fixed size
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setAlignment(Qt.AlignCenter)
        layout.addWidget(widget)

        # We expand to fill the void, but we constrain the child
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def resizeEvent(self, event):
        """Force child widget to a fixed size that maintains aspect ratio."""
        super().resizeEvent(event)

        # Available space
        h = event.size().height()
        w = event.size().width()

        if h <= 0:
            return

        # Target Aspect Ratio (e.g. 4:3 or Width/Height)
        # Check if figure exists to get true aspect
        aspect = 1.33  # Default 4:3
        if hasattr(self.widget, "figure"):
            fw, fh = self.widget.figure.get_size_inches()
            if fh > 0:
                aspect = fw / fh

        # Calculate target dimensions
        # Try to fit by height first (fill vertical)
        target_h = int(h * 0.96)  # 96% height to leave small gap
        target_w = int(target_h * aspect)

        # If too wide, fit by width
        if target_w > w:
            target_w = int(w * 0.96)
            target_h = int(target_w / aspect)

        # Apply Fixed size to the child widget
        self.widget.setFixedSize(target_w, target_h)

        # Force matplotlib resize
        if hasattr(self.widget, "figure"):
            dpi = self.widget.figure.dpi
            self.widget.figure.set_size_inches(target_w / dpi, target_h / dpi)


class DataAnalyzer(QMainWindow):
    def __init__(self, workspace_path=None):
        super().__init__()
        self.setWindowTitle("XRD Data Analyzer v3.0 - Enhanced Multi-Analysis")

        # Store workspace path
        self.workspace_path = workspace_path

        # Initialize settings manager
        self.settings_manager = SettingsManager()
        self.current_settings = self.settings_manager.load_settings()

        # Override last_zarr_folder with workspace if provided
        if workspace_path:
            self.current_settings["paths"]["last_zarr_folder"] = workspace_path

        # Apply window settings
        window_settings = self.current_settings["window"]
        self.setGeometry(
            window_settings["position"][0],
            window_settings["position"][1],
            window_settings["size"][0],
            window_settings["size"][1],
        )

        # Initialize variables
        self.current_dataset = None
        self.analysis_counter = 1
        self.images_gallery = []  # Store generated images
        self.gallery_view_mode = self.current_settings["ui_preferences"]["gallery_view_mode"]

        # Auto-save timer to debounce settings saves
        self.settings_save_timer = QtCore.QTimer()
        self.settings_save_timer.setSingleShot(True)
        self.settings_save_timer.timeout.connect(self.save_current_settings)

        try:
            self.setup_ui()
            # NOTE: Theme is now applied globally in main_launcher.py
            # No need to load stylesheet here - it cascades from QApplication
        except Exception as e:
            import traceback

            error_msg = f"CRITICAL ERROR in UI Setup: {e!s}\n\n{traceback.format_exc()}"
            logger.error(error_msg)
            QMessageBox.critical(self, "Startup Error", f"Failed to initialize UI:\n{e}")

    # load_stylesheet method deprecated - theme applied at QApplication level

    def apply_gallery_style(self, theme):
        """Apply theme-specific stylesheet to gallery list and labels."""
        if theme == "light":
            accent = "#1890ff"
            bg_sel = "#e6f7ff"
            text = "#333333"
            scroll_bg = "#f0f0f0"
            scroll_border = "#e0e0e0"
            header_color = "#003366"  # Navy Blue for visibility
        else:
            accent = "#40a9ff"
            bg_sel = "#333333"
            text = "#cccccc"
            scroll_bg = "#1e1e1e"
            scroll_border = "#3d3d3d"
            header_color = "#40a9ff"  # Bright Blue for Dark Mode

        # Update labels
        if hasattr(self, "hist_label"):
            self.hist_label.setStyleSheet(
                f"color: {header_color}; font-weight: bold; font-size: 14px;"
            )

        if hasattr(self, "selection_average_label"):
            self.selection_average_label.setStyleSheet(f"color: {header_color}; font-weight: bold;")

        self.gallery_list.setStyleSheet(
            f"""
            QListWidget {{ background-color: transparent; border: none; }}
            QListWidget::item {{ color: {text}; font-size: 10px; }}
            QListWidget::item:selected {{ background-color: {bg_sel}; border-radius: 4px; border: 1px solid {accent}; }}

            QScrollBar:horizontal {{
                background: {scroll_bg};
                height: 14px;
                margin: 0px;
                border: 1px solid {scroll_border};
                border-radius: 7px;
            }}
            QScrollBar::handle:horizontal {{
                background: #808080;
                min-width: 30px;
                border-radius: 5px;
                margin: 2px;
            }}
            QScrollBar::handle:horizontal:hover {{
                background: #a0a0a0;
            }}
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
                width: 0px;
                background: none;
            }}
            QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
                background: none;
            }}
        """
        )

        # Force plot regeneration to update axis text colors
        # Only if dataset loaded
        if self.current_dataset:
            try:
                self.generate_current_tab_plot(theme)
            except Exception as e:
                logger.error("Theme switch plot regen failed: %s", e)

    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # Create Menu Bar
        # Create toolbar
        toolbar = self.addToolBar("Main")
        toolbar.setMovable(False)

        # Add global restore defaults button
        restore_defaults_action = toolbar.addAction("🔄 Restore Defaults")
        restore_defaults_action.setToolTip("Reset all settings to factory defaults")
        restore_defaults_action.triggered.connect(self.restore_all_defaults)

        toolbar.addSeparator()

        # Main Layout using QSplitter for 3 functional columns
        # Main Layout using QSplitter for 3 functional columns
        # Set minimum window width to prevent layout collapse
        self.setMinimumWidth(1280)

        main_layout = QHBoxLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)

        # Use HBoxLayout instead of Splitter to permanently LOCK column widths
        self.main_layout_container = QHBoxLayout()
        self.main_layout_container.setContentsMargins(0, 0, 0, 0)
        self.main_layout_container.setSpacing(0)

        # We will add widgets to this layout instead of splitter

        # =================================================
        # COLUMN 1: Data Selection & Global Controls (Left)
        # =================================================
        col1_widget = QWidget()
        col1_layout = QVBoxLayout(col1_widget)
        col1_layout.setContentsMargins(10, 10, 10, 10)  # Standardized margins

        # 1. Dataset Loading
        dataset_group = QGroupBox("1. Select Data")
        dataset_layout = QVBoxLayout()
        dataset_layout.setSpacing(8)

        load_btn = QPushButton("Load Zarr Dataset")
        load_btn.clicked.connect(self.load_dataset)
        browse_btn = QPushButton("Browse Folder")
        browse_btn.clicked.connect(self.browse_zarr_folder)

        self.dataset_list = DatasetListWidget()
        self.dataset_list.itemSelectionChanged.connect(self.on_dataset_selection_changed)

        clear_btn = QPushButton("Clear All")
        clear_btn.setObjectName("secondaryButton")
        clear_btn.clicked.connect(self.clear_datasets)

        dataset_layout.addWidget(load_btn)
        dataset_layout.addWidget(browse_btn)
        dataset_layout.addWidget(self.dataset_list)
        dataset_layout.addWidget(clear_btn)
        dataset_group.setLayout(dataset_layout)

        # 3. Batch Analysis group
        batch_group = QGroupBox("Batch Analysis")
        batch_layout = QFormLayout()
        batch_layout.setFieldGrowthPolicy(QFormLayout.FieldsStayAtSizeHint)

        self.batch_start_frame_spin = QDoubleSpinBox()
        self.batch_start_frame_spin.setRange(0, 999999)
        self.batch_start_frame_spin.setDecimals(2)
        self.batch_start_frame_spin.setSuffix(" min")
        self.batch_start_frame_spin.setValue(0.0)
        self.batch_start_frame_spin.setMaximumWidth(110)

        self.batch_end_frame_spin = QDoubleSpinBox()
        self.batch_end_frame_spin.setRange(0, 999999)
        self.batch_end_frame_spin.setDecimals(2)
        self.batch_end_frame_spin.setSuffix(" min")
        self.batch_end_frame_spin.setValue(1.0)
        self.batch_end_frame_spin.setMaximumWidth(110)

        # Azimuth ranges
        # Azimuth ranges
        ranges_btn_layout = QHBoxLayout()
        # Evenly spread buttons
        self.add_range_btn = QPushButton("+")
        self.add_range_btn.setMaximumWidth(30)
        self.add_range_btn.clicked.connect(self.add_azimuth_range)

        self.delete_range_btn = QPushButton("-")
        self.delete_range_btn.setMaximumWidth(30)
        self.delete_range_btn.clicked.connect(self.delete_azimuth_range)

        self.edit_range_btn = QPushButton("Edit")
        self.edit_range_btn.clicked.connect(self.edit_azimuth_range)

        self.reset_ranges_btn = QPushButton("Reset")
        self.reset_ranges_btn.clicked.connect(self.reset_default_ranges)

        # Add stretches to evenly space if desired, or let them fill
        ranges_btn_layout.addWidget(self.add_range_btn)
        ranges_btn_layout.addWidget(self.delete_range_btn)
        ranges_btn_layout.addWidget(self.edit_range_btn)
        ranges_btn_layout.addWidget(self.reset_ranges_btn)

        self.azimuth_ranges_list = QListWidget()
        self.azimuth_ranges_list.setMaximumHeight(150)  # Taller as requested
        self.azimuth_ranges_list.setStyleSheet("font-size: 11px;")

        self.azimuth_range_data = self.current_settings["batch_analysis"]["azimuth_ranges"].copy()
        self.update_ranges_display()

        self.run_batch_btn = QPushButton("Run Batch")
        self.run_batch_btn.clicked.connect(self.run_batch_analysis)

        self.batch_progress = QProgressBar()
        self.batch_progress.setVisible(False)
        self.batch_results_label = QLabel("Results: --")

        # Compact batch range layout: "Label: [start] to [end]"
        batch_range_layout = QHBoxLayout()
        self.batch_y_label = QLabel("Time:")
        batch_to_label = QLabel("to")
        batch_to_label.setAlignment(Qt.AlignCenter)
        batch_range_layout.addWidget(self.batch_y_label)
        batch_range_layout.addWidget(self.batch_start_frame_spin)
        batch_range_layout.addWidget(batch_to_label)
        batch_range_layout.addWidget(self.batch_end_frame_spin)

        batch_layout.addRow(batch_range_layout)
        # batch_layout.addRow("End:", self.batch_end_frame_spin) -> Removed/Merged
        batch_layout.addRow("Ranges:", ranges_btn_layout)
        batch_layout.addRow(self.azimuth_ranges_list)
        batch_layout.addRow(self.run_batch_btn)
        batch_layout.addRow(self.batch_progress)
        batch_layout.addRow(self.batch_results_label)
        batch_group.setLayout(batch_layout)

        col1_layout.addWidget(dataset_group)

        # Y-Axis mode toggle (affects batch + selection analysis + plot)
        self.use_frame_numbers_check = QCheckBox("Use Frame Numbers (Y-Axis)")
        self.use_frame_numbers_check.setChecked(False)
        self.use_frame_numbers_check.setToolTip(
            "When checked, Y-axis uses frame numbers.\n"
            "When unchecked, uses time (min) for in-situ or depth for ex-situ."
        )
        self.use_frame_numbers_check.toggled.connect(self.on_frame_mode_changed)
        col1_layout.addWidget(self.use_frame_numbers_check)

        col1_layout.addWidget(batch_group)

        # 4. Selection Analysis (Global)
        selection_group = QGroupBox("Selection Analysis")
        selection_layout = QGridLayout()
        selection_layout.setContentsMargins(5, 10, 5, 10)
        selection_layout.setSpacing(8)

        self.selection_start_frame_spin = QDoubleSpinBox()
        self.selection_start_frame_spin.setRange(0, 999999)
        self.selection_start_frame_spin.setDecimals(2)
        self.selection_start_frame_spin.setSuffix(" min")
        self.selection_start_frame_spin.setValue(0.0)
        self.selection_start_frame_spin.setToolTip("Start (Y-axis value: time or depth)")

        self.selection_end_frame_spin = QDoubleSpinBox()
        self.selection_end_frame_spin.setRange(0, 999999)
        self.selection_end_frame_spin.setDecimals(2)
        self.selection_end_frame_spin.setSuffix(" min")
        self.selection_end_frame_spin.setValue(1.0)
        self.selection_end_frame_spin.setToolTip("End (Y-axis value: time or depth)")

        self.selection_start_azimuth_spin = QDoubleSpinBox()
        self.selection_start_azimuth_spin.setRange(-360.0, 360.0)
        self.selection_start_azimuth_spin.setValue(-5.0)
        self.selection_start_azimuth_spin.setToolTip("Start Azimuth")

        self.selection_end_azimuth_spin = QDoubleSpinBox()
        self.selection_end_azimuth_spin.setRange(-360.0, 360.0)
        self.selection_end_azimuth_spin.setValue(5.0)
        self.selection_end_azimuth_spin.setToolTip("End Azimuth")

        self.calculate_average_btn = QPushButton("Calculate")
        self.calculate_average_btn.clicked.connect(self.calculate_selection_average)

        self.selection_average_label = QLabel("Avg: --")
        # Style set by apply_theme_overrides

        selection_layout.setSpacing(5)

        # Using Grid Layout for perfect alignment
        # Col 0: Label, Col 1: Start, Col 2: "to", Col 3: End

        # Row 0: Time/Frame range (matching plot y-axis)
        self.selection_y_label = QLabel("Time:")
        selection_layout.addWidget(self.selection_y_label, 0, 0, Qt.AlignVCenter)
        selection_layout.addWidget(self.selection_start_frame_spin, 0, 1, Qt.AlignVCenter)
        # Center "to" label
        lbl_to_1 = QLabel("to")
        lbl_to_1.setAlignment(Qt.AlignCenter)
        selection_layout.addWidget(lbl_to_1, 0, 2, Qt.AlignVCenter)
        selection_layout.addWidget(self.selection_end_frame_spin, 0, 3, Qt.AlignVCenter)

        # Row 1: Azimuth
        selection_layout.addWidget(QLabel("Azimuth:"), 1, 0, Qt.AlignVCenter)
        selection_layout.addWidget(self.selection_start_azimuth_spin, 1, 1, Qt.AlignVCenter)
        # Center "to" label
        lbl_to_2 = QLabel("to")
        lbl_to_2.setAlignment(Qt.AlignCenter)
        selection_layout.addWidget(lbl_to_2, 1, 2, Qt.AlignVCenter)
        selection_layout.addWidget(self.selection_end_azimuth_spin, 1, 3, Qt.AlignVCenter)

        # Set column stretches so inputs take space, labels stay compact
        selection_layout.setColumnStretch(0, 0)  # Label
        selection_layout.setColumnStretch(1, 1)  # Input
        selection_layout.setColumnStretch(2, 0)  # "to"
        selection_layout.setColumnStretch(3, 1)  # Input

        # Add buttons below
        selection_layout.addWidget(self.calculate_average_btn, 2, 0, 1, 2)
        selection_layout.addWidget(self.selection_average_label, 2, 2, 1, 2)

        selection_group.setLayout(selection_layout)
        col1_layout.addWidget(selection_group)

        col1_layout.addStretch()

        # =================================================
        # COLUMN 2: Analysis Parameters (Center)
        # =================================================
        # =================================================
        # COLUMN 2: Analysis Parameters (Center)
        # =================================================
        col2_widget = QWidget()
        col2_widget.setMinimumWidth(250)
        col2_layout = QVBoxLayout(col2_widget)
        col2_layout.setContentsMargins(10, 10, 10, 10)  # Standardized margins

        # Controls for params
        self.analysis_name_input = QLineEdit("Analysis")
        self.analysis_name_input.setPlaceholderText("Name")
        self.analysis_name_input.setToolTip("Name for saved files/plots")

        self.save_params_btn = QPushButton("Save Params")
        self.save_params_btn.clicked.connect(self.save_analysis_params)
        self.save_params_btn.setToolTip("Save current parameters to file")

        self.load_params_btn = QPushButton("Load Params")
        self.load_params_btn.clicked.connect(self.load_analysis_params)
        self.load_params_btn.setToolTip("Load parameters from file/image")

        # Name on its own row; the two buttons share the row below so none of
        # the three widgets get squeezed and clipped in the narrow column.
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Name:"))
        name_row.addWidget(self.analysis_name_input)

        params_btn_row = QHBoxLayout()
        params_btn_row.addWidget(self.save_params_btn)
        params_btn_row.addWidget(self.load_params_btn)

        params_group = QGroupBox("2. Analysis Parameters")
        params_layout = QVBoxLayout()
        params_layout.addLayout(name_row)
        params_layout.addLayout(params_btn_row)

        # Single Analysis Panel
        # Tabbed Analysis Panel
        self.analysis_tabs = QTabWidget()
        self.analysis_tabs.setStyleSheet("QTabWidget::pane { border: 0; }")

        # Heatmap Tab
        self.heatmap_tab = HeatmapTab("Heatmap", self.current_dataset)
        self.heatmap_tab.plotRequested.connect(self.on_plot_requested)
        self.heatmap_tab.selectionBoxRequested.connect(self.draw_selection_on_current_plot)
        self.analysis_tabs.addTab(self.heatmap_tab, "Heatmap")

        # Scatterplot Tab
        self.scatterplot_tab = ScatterplotTab("Scatterplot", self.current_dataset)
        self.scatterplot_tab.plotRequested.connect(self.on_plot_requested)
        self.scatterplot_tab.selectionBoxRequested.connect(self.draw_selection_on_current_plot)
        self.analysis_tabs.addTab(self.scatterplot_tab, "Scatterplot")

        self.analysis_tabs.currentChanged.connect(self._on_analysis_tab_changed)
        self._prev_analysis_tab = self.heatmap_tab

        params_layout.addWidget(self.analysis_tabs)
        params_group.setLayout(params_layout)

        col2_layout.addWidget(params_group)

        # =================================================
        # COLUMN 3: Visualization & Gallery (Right)
        # =================================================
        col3_widget = QWidget()
        col3_layout = QVBoxLayout(col3_widget)
        col3_layout.setContentsMargins(10, 10, 10, 10)  # Standardized margins

        # Plot Area
        plot_group = QGroupBox("3. Visualization")
        plot_layout = QVBoxLayout()

        self.info_label = QLabel("Analysis Preview")
        self.info_label.setAlignment(Qt.AlignCenter)
        self.info_label.setMaximumHeight(20)

        self.plot_canvas = PlotCanvas()

        # Wrap plot canvas in aspect ratio container for proper centering and scaling
        self.plot_container = AspectRatioWidget(self.plot_canvas)
        self.plot_container.setSizePolicy(
            QSizePolicy.Expanding,  # Can grow/shrink horizontally
            QSizePolicy.Expanding,  # Can grow/shrink vertically
        )

        # Plot toolbar (with title input moved here)
        plot_toolbar = QHBoxLayout()

        # Update Preview (Left side, Green)
        update_preview_btn = QPushButton("Preview")
        update_preview_btn.clicked.connect(self.generate_current_tab_plot)
        update_preview_btn.setToolTip("Update plot with current parameters")
        update_preview_btn.setStyleSheet(
            """
            QPushButton {
                background-color: #28a745;
                color: white;
                font-weight: bold;
                border: 1px solid #1e7e34;
                border-radius: 4px;
                padding: 6px 12px;
            }
            QPushButton:hover { background-color: #218838; }
            QPushButton:pressed { background-color: #1e7e34; }
        """
        )

        # Add Update Preview on the left
        plot_toolbar.addWidget(update_preview_btn)
        plot_toolbar.addStretch()

        # Add Figure Title input (right side, before Save Image)
        plot_toolbar.addWidget(QLabel("Title:"))
        self.figure_title_input = QLineEdit()
        self.figure_title_input.setPlaceholderText("Figure title")
        self.figure_title_input.setToolTip("Edit the figure title shown on the plot")
        self.figure_title_input.setMaximumWidth(200)
        self._auto_generated_title = ""
        plot_toolbar.addWidget(self.figure_title_input)

        # Save and Export buttons (right side)
        save_plot_btn = QPushButton("Save Image")
        save_plot_btn.clicked.connect(self.save_plot)

        self.export_csv_btn = QPushButton("Export CSV")
        self.export_csv_btn.clicked.connect(self.export_csv)

        plot_toolbar.addWidget(save_plot_btn)
        plot_toolbar.addWidget(self.export_csv_btn)

        plot_layout.addWidget(self.info_label)
        plot_layout.addWidget(self.plot_container, 1)  # Stretch factor 1 to fill vertical space
        plot_layout.addLayout(plot_toolbar)
        plot_group.setLayout(plot_layout)

        # Gallery Strip (Carousel)
        # Gallery Strip (Carousel)
        gallery_container = QWidget()
        gallery_container.setMaximumHeight(210)

        gallery_layout = QVBoxLayout()
        gallery_layout.setContentsMargins(0, 5, 0, 0)
        gallery_layout.setSpacing(2)

        # Header Row (Outside the box)
        header_row = QHBoxLayout()
        header_row.setContentsMargins(5, 0, 20, 0)  # Increased right margin significantly

        self.hist_label = QLabel("Observation History")
        # Style set by apply_theme_overrides
        header_row.addWidget(self.hist_label)

        header_row.addStretch()

        clear_gallery_btn = QPushButton("Clear")
        clear_gallery_btn.setCursor(Qt.PointingHandCursor)
        clear_gallery_btn.clicked.connect(self.clear_gallery)
        # Removed maximumHeight to prevents vertical clipping
        clear_gallery_btn.setMinimumWidth(60)
        header_row.addWidget(clear_gallery_btn)

        gallery_layout.addLayout(header_row)

        # The Box (Frame containing the list)
        gallery_frame = QFrame()
        gallery_frame.setStyleSheet(
            """
            QFrame {
                border: 1px solid #3d3d3d;
                border-radius: 6px;
                background-color: transparent;
            }
        """
        )
        frame_layout = QVBoxLayout(gallery_frame)
        # Add top margin to push items down (centering vertically)
        frame_layout.setContentsMargins(1, 8, 1, 1)

        # Gallery List
        self.gallery_list = QListWidget()
        self.gallery_list.setViewMode(QListWidget.IconMode)
        self.gallery_list.setFlow(QListWidget.LeftToRight)
        self.gallery_list.setWrapping(False)
        self.gallery_list.setResizeMode(QListWidget.Adjust)
        self.gallery_list.setSpacing(5)
        self.gallery_list.setGridSize(
            QtCore.QSize(140, 150)
        )  # Slight height reduction to balance margins
        self.gallery_list.setMovement(QListWidget.Static)
        self.gallery_list.setSelectionMode(QListWidget.SingleSelection)
        self.gallery_list.setIconSize(QtCore.QSize(110, 80))
        self.gallery_list.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.gallery_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.gallery_list.itemClicked.connect(self.on_gallery_item_clicked)

        # Style with explicit ScrollBar support
        self.gallery_list.setStyleSheet(
            """
            QListWidget { background-color: transparent; border: none; }
            QListWidget::item { color: #ccc; font-size: 10px; }
            QListWidget::item:selected { background-color: #333333; border-radius: 4px; border: 1px solid #40a9ff; }

            /* Horizontal Scrollbar (Match styles.qss) */
            QScrollBar:horizontal {
                background: #1e1e1e;
                height: 12px;
                margin: 0px;
                border: 1px solid #3d3d3d;
                border-radius: 6px;
            }
            QScrollBar::handle:horizontal {
                background: #555555;
                min-width: 20px;
                border-radius: 6px;
                margin: 2px;
            }
            QScrollBar::handle:horizontal:hover {
                background: #777777;
            }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
                width: 0px;
            }
        """
        )

        frame_layout.addWidget(self.gallery_list)
        gallery_layout.addWidget(gallery_frame)

        gallery_container.setLayout(gallery_layout)

        col3_layout.addWidget(plot_group, stretch=3)
        col3_layout.addWidget(gallery_container, stretch=1)

        # Apply initial theme to gallery and canvas
        current_theme = self.current_settings.get("theme", "system")
        # Resolve system theme if needed for local overrides
        if current_theme == "system":
            current_theme = ThemeManager.get_system_theme_preference()

        self.apply_gallery_style(current_theme)
        self.plot_canvas.set_theme(current_theme)

        # Add to Main HBoxLayout
        # Col 1: Fixed
        col1_widget.setFixedWidth(300)
        self.main_layout_container.addWidget(col1_widget)

        # Col 2: Fixed
        col2_widget.setFixedWidth(420)
        self.main_layout_container.addWidget(col2_widget)

        # Col 3: Expanding
        self.main_layout_container.addWidget(col3_widget, 1)  # Stretch 1

        main_layout.addLayout(self.main_layout_container)
        central_widget.setLayout(main_layout)

        # Create initial analysis tab - REMOVED for Single Panel
        # self.add_analysis_tab()

        # Apply saved settings to UI and connect auto-save signals
        self.apply_settings_to_ui()
        self.connect_ui_signals_for_auto_save()

        # Update UI state
        self.update_ui_state()

    def close_analysis_tab(self, index=None):
        """Close the analysis tab at the given index (or current tab if None)."""
        if self.analysis_tabs.count() <= 1:
            return

        if index is None:
            index = self.analysis_tabs.currentIndex()

        self.analysis_tabs.removeTab(index)

    def _on_analysis_tab_changed(self, index):
        """Sync shared settings (measurement, frame range, azimuths) when switching tabs."""
        new_tab = self.analysis_tabs.widget(index)
        prev = self._prev_analysis_tab
        if prev and new_tab and prev is not new_tab:
            # Grab shared params from the previous tab
            params = prev.get_common_params()
            # Also sync azimuth range (both tabs have these)
            if hasattr(prev, "azimuth_start_spin"):
                params["azimuth_start"] = prev.azimuth_start_spin.value()
                params["azimuth_end"] = prev.azimuth_end_spin.value()
            # Also sync peak selection
            if hasattr(prev, "peak_combo"):
                params["peak_idx_raw"] = prev.peak_combo.currentIndex()
            new_tab.apply_common_params(params)
            new_tab.apply_params(params)
            # Sync peak combo by index (apply_common_params uses currentData which may differ)
            if "peak_idx_raw" in params and hasattr(new_tab, "peak_combo"):
                new_tab.peak_combo.setCurrentIndex(params["peak_idx_raw"])
        self._prev_analysis_tab = new_tab

    def on_plot_requested(self, params, tab_name):
        """Handle plot request from analysis tab."""
        # Override show_frame_ticks from global checkbox
        params["show_frame_ticks"] = self.use_frame_numbers_check.isChecked()

        if params.get("plot_type") == "Scatterplot":
            self.plot_scatterplot(params, mode="generate")
        else:
            self.plot_heatmap(params, mode="generate")

        # Redraw selection box if one was active
        if hasattr(self, "_last_selection") and self._last_selection:
            fs, fe, azs, aze = self._last_selection
            self.draw_selection_on_current_plot(fs, fe, azs, aze)

    def generate_current_tab_plot(self, theme=None):
        """Generate plot from the analysis panel."""
        # Handle signal argument (False) or None
        if theme is None or not isinstance(theme, str) or theme not in ["light", "dark"]:
            # Resolve current theme from settings
            theme = self.current_settings.get("theme", "system")
            if theme == "system":
                theme = ThemeManager.get_system_theme_preference()

        # Determine active tab
        if hasattr(self, "analysis_tabs"):
            current_tab = self.analysis_tabs.currentWidget()
        elif hasattr(self, "analysis_panel"):  # Legacy fallback
            current_tab = self.analysis_panel
        else:
            return

        if current_tab:
            # Update batch frame defaults if this is a frame-ranged plot
            self.update_batch_frame_defaults_from_current_tab()

            # Generate the plot directly to allow theme passing
            params = current_tab.get_params()
            if params:
                params["theme"] = theme
                # Route based on plot type
                if "tab_name" not in params:
                    params["tab_name"] = getattr(current_tab, "tab_name", "Analysis")
                self.on_plot_requested(params, params["tab_name"])

                # Capture for gallery (always capture now, store theme info if needed)
                # Ensure we capture what the user SEES
                self.capture_plot_to_gallery(current_tab)

    def update_batch_frame_defaults_from_current_tab(self):
        """Update batch analysis frame ranges based on current tab's frame range settings."""
        if hasattr(self, "analysis_panel"):
            params = self.analysis_panel.get_params()
            if params.get("range_type") == "frame":
                if params.get("start_frame") is not None:
                    self.batch_start_frame_spin.setValue(int(params["start_frame"]))
                if params.get("end_frame") is not None:
                    self.batch_end_frame_spin.setValue(int(params["end_frame"]))

    def update_ui_state(self):
        """Update UI elements based on current state."""
        has_dataset = self.current_dataset is not None

        # Update analysis panel
        if hasattr(self, "analysis_panel") and has_dataset:
            self.analysis_panel.update_for_dataset(self.current_dataset)

        # Update info label
        if has_dataset:
            # Concise single-line info
            info_text = f"{self.current_dataset.params.sample} | {self.current_dataset.params.stage.name} | Shape: {self.current_dataset.data.shape}"
            self.info_label.setText(info_text)
            self.info_label.setToolTip(
                f"Active Peaks: {len(getattr(self.current_dataset.params, 'active_peaks', []))}"
            )
        else:
            self.info_label.setText("Load a dataset to begin analysis")

    def _get_y_axis_info(self):
        """Return (is_time, ylabel) from y_axis_label or stage fallback."""
        if self.current_dataset is None:
            return True, "Time (min)"
        label = getattr(self.current_dataset.params, "y_axis_label", None)
        if label:
            return is_time_based(self.current_dataset.params), label
        # Fallback: stage-based default label
        is_time = is_time_based(self.current_dataset.params)
        return is_time, "Time (min)" if is_time else "Depth (μm)"

    def on_frame_mode_changed(self, use_frames):
        """Update all Y-axis controls when frame mode toggles."""
        if use_frames:
            decimals = 0
            suffix = ""
            self.batch_y_label.setText("Frame:")
            self.selection_y_label.setText("Frame:")
        else:
            decimals = 2
            _, ylabel = self._get_y_axis_info()
            short_label = ylabel.split("(")[0].strip() + ":"
            suffix = ""
            self.batch_y_label.setText(short_label)
            self.selection_y_label.setText(short_label)

        for spin in [
            self.batch_start_frame_spin,
            self.batch_end_frame_spin,
            self.selection_start_frame_spin,
            self.selection_end_frame_spin,
        ]:
            spin.setDecimals(decimals)
            spin.setSuffix(suffix)

    def apply_settings_to_ui(self):
        """Apply loaded settings to all UI controls."""
        try:
            # Apply analysis defaults to analysis panel
            if hasattr(self, "analysis_panel"):
                self.apply_settings_to_analysis_tab(self.analysis_panel)
        except Exception as e:
            logger.error("Error applying settings to UI: %s", e)

    def apply_settings_to_analysis_tab(self, tab):
        """Apply settings to a specific analysis tab."""
        try:
            defaults = self.current_settings["analysis_defaults"]

            # Set colormap
            if hasattr(tab, "colormap_combo"):
                index = tab.colormap_combo.findText(defaults["colormap"])
                if index >= 0:
                    tab.colormap_combo.setCurrentIndex(index)

            # Set scale values
            if hasattr(tab, "vmin_spin"):
                tab.vmin_spin.setValue(defaults["vmin"])
            if hasattr(tab, "vmax_spin"):
                tab.vmax_spin.setValue(defaults["vmax"])
            if hasattr(tab, "auto_scale_check"):
                tab.auto_scale_check.setChecked(defaults["auto_scale"])
            if hasattr(tab, "show_frame_ticks_check"):
                tab.show_frame_ticks_check.setChecked(defaults.get("show_frame_ticks", False))

            # Set checkboxes
            if hasattr(tab, "delta_check"):
                tab.delta_check.setChecked(defaults["delta_enabled"])
            if hasattr(tab, "abs_check"):
                tab.abs_check.setChecked(defaults["abs_enabled"])
            if hasattr(tab, "pct_check"):
                tab.pct_check.setChecked(defaults["pct_enabled"])

            # Set time/frame ranges
            if hasattr(tab, "start_time_spin"):
                tab.start_time_spin.setValue(defaults["start_time"])
            if hasattr(tab, "end_time_spin"):
                tab.end_time_spin.setValue(defaults["end_time"])
            if hasattr(tab, "start_frame_spin"):
                tab.start_frame_spin.setValue(defaults["start_frame"])
            if hasattr(tab, "end_frame_spin"):
                tab.end_frame_spin.setValue(defaults["end_frame"])

        except Exception as e:
            logger.error("Error applying settings to analysis tab: %s", e)

    def connect_ui_signals_for_auto_save(self):
        """Connect UI control signals to trigger auto-save."""
        try:
            # Connect batch analysis controls
            self.batch_start_frame_spin.valueChanged.connect(self.schedule_settings_save)
            self.batch_end_frame_spin.valueChanged.connect(self.schedule_settings_save)

            # Connect analysis panel signals
            if hasattr(self, "analysis_panel"):
                self.connect_analysis_tab_signals(self.analysis_panel)
        except Exception as e:
            logger.error("Error connecting UI signals: %s", e)

    def connect_analysis_tab_signals(self, tab):
        """Connect signals for a specific analysis tab."""
        try:
            # Connect colormap changes
            if hasattr(tab, "colormap_combo"):
                tab.colormap_combo.currentTextChanged.connect(self.schedule_settings_save)

            # Connect scale value changes
            if hasattr(tab, "vmin_spin"):
                tab.vmin_spin.valueChanged.connect(self.schedule_settings_save)
            if hasattr(tab, "vmax_spin"):
                tab.vmax_spin.valueChanged.connect(self.schedule_settings_save)
            if hasattr(tab, "auto_scale_check"):
                tab.auto_scale_check.toggled.connect(self.schedule_settings_save)

            # Connect checkbox changes
            if hasattr(tab, "delta_check"):
                tab.delta_check.toggled.connect(self.schedule_settings_save)
            if hasattr(tab, "abs_check"):
                tab.abs_check.toggled.connect(self.schedule_settings_save)
            if hasattr(tab, "pct_check"):
                tab.pct_check.toggled.connect(self.schedule_settings_save)

            # Connect time/frame range changes
            if hasattr(tab, "start_time_spin"):
                tab.start_time_spin.valueChanged.connect(self.schedule_settings_save)
            if hasattr(tab, "end_time_spin"):
                tab.end_time_spin.valueChanged.connect(self.schedule_settings_save)
            if hasattr(tab, "start_frame_spin"):
                tab.start_frame_spin.valueChanged.connect(self.schedule_settings_save)
            if hasattr(tab, "end_frame_spin"):
                tab.end_frame_spin.valueChanged.connect(self.schedule_settings_save)

        except Exception as e:
            logger.error("Error connecting analysis tab signals: %s", e)

    def schedule_settings_save(self):
        """Schedule a debounced settings save."""
        self.settings_save_timer.stop()
        self.settings_save_timer.start(500)  # 500ms delay

    def save_current_settings(self):
        """Save current UI state to settings."""
        try:
            # Update window settings
            self.current_settings["window"]["size"] = [self.width(), self.height()]
            self.current_settings["window"]["position"] = [self.x(), self.y()]

            # Update batch analysis settings
            self.current_settings["batch_analysis"][
                "frame_start"
            ] = self.batch_start_frame_spin.value()
            self.current_settings["batch_analysis"]["frame_end"] = self.batch_end_frame_spin.value()
            self.current_settings["batch_analysis"][
                "azimuth_ranges"
            ] = self.azimuth_range_data.copy()

            # Update UI preferences
            self.current_settings["ui_preferences"]["gallery_view_mode"] = self.gallery_view_mode

            # Update analysis defaults from panel
            if hasattr(self, "analysis_panel"):
                self.save_analysis_tab_settings(self.analysis_panel)

            # Save to file
            self.settings_manager.save_settings(self.current_settings)

        except Exception as e:
            logger.error("Error saving settings: %s", e)

    def save_analysis_tab_settings(self, tab):
        """Save settings from an analysis tab."""
        try:
            defaults = self.current_settings["analysis_defaults"]

            # Save colormap
            if hasattr(tab, "colormap_combo"):
                defaults["colormap"] = tab.colormap_combo.currentText()

            # Save scale values
            if hasattr(tab, "vmin_spin"):
                defaults["vmin"] = tab.vmin_spin.value()
            if hasattr(tab, "vmax_spin"):
                defaults["vmax"] = tab.vmax_spin.value()
            if hasattr(tab, "auto_scale_check"):
                defaults["auto_scale"] = tab.auto_scale_check.isChecked()
            if hasattr(tab, "show_frame_ticks_check"):
                defaults["show_frame_ticks"] = tab.show_frame_ticks_check.isChecked()

            # Save checkboxes
            if hasattr(tab, "delta_check"):
                defaults["delta_enabled"] = tab.delta_check.isChecked()
            if hasattr(tab, "abs_check"):
                defaults["abs_enabled"] = tab.abs_check.isChecked()
            if hasattr(tab, "pct_check"):
                defaults["pct_enabled"] = tab.pct_check.isChecked()

            # Save time/frame ranges
            if hasattr(tab, "start_time_spin"):
                defaults["start_time"] = tab.start_time_spin.value()
            if hasattr(tab, "end_time_spin"):
                defaults["end_time"] = tab.end_time_spin.value()
            if hasattr(tab, "start_frame_spin"):
                defaults["start_frame"] = tab.start_frame_spin.value()
            if hasattr(tab, "end_frame_spin"):
                defaults["end_frame"] = tab.end_frame_spin.value()

        except Exception as e:
            logger.error("Error saving analysis tab settings: %s", e)

    def restore_all_defaults(self):
        """Restore all settings to factory defaults with confirmation."""
        reply = QMessageBox.question(
            self,
            "Restore Defaults",
            "Reset ALL settings to factory defaults?\n\n"
            "This will reset:\n"
            "• Analysis parameters (colors, scales, checkboxes)\n"
            "• Batch analysis settings\n"
            "• Azimuth ranges\n"
            "• Window size and position\n"
            "• All preferences\n\n"
            "Are you sure you want to continue?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )

        if reply == QMessageBox.Yes:
            try:
                # Reset to default settings
                self.current_settings = self.settings_manager.reset_to_defaults()

                # Apply window settings
                window_settings = self.current_settings["window"]
                self.setGeometry(
                    window_settings["position"][0],
                    window_settings["position"][1],
                    window_settings["size"][0],
                    window_settings["size"][1],
                )

                # Reset azimuth ranges
                self.azimuth_range_data = self.current_settings["batch_analysis"][
                    "azimuth_ranges"
                ].copy()
                self.update_ranges_display()

                # Reset batch frame values
                self.batch_start_frame_spin.setValue(
                    self.current_settings["batch_analysis"]["frame_start"]
                )
                self.batch_end_frame_spin.setValue(
                    self.current_settings["batch_analysis"]["frame_end"]
                )

                # Reset gallery view mode
                self.gallery_view_mode = self.current_settings["ui_preferences"][
                    "gallery_view_mode"
                ]

                # Apply settings to all analysis tabs
                self.apply_settings_to_ui()

                # Save the reset settings
                self.settings_manager.save_settings(self.current_settings)

                QMessageBox.information(
                    self, "Settings Reset", "All settings have been restored to factory defaults."
                )

            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to restore defaults: {e}")

    def closeEvent(self, event):
        """Handle window close event to save settings."""
        self.save_current_settings()
        event.accept()

    def load_dataset(self):
        """Load a single Zarr dataset."""
        zarr_dir = QFileDialog.getExistingDirectory(self, "Select Zarr Dataset Directory")

        if not zarr_dir:
            return

        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            QApplication.processEvents()
            # Try to load the dataset
            # This is a simplified load - in real implementation, you'd need
            # to recreate GSASParams or store them in metadata
            metadata_path = os.path.join(zarr_dir, "metadata.json")
            if not os.path.exists(metadata_path):
                QMessageBox.warning(self, "Error", "No metadata.json found in dataset")
                return

            with open(metadata_path) as f:
                metadata = json.load(f)

            # Create params from loaded metadata
            from XRD.core.gsas_processing import GSASParams, PeakParams, Stages

            # Load parameters from metadata
            params_data = metadata.get("params", {})

            # Reconstruct active_peaks from metadata
            active_peaks = []
            if "active_peaks" in params_data and params_data["active_peaks"]:
                logger.info("Loading peaks from metadata:")

                # IMPORTANT: Reverse the peak order to match actual data structure
                # Load peaks in original order (no reversal needed)
                peaks_list = params_data["active_peaks"]

                for i, peak_data in enumerate(peaks_list):
                    peak = PeakParams(
                        name=peak_data.get("name", "Unknown Peak"),
                        miller_index=peak_data.get("miller_index", "211"),
                        position=peak_data.get("position", 8.46),
                        limits=tuple(peak_data.get("limits", [8.2, 8.8])),
                    )
                    logger.info(
                        "  Index %s: %s (%s) at %s", i, peak.name, peak.miller_index, peak.position
                    )
                    active_peaks.append(peak)
            else:
                # Fallback: detect peaks from dataset shape - use only generic names
                n_peaks = metadata["n_peaks"] if "n_peaks" in metadata else 3
                active_peaks = []

                # Just create generic peaks without assuming anything about positions or ranges
                for i in range(n_peaks):
                    peak = PeakParams(f"Unknown {i+1}", f"hkl{i+1}", 8.0, (7.5, 8.5))
                    active_peaks.append(peak)

                logger.info(
                    "Generated %s fallback peaks for dataset with %s peaks",
                    len(active_peaks),
                    n_peaks,
                )

            # Get stage from metadata (accepts current names + legacy BEF/AFT/CONT/DELT)
            stage = stage_from_string(params_data.get("stage"), default=Stages.IN)

            loaded_params = GSASParams(
                home_dir="",
                images_path="",
                refs_path=None,
                control_file="",
                mask_file="",
                intplot_export=False,
                sample=params_data.get("sample", "Unknown"),
                setting=params_data.get("setting", "Unknown"),
                stage=stage,
                notes="",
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

            dataset = XRDDataset.load(zarr_dir, loaded_params)

            # Validate dataset structure
            if dataset.data is None:
                raise ValueError(
                    "Dataset has no data - possibly corrupted or incomplete processing"
                )

            data_shape = dataset.data.shape
            if len(data_shape) != 4:
                raise ValueError(
                    f"Invalid dataset structure: expected 4D data, got {len(data_shape)}D"
                )

            n_peaks, n_frames, n_azimuths, n_measurements = data_shape
            if n_peaks == 0:
                raise ValueError("Dataset has no peaks - invalid data structure")
            if n_frames == 0:
                raise ValueError("Dataset has no frames - invalid data structure")
            if n_azimuths == 0:
                raise ValueError("Dataset has no azimuthal data - invalid data structure")
            if n_measurements == 0:
                raise ValueError("Dataset has no measurements - invalid data structure")

            # Validate measurements
            if not dataset.col_idx or not dataset.measurement_cols:
                raise ValueError("Dataset has no measurement columns - corrupted metadata")

            logger.info(
                "Dataset validation passed: %s peaks, %s frames, %s azimuths, %s measurements",
                n_peaks,
                n_frames,
                n_azimuths,
                n_measurements,
            )

            self.dataset_list.add_dataset(zarr_dir, dataset)

            # Update all analysis tabs with the new dataset
            self.update_all_tabs_with_dataset(dataset)

            QMessageBox.information(
                self, "Success", f"Loaded dataset: {os.path.basename(zarr_dir)}"
            )

        except Exception as e:
            error_msg = f"Failed to load dataset: {e!s}"
            if "No such file or directory" in str(e):
                error_msg += "\n\nCheck that the Zarr dataset is complete and not corrupted."
            elif "Invalid dataset structure" in str(e):
                error_msg += (
                    "\n\nThis may be due to incomplete processing or incompatible dataset version."
                )
            elif "corrupted metadata" in str(e):
                error_msg += "\n\nTry regenerating the dataset using the batch processor."

            QMessageBox.critical(self, "Dataset Load Error", error_msg)
        finally:
            QApplication.restoreOverrideCursor()

    def browse_zarr_folder(self):
        """Browse and load multiple Zarr datasets from a folder with progress dialog."""
        base_dir = QFileDialog.getExistingDirectory(self, "Select Folder Containing Zarr Datasets")

        if not base_dir:
            return

        # Save last used folder
        self.current_settings["paths"]["last_zarr_folder"] = base_dir
        self.schedule_settings_save()

        # Find all zarr directories
        zarr_dirs = []
        for item in os.listdir(base_dir):
            item_path = os.path.join(base_dir, item)
            # Include only directories that are zarr datasets (have metadata.json)
            if os.path.isdir(item_path) and os.path.exists(
                os.path.join(item_path, "metadata.json")
            ):
                zarr_dirs.append(item_path)

        if not zarr_dirs:
            QMessageBox.information(
                self, "No Datasets", "No Zarr datasets found in the selected folder"
            )
            return

        # Show progress dialog and start loading
        progress_dialog = BulkLoadProgressDialog(self)

        # Create worker thread
        self.load_worker = BulkLoadWorker(zarr_dirs)

        # Connect worker signals to dialog
        self.load_worker.progress_updated.connect(
            lambda current, dataset_name: progress_dialog.update_progress(
                current, len(zarr_dirs), dataset_name
            )
        )
        self.load_worker.dataset_loaded.connect(self.on_dataset_loaded)
        self.load_worker.load_error.connect(progress_dialog.add_error)
        self.load_worker.finished.connect(progress_dialog.loading_finished)

        # Connect dialog cancel to worker stop
        progress_dialog.rejected.connect(self.load_worker.stop)

        # Start loading
        self.load_worker.start()

        # Show dialog (blocks until loading complete or cancelled)
        progress_dialog.exec()

        # Clean up worker
        if self.load_worker.isRunning():
            self.load_worker.stop()
            self.load_worker.wait()

    def on_dataset_loaded(self, dataset_path, dataset):
        """Handle a successfully loaded dataset."""
        try:
            # Add to dataset list
            self.dataset_list.add_dataset(dataset_path, dataset)

            # Update analysis tabs with the first dataset loaded
            if self.dataset_list.count() == 1:
                self.update_all_tabs_with_dataset(dataset)

        except Exception as e:
            logger.error("Error handling loaded dataset %s: %s", dataset_path, e)

    def clear_datasets(self):
        """Clear all loaded datasets."""
        self.dataset_list.clear_datasets()
        self.current_dataset = None
        self.plot_canvas.clear_plot()
        self.update_ui_state()

    def on_dataset_selection_changed(self):
        """Handle dataset selection change."""
        selected = self.dataset_list.get_selected_datasets()
        if selected:
            self.current_dataset = selected[0]  # Use first selected
        else:
            self.current_dataset = None

        self.update_ui_state()

    # Note: Peak combo, measurement selection, and other analysis controls
    # are now handled individually by each AnalysisTab

    # Note: Plot creation is now handled by the plot_heatmap method
    # which receives parameters from individual AnalysisTab instances

    def _exposure_value(self) -> float:
        """Exposure time per frame as a float.

        ``GSASParams.exposure`` is stored as a string (e.g. "0.5"), so any
        arithmetic like ``frames * exposure`` must coerce it first — otherwise
        NumPy 2.x raises a "string multiply ufunc" error (frames is a numeric
        array, exposure a str). Falls back to 0.02 when unset or unparseable.
        """
        raw = getattr(self.current_dataset.params, "exposure", 0.02)
        try:
            return float(raw)
        except (TypeError, ValueError):
            return 0.02

    def _build_auto_title(self, peak_idx, measurement_label, params, frames, azimuths):
        """Build a descriptive auto-generated plot title.

        Format: "PeakName (hkl) Measurement — Frames X–Y, Az A° to B°"
        """
        peak_name = "Unknown Peak"
        miller_index = ""

        if (
            peak_idx is not None
            and hasattr(self.current_dataset.params, "active_peaks")
            and peak_idx < len(self.current_dataset.params.active_peaks)
        ):
            peak = self.current_dataset.params.active_peaks[peak_idx]
            peak_name = peak.name
            miller_index = f"({peak.miller_index})"

        # Frame range from actual plotted data
        if len(frames) > 0:
            frame_str = f"Frames {int(frames[0])}\u2013{int(frames[-1])}"
        else:
            frame_str = ""

        # Azimuth range — use user-specified params if available, else data range
        az_start = params.get("azimuth_start")
        az_end = params.get("azimuth_end")
        if az_start is not None and az_end is not None:
            az_str = f"Az {az_start:.0f}\u00b0 to {az_end:.0f}\u00b0"
        elif len(azimuths) > 0:
            valid_az = azimuths[azimuths != 0] if len(azimuths) > 0 else azimuths
            if len(valid_az) > 0:
                az_str = f"Az {valid_az.min():.0f}\u00b0 to {valid_az.max():.0f}\u00b0"
            else:
                az_str = ""
        else:
            az_str = ""

        # Build: "Peak (hkl) Measurement — Frames X–Y, Az A° to B°"
        parts = [peak_name]
        if miller_index:
            parts.append(miller_index)
        parts.append(measurement_label)

        title = " ".join(parts)
        detail_parts = [p for p in [frame_str, az_str] if p]
        if detail_parts:
            title += " \u2014 " + ", ".join(detail_parts)

        return title

    def plot_heatmap(self, params, mode="generate", target_canvas=None):
        """Create heatmap plot from analysis tab parameters."""
        if not self.current_dataset:
            QMessageBox.warning(self, "No Dataset", "Please select a dataset first")
            return

        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            QApplication.processEvents()
            # Determine canvas and figure
            canvas = target_canvas if target_canvas else self.plot_canvas
            fig = canvas.figure
            fig.clear()
            fig.add_subplot(111)
            # Extract measurement and handle delta/abs/pct variants
            measurement = params["measurement"]
            is_delta = measurement.startswith("delta ")
            is_abs = measurement.startswith("abs ")
            is_pct = measurement.startswith("pct ")

            # Check if measurement exists in dataset
            if measurement in self.current_dataset.col_idx:
                measurement_idx = self.current_dataset.col_idx[measurement]
            else:
                # For delta/abs measurements, try to calculate them if base measurement exists
                if is_delta:
                    base_measurement = measurement.replace("delta ", "")
                    if base_measurement in self.current_dataset.col_idx:
                        # Calculate delta if it doesn't exist
                        self.current_dataset.calculate_delta(base_measurement)
                        measurement_idx = self.current_dataset.col_idx[measurement]
                    else:
                        QMessageBox.warning(
                            self,
                            "Invalid Measurement",
                            f"Base measurement '{base_measurement}' not found for delta calculation",
                        )
                        return
                elif is_abs:
                    # For abs measurements, look for both "abs measurement" format and base measurement
                    base_measurement = measurement.replace("abs ", "")
                    if f"abs {base_measurement}" in self.current_dataset.col_idx:
                        measurement_idx = self.current_dataset.col_idx[f"abs {base_measurement}"]
                    elif base_measurement in self.current_dataset.col_idx:
                        # Calculate abs using add_measurement with numpy abs
                        base_idx = self.current_dataset.col_idx[base_measurement]
                        base_data = self.current_dataset.data[:, :, :, base_idx]
                        if hasattr(base_data, "compute"):
                            base_data = base_data.compute()
                        abs_data = np.abs(base_data)
                        self.current_dataset.add_measurement(f"abs {base_measurement}", abs_data)
                        measurement_idx = self.current_dataset.col_idx[f"abs {base_measurement}"]
                    else:
                        QMessageBox.warning(
                            self,
                            "Invalid Measurement",
                            f"Base measurement '{base_measurement}' not found for abs calculation",
                        )
                        return
                elif is_pct:
                    # For pct measurements, calculate them if base measurement exists
                    base_measurement = measurement.replace("pct ", "")
                    if base_measurement in self.current_dataset.col_idx:
                        # Calculate pct if it doesn't exist
                        self.current_dataset.calculate_pct(base_measurement)
                        measurement_idx = self.current_dataset.col_idx[measurement]
                    else:
                        QMessageBox.warning(
                            self,
                            "Invalid Measurement",
                            f"Base measurement '{base_measurement}' not found for pct calculation",
                        )
                        return
                else:
                    QMessageBox.warning(
                        self,
                        "Invalid Measurement",
                        f"Measurement '{measurement}' not found in dataset",
                    )
                    return

            # Extract 2D data (peak, frame, azimuth, measurement)
            peak_idx = params["peak_idx"]
            data_slice = self.current_dataset.data[peak_idx, :, :, measurement_idx]

            # Convert to numpy array if it's a Dask array
            if hasattr(data_slice, "compute"):
                data_slice = data_slice.compute()

            # Get frame and azimuth arrays for proper indexing
            frames = self.current_dataset.frame_numbers[peak_idx, :].compute()
            azimuths = self.current_dataset.azimuth_angles[peak_idx, :].compute()

            # Remove any zero azimuths (unfilled slots)
            valid_az_mask = azimuths != 0
            azimuths = azimuths[valid_az_mask]
            data_slice = data_slice[:, valid_az_mask]

            # Remove any zero frames (unfilled slots)
            valid_frame_mask = frames != 0
            # Keep first frame even if it's 0 (frame 0 is valid)
            if len(frames) > 0 and frames[0] == 0:
                valid_frame_mask[0] = True
            frames = frames[valid_frame_mask]
            data_slice = data_slice[valid_frame_mask, :]

            # Apply range filtering if specified
            if (
                params.get("range_type") != "full"
                and params.get("start_frame") is not None
                and params.get("end_frame") is not None
            ):
                start_frame = params["start_frame"]
                end_frame = params["end_frame"]

                # Create range mask
                range_mask = (frames >= start_frame) & (frames <= end_frame)

                # Apply range mask
                frames = frames[range_mask]
                data_slice = data_slice[range_mask, :]

            # Convert frame numbers based on y-axis type
            is_in_situ, ylabel = self._get_y_axis_info()
            if is_in_situ:
                exposure = self._exposure_value()
                time_values = (frames * exposure) / 60
                df_index = time_values
            else:
                depth_values = np.arange(len(frames))
                df_index = depth_values

            # Create DataFrame with proper orientation:
            # Rows = time/depth (y-axis), Columns = azimuths (x-axis)
            df = pd.DataFrame(data_slice, index=df_index, columns=azimuths)

            # Remove columns (azimuths) that are all NaN or zero
            df = df.loc[:, ((df != 0) & df.notna()).any(axis=0)]

            # Remove rows (frames) that are all NaN or zero
            row_keep = ((df != 0) & df.notna()).any(axis=1)
            df = df.loc[row_keep]
            frames = frames[row_keep.values]

            # Sort by index to ensure proper ordering
            df = df.sort_index()

            # Sort columns (azimuths) to ensure proper ordering
            df = df.reindex(sorted(df.columns), axis=1)

            # Apply sliding average (temporal smoothing across frames)
            if params.get("sliding_avg", False):
                window = params.get("sliding_avg_window", 5)
                # Temporal smoothing across frames (rows). rolling() defaults to the
                # index axis (rows) — exactly this — and the explicit axis= kwarg was
                # removed in pandas 3.x, so we omit it (axis=0 was the default anyway).
                df = df.rolling(window=window, center=True, min_periods=1).mean()

            # Apply graphing mode adjustments
            graphing_mode = params.get("mode", "Standard")
            if graphing_mode == "Robust":
                # Use robust scaling (percentile-based)
                if params["auto_scale"]:
                    vmin = np.percentile(df.values, 5)
                    vmax = np.percentile(df.values, 95)
                else:
                    vmin, vmax = params["vmin"], params["vmax"]
            elif "L.L." in graphing_mode:
                # Locked Limits mode
                vmin, vmax = params["vmin"], params["vmax"]
            else:
                # Standard mode
                if params["auto_scale"]:
                    vmin, vmax = None, None
                else:
                    vmin, vmax = params["vmin"], params["vmax"]

            # Generate colorbar label based on measurement type
            if measurement.startswith("delta"):
                base_name = measurement.split()[-1]
                if base_name == "d":
                    cbar_label = "Δ d-spacing (Å)"
                elif base_name == "gamma":
                    cbar_label = "Δ FWHM (centidegrees)"
                elif base_name == "sigma":
                    cbar_label = "Δ Peak Width"
                elif base_name == "area":
                    cbar_label = "Δ Peak Area"
                elif base_name == "pos":
                    cbar_label = "Δ Peak Position"
                else:
                    cbar_label = f"Δ {base_name.capitalize()}"
            elif measurement.startswith("abs"):
                base_name = measurement.split()[-1]
                if base_name == "d":
                    cbar_label = "Abs d-spacing (Å)"
                elif base_name == "gamma":
                    cbar_label = "Abs FWHM (centidegrees)"
                elif base_name == "sigma":
                    cbar_label = "Abs Peak Width"
                elif base_name == "area":
                    cbar_label = "Abs Peak Area"
                elif base_name == "pos":
                    cbar_label = "Abs Peak Position"
                else:
                    cbar_label = f"Abs {base_name.capitalize()}"
            elif measurement.startswith("pct"):
                base_name = measurement.split()[-1]
                if base_name == "d":
                    cbar_label = "% d-spacing"
                elif base_name == "gamma":
                    cbar_label = "% FWHM"
                elif base_name == "sigma":
                    cbar_label = "% Peak Width"
                elif base_name == "area":
                    cbar_label = "% Peak Area"
                elif base_name == "pos":
                    cbar_label = "% Peak Position"
                elif base_name == "strain":
                    cbar_label = "% Strain"
                else:
                    cbar_label = f"% {base_name.capitalize()}"
            elif measurement == "gamma":
                cbar_label = "FWHM (centidegrees)"
            elif measurement == "strain":
                cbar_label = "Strain"
            elif measurement == "d":
                cbar_label = "d-spacing (Å)"
            elif measurement == "area":
                cbar_label = "Peak Area"
            elif measurement == "sigma":
                cbar_label = "Peak Width"
            elif measurement == "pos":
                cbar_label = "Peak Position"
            else:
                cbar_label = measurement.capitalize()

            # Auto-generate title
            title = self._build_auto_title(peak_idx, cbar_label, params, frames, azimuths)

            # Apply user's custom title if set, otherwise use auto-generated
            if hasattr(self, "figure_title_input"):
                current_text = self.figure_title_input.text().strip()
                if not current_text or current_text == self._auto_generated_title:
                    self.figure_title_input.setText(title)
                    self._auto_generated_title = title
                title = self.figure_title_input.text().strip() or title

            # Get azimuth range and spacing from dataset parameters
            azimuth_range = (
                self.current_dataset.params.azimuths
                if hasattr(self.current_dataset.params, "azimuths")
                else (-110, 110)
            )
            spacing = (
                self.current_dataset.params.spacing
                if hasattr(self.current_dataset.params, "spacing")
                else 5
            )

            # User Selection Override (Filtering)
            user_az_start = params.get("azimuth_start", -360)
            user_az_end = params.get("azimuth_end", 360)

            # Filter DataFrame columns (Azimuths)
            if hasattr(df, "columns") and len(df.columns) > 0:
                cols = df.columns.astype(float)
                mask = (cols >= user_az_start) & (cols <= user_az_end)
                df = df.loc[:, mask]

                # Update actual range based on filtered data
                if not df.empty:
                    actual_az_min = float(df.columns.min())
                    actual_az_max = float(df.columns.max())
                    azimuth_range = (actual_az_min, actual_az_max)
                else:
                    # Should handle empty case? Heatmap might error or show blank.
                    # Maintain indices to prevent crash, but empty values.
                    pass

            # Check for empty dataframe before plotting
            if df.empty:
                QMessageBox.warning(
                    self, "No Data", "No valid data found for the selected range/filters."
                )
                return

            # Store current plot data for selection box functionality
            self.current_plot_data = df

            # Plot with corrected axis labels and DataFrame
            canvas.plot_heatmap(
                df,
                xlabel="Azimuthal Angle (degrees)",  # Now x-axis (bottom)
                ylabel=ylabel,  # Time/Depth on y-axis (side)
                colormap=params["colormap"],
                vmin=vmin,
                vmax=vmax,
                cbar_label=cbar_label,
                measurement_type=measurement,
                azimuth_range=azimuth_range,
                spacing=spacing,
                title=title,
                is_time_based=is_in_situ,  # Pass the correct time/depth flag
                show_frame_ticks=params.get("show_frame_ticks", False),
                frame_numbers=frames,  # Pass actual frame numbers for Y-axis
                theme=params.get("theme", "dark"),
            )

            # NB: canvas.plot_heatmap() already draws the figure once; a second draw()
            # here repainted the identical, unchanged figure — removed (saves ~16-19%).

            # Add to gallery if generating - DISABLED (Handled by capture_plot_to_gallery to avoid duplicates)
            # if mode == "generate":
            #     self.capture_plot_to_gallery(self.analysis_tabs.currentWidget())

        except Exception as e:
            QMessageBox.critical(self, "Plot Error", f"Failed to create plot:\\n{e!s}")
        finally:
            QApplication.restoreOverrideCursor()

    def plot_scatterplot(self, params, mode="generate", target_canvas=None):
        """Create scatterplot from analysis tab parameters (1D average)."""
        if not self.current_dataset:
            QMessageBox.warning(self, "No Dataset", "Please select a dataset first")
            return

        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            QApplication.processEvents()
            # Determine canvas and figure
            canvas = target_canvas if target_canvas else self.plot_canvas

            # Reuse logic from plot_heatmap to extract data
            # (Duplicate extraction logic to ensure consistency without risky refactor)
            measurement = params["measurement"]
            is_delta = measurement.startswith("delta ")
            is_abs = measurement.startswith("abs ")
            is_pct = measurement.startswith("pct ")

            if measurement in self.current_dataset.col_idx:
                measurement_idx = self.current_dataset.col_idx[measurement]
            elif is_delta:
                base_measurement = measurement.replace("delta ", "")
                if base_measurement in self.current_dataset.col_idx:
                    self.current_dataset.calculate_delta(base_measurement)
                    measurement_idx = self.current_dataset.col_idx[measurement]
                else:
                    QMessageBox.warning(
                        self,
                        "Invalid Measurement",
                        f"Base measurement '{base_measurement}' not found",
                    )
                    return
            elif is_abs:
                base_measurement = measurement.replace("abs ", "")
                if f"abs {base_measurement}" in self.current_dataset.col_idx:
                    measurement_idx = self.current_dataset.col_idx[f"abs {base_measurement}"]
                elif base_measurement in self.current_dataset.col_idx:
                    base_idx = self.current_dataset.col_idx[base_measurement]
                    base_data = self.current_dataset.data[:, :, :, base_idx]
                    if hasattr(base_data, "compute"):
                        base_data = base_data.compute()
                    abs_data = np.abs(base_data)
                    self.current_dataset.add_measurement(f"abs {base_measurement}", abs_data)
                    measurement_idx = self.current_dataset.col_idx[f"abs {base_measurement}"]
                else:
                    QMessageBox.warning(
                        self,
                        "Invalid Measurement",
                        f"Base measurement '{base_measurement}' not found",
                    )
                    return
            elif is_pct:
                base_measurement = measurement.replace("pct ", "")
                if base_measurement in self.current_dataset.col_idx:
                    self.current_dataset.calculate_pct(base_measurement)
                    measurement_idx = self.current_dataset.col_idx[measurement]
                else:
                    QMessageBox.warning(
                        self,
                        "Invalid Measurement",
                        f"Base measurement '{base_measurement}' not found",
                    )
                    return
            else:
                QMessageBox.warning(
                    self, "Invalid Measurement", f"Measurement '{measurement}' not found"
                )
                return

            peak_idx = params["peak_idx"]
            data_slice = self.current_dataset.data[peak_idx, :, :, measurement_idx]
            if hasattr(data_slice, "compute"):
                data_slice = data_slice.compute()

            frames = self.current_dataset.frame_numbers[peak_idx, :].compute()
            azimuths = self.current_dataset.azimuth_angles[peak_idx, :].compute()

            valid_az_mask = azimuths != 0
            azimuths = azimuths[valid_az_mask]
            data_slice = data_slice[:, valid_az_mask]

            valid_frame_mask = frames != 0
            if len(frames) > 0 and frames[0] == 0:
                valid_frame_mask[0] = True
            frames = frames[valid_frame_mask]
            data_slice = data_slice[valid_frame_mask, :]

            # Range filtering
            if (
                params.get("range_type") != "full"
                and params.get("start_frame") is not None
                and params.get("end_frame") is not None
            ):
                start_frame = params["start_frame"]
                end_frame = params["end_frame"]
                range_mask = (frames >= start_frame) & (frames <= end_frame)
                frames = frames[range_mask]
                data_slice = data_slice[range_mask, :]

            # Time/Depth conversion
            is_in_situ, ylabel = self._get_y_axis_info()
            xlabel = ylabel  # line plots use x-axis for time/depth
            if is_in_situ:
                exposure = self._exposure_value()
                time_values = (frames * exposure) / 60
                df_index = time_values
            else:
                depth_values = np.arange(len(frames))
                df_index = depth_values

            # Create DataFrame
            df = pd.DataFrame(data_slice, index=df_index, columns=azimuths)
            df = df.loc[:, ((df != 0) & df.notna()).any(axis=0)]
            row_keep = ((df != 0) & df.notna()).any(axis=1)
            df = df.loc[row_keep]
            frames = frames[row_keep.values]
            df = df.sort_index()

            # Azimuth filtering
            if "azimuth_start" in params and "azimuth_end" in params:
                az_start = params["azimuth_start"]
                az_end = params["azimuth_end"]

                # Make sure start <= end
                if az_start > az_end:
                    az_start, az_end = az_end, az_start

                # Filter columns (azimuths are float columns of df)
                az_mask = (df.columns.astype(float) >= az_start) & (
                    df.columns.astype(float) <= az_end
                )
                df = df.loc[:, az_mask]

            # --- Scatterplot Logic ---
            show_avg = params.get("show_avg", True)
            show_raw = params.get("show_raw", False)
            remove_outliers = params.get("remove_outliers", False)

            # Decide Axis Data (Frame vs Time)
            # Prioritize params (from checkbox), fallback to settings
            show_frame_ticks = params.get(
                "show_frame_ticks",
                self.current_settings.get("preferences", {}).get("show_frame_ticks", True),
            )

            if show_frame_ticks:
                # Primary Bottom Axis = Frames
                x_base_frames = frames
                xlabel = "Frame Number"
                secondary_data = None
                secondary_label = ""
            else:
                # Primary Bottom Axis = Time/Depth
                x_base_frames = df.index.values
                xlabel = ylabel  # use resolved y_axis_label
                secondary_data = None
                secondary_label = ""

            # Prepare Data Arrays
            y_raw = df.values  # (Frames, Azimuths)

            if remove_outliers:
                # --- Robust Filtering (IQR) ---
                # We calculate outliers per frame and create a masking array

                # Calculate quartiles per row (frame)
                Q1 = np.percentile(y_raw, 25, axis=1, keepdims=True)
                Q3 = np.percentile(y_raw, 75, axis=1, keepdims=True)
                IQR = Q3 - Q1

                lower = Q1 - 1.5 * IQR
                upper = Q3 + 1.5 * IQR

                # Mask is True where valid
                mask = (y_raw >= lower) & (y_raw <= upper)

                # Create masked array for stats
                y_masked = y_raw.copy()
                y_masked[~mask] = np.nan  # Use NaNs to exclude from mean
            else:
                # No filtering
                mask = np.ones_like(y_raw, dtype=bool)
                y_masked = y_raw

            # Compute average data (mean across azimuths per frame)
            avg_x = None
            avg_y = None
            if show_avg:
                avg_x = x_base_frames
                if remove_outliers:
                    avg_y = np.nanmean(y_masked, axis=1)
                else:
                    avg_y = np.mean(y_raw, axis=1)

            # Compute raw data cloud (every valid point)
            raw_x = None
            raw_y = None
            if show_raw:
                x_vec = x_base_frames[:, np.newaxis]
                x_matrix = np.repeat(x_vec, df.shape[1], axis=1)
                raw_x = x_matrix[mask]
                raw_y = y_raw[mask]

            # Sliding average overlay (always based on per-frame mean)
            sliding_avg_x = None
            sliding_avg_data = None
            if params.get("sliding_avg", False):
                window = params.get("sliding_avg_window", 5)
                if remove_outliers:
                    frame_means = pd.Series(np.nanmean(y_masked, axis=1), index=x_base_frames)
                else:
                    frame_means = pd.Series(np.mean(y_raw, axis=1), index=x_base_frames)
                frame_means = frame_means.sort_index()
                smoothed = frame_means.rolling(window=window, center=True, min_periods=1).mean()
                sliding_avg_x = smoothed.index.values
                sliding_avg_data = smoothed.values

            # Axis Swap Logic Complete - Pass to Canvas
            # We reuse 'frame_ticks' argument to pass the secondary axis data IF present

            # Get Label
            if measurement.startswith("delta"):
                base_name = measurement.split()[-1]
                if base_name == "d":
                    ylabel = "\u0394 d-spacing (\u00c5)"
                elif base_name == "gamma":
                    ylabel = "\u0394 FWHM (centidegrees)"
                else:
                    ylabel = f"\u0394 {base_name.capitalize()}"
            elif measurement.startswith("abs"):
                ylabel = f"Abs {measurement.split()[-1].capitalize()}"
            elif measurement.startswith("pct"):
                ylabel = f"% {measurement.split()[-1].capitalize()}"
            elif measurement == "strain":
                ylabel = "Strain"
            elif measurement == "d":
                ylabel = "d-spacing (\u00c5)"
            elif measurement == "gamma":
                ylabel = "FWHM (centidegrees)"
            else:
                ylabel = measurement.capitalize()

            # Auto-generate title
            title = self._build_auto_title(peak_idx, ylabel, params, frames, azimuths)

            # Apply user's custom title if set, otherwise use auto-generated
            if hasattr(self, "figure_title_input"):
                current_text = self.figure_title_input.text().strip()
                if not current_text or current_text == self._auto_generated_title:
                    self.figure_title_input.setText(title)
                    self._auto_generated_title = title
                title = self.figure_title_input.text().strip() or title

            # Determine Y-axis limits
            auto_scale = params.get("auto_scale", True)
            ymin = None if auto_scale else params.get("ymin")
            ymax = None if auto_scale else params.get("ymax")

            # Plot
            canvas.plot_scatterplot(
                raw_x=raw_x,
                raw_y=raw_y,
                avg_x=avg_x,
                avg_y=avg_y,
                xlabel=xlabel,
                ylabel=ylabel,
                title=title,
                theme=params.get("theme", "dark"),
                measurement_type=measurement,
                secondary_x_data=secondary_data,
                secondary_x_label=secondary_label,
                ymin=ymin,
                ymax=ymax,
                sliding_avg_x=sliding_avg_x,
                sliding_avg_data=sliding_avg_data,
                invert_x=not show_frame_ticks,
            )

            if canvas == self.plot_canvas:
                canvas.draw()

            # Capture for gallery
            if mode == "generate":
                self.capture_plot_to_gallery(self.analysis_tabs.currentWidget())

        except Exception as e:
            QMessageBox.critical(self, "Plot Error", f"Failed to create scatterplot:\n{e!s}")
        finally:
            QApplication.restoreOverrideCursor()

    def add_to_gallery(self, params, title):
        """Add generated plot to gallery."""
        # Create timestamp for unique identification
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Store plot info for gallery
        plot_info = {
            "title": title,
            "params": params.copy(),
            "timestamp": timestamp,
            "thumbnail": None,  # TODO: Generate thumbnail
        }

        self.images_gallery.append(plot_info)

        # Update gallery display
        self.update_gallery_display()

    def export_csv(self):
        """Export data from the currently active analysis tab to CSV."""
        if not self.current_dataset:
            QMessageBox.warning(self, "No Dataset", "Please select a dataset first")
            return

        # Get current analysis tab
        # Get current analysis panel
        if hasattr(self, "analysis_tabs"):
            current_tab = self.analysis_tabs.currentWidget()
        else:
            current_tab = None

        if not current_tab:
            QMessageBox.warning(self, "No Analysis Panel", "Analysis panel not initialized")
            return

        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            QApplication.processEvents()
            # Get parameters from current panel
            params = current_tab.get_params()
            measurement = params["measurement"]
            peak_idx = params["peak_idx"]

            # Get output file
            default_name = f"{self.current_dataset.params.sample}_{measurement}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            file_path, _ = QFileDialog.getSaveFileName(
                self, "Export CSV", default_name, "CSV Files (*.csv)"
            )

            if not file_path:
                return

            # Handle delta/abs/pct measurements similar to plot_heatmap method
            is_delta = measurement.startswith("delta ")
            is_abs = measurement.startswith("abs ")
            is_pct = measurement.startswith("pct ")

            if measurement in self.current_dataset.col_idx:
                measurement_idx = self.current_dataset.col_idx[measurement]
            elif is_delta:
                base_measurement = measurement.replace("delta ", "")
                if base_measurement in self.current_dataset.col_idx:
                    self.current_dataset.calculate_delta(base_measurement)
                    measurement_idx = self.current_dataset.col_idx[measurement]
                else:
                    QMessageBox.warning(
                        self,
                        "Invalid Measurement",
                        f"Base measurement '{base_measurement}' not found for delta calculation",
                    )
                    return
            elif is_abs:
                base_measurement = measurement.replace("abs ", "")
                if f"abs {base_measurement}" in self.current_dataset.col_idx:
                    measurement_idx = self.current_dataset.col_idx[f"abs {base_measurement}"]
                elif base_measurement in self.current_dataset.col_idx:
                    base_idx = self.current_dataset.col_idx[base_measurement]
                    base_data = self.current_dataset.data[:, :, :, base_idx]
                    if hasattr(base_data, "compute"):
                        base_data = base_data.compute()
                    abs_data = np.abs(base_data)
                    self.current_dataset.add_measurement(f"abs {base_measurement}", abs_data)
                    measurement_idx = self.current_dataset.col_idx[f"abs {base_measurement}"]
                else:
                    QMessageBox.warning(
                        self,
                        "Invalid Measurement",
                        f"Base measurement '{base_measurement}' not found for abs calculation",
                    )
                    return
            elif is_pct:
                base_measurement = measurement.replace("pct ", "")
                if base_measurement in self.current_dataset.col_idx:
                    # Calculate pct if it doesn't exist
                    self.current_dataset.calculate_pct(base_measurement)
                    measurement_idx = self.current_dataset.col_idx[measurement]
                else:
                    QMessageBox.warning(
                        self,
                        "Invalid Measurement",
                        f"Base measurement '{base_measurement}' not found for pct calculation",
                    )
                    return
            else:
                QMessageBox.warning(
                    self, "Invalid Measurement", f"Measurement '{measurement}' not found in dataset"
                )
                return

            # Use same data preparation as plotting for consistency
            data_slice = self.current_dataset.data[peak_idx, :, :, measurement_idx]
            if hasattr(data_slice, "compute"):
                data_slice = data_slice.compute()

            # Get frame and azimuth arrays for proper indexing
            frames = self.current_dataset.frame_numbers[peak_idx, :].compute()
            azimuths = self.current_dataset.azimuth_angles[peak_idx, :].compute()

            # Remove any zero azimuths (unfilled slots)
            valid_az_mask = azimuths != 0
            azimuths = azimuths[valid_az_mask]
            data_slice = data_slice[:, valid_az_mask]

            # Remove any zero frames (unfilled slots)
            valid_frame_mask = frames != 0
            if len(frames) > 0 and frames[0] == 0:
                valid_frame_mask[0] = True
            frames = frames[valid_frame_mask]
            data_slice = data_slice[valid_frame_mask, :]

            # Apply range filtering if specified
            if (
                params.get("range_type") != "full"
                and params.get("start_frame") is not None
                and params.get("end_frame") is not None
            ):
                start_frame = params["start_frame"]
                end_frame = params["end_frame"]

                # Create range mask
                range_mask = (frames >= start_frame) & (frames <= end_frame)

                # Apply range mask
                frames = frames[range_mask]
                data_slice = data_slice[range_mask, :]

            # Convert frame numbers based on stage type
            is_in_situ, ylabel = self._get_y_axis_info()
            if is_in_situ:
                # Use actual exposure time from dataset params
                exposure = self._exposure_value()
                time_values = (frames * exposure) / 60
                df_index = time_values
            else:
                depth_values = np.arange(len(frames) - 1, -1, -1)
                df_index = depth_values

            # Create DataFrame with proper orientation and labels
            df = pd.DataFrame(data_slice, index=df_index, columns=azimuths)
            df = df.loc[:, ((df != 0) & df.notna()).any(axis=0)]
            df = df.loc[((df != 0) & df.notna()).any(axis=1)]
            df = df.sort_index()
            df = df.reindex(sorted(df.columns), axis=1)

            # Save as CSV with proper labels
            df.to_csv(file_path)
            QMessageBox.information(self, "Success", f"Data exported to:\\n{file_path}")

        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Failed to export CSV:\\n{e!s}")
        finally:
            QApplication.restoreOverrideCursor()

    def save_plot(self):
        """Save the current plot to file (Silent Light Mode Export)."""
        if not hasattr(self, "current_dataset") or not self.current_dataset:
            QMessageBox.warning(self, "No Data", "No dataset loaded to plot.")
            return

        file_path, filter_ = QFileDialog.getSaveFileName(
            self, "Save Plot", "", "PNG Image (*.png);;JPEG Image (*.jpg);;PDF Document (*.pdf)"
        )

        if file_path:
            try:
                # Create independent PlotCanvas for export
                from XRD.gui.widgets.plot_canvas import PlotCanvas

                # Get current GUI canvas dimensions to match export
                gui_width, gui_height = self.plot_canvas.figure.get_size_inches()

                # Create temporary canvas with SAME dimensions as GUI
                export_canvas = PlotCanvas()
                export_canvas.figure.set_size_inches(gui_width, gui_height)
                export_canvas.set_theme("light")

                # Get parameters from the active analysis tab and ensure title is preserved
                current_tab = self.analysis_tabs.currentWidget()
                if not current_tab:
                    QMessageBox.warning(self, "No Plot", "No active analysis tab to export.")
                    return
                params = current_tab.get_params()
                params["theme"] = "light"

                # CRITICAL: Ensure title textbox value is used (not auto-generated)
                # This prevents "export" or wrong titles from appearing
                if hasattr(self, "figure_title_input") and self.figure_title_input.text().strip():
                    # Force the title by setting tab_name (which plot_heatmap checks first)
                    params["tab_name"] = self.figure_title_input.text().strip()

                # Generate plot on export canvas
                self.plot_heatmap(params, mode="export", target_canvas=export_canvas)

                # Save with high DPI for quality
                export_canvas.figure.savefig(
                    file_path,
                    facecolor=export_canvas.figure.get_facecolor(),
                    edgecolor="none",
                    dpi=300,
                    bbox_inches="tight",
                )

                # Cleanup
                export_canvas.deleteLater()

                # QMessageBox.information(self, "Success", f"Plot saved to {file_path}")

            except Exception as e:
                # Ensure restoration isn't needed since we didn't touch main canvas
                QMessageBox.critical(self, "Save Error", f"Failed to save plot:\\n{e!s}")

    def clear_gallery(self):
        """Clear all items from the gallery."""
        self.images_gallery.clear()
        self.update_gallery_display()

    def update_selection_preview(self):
        """Update the selection box on the current plot."""
        try:
            frame_start = self.selection_start_frame_spin.value()
            frame_end = self.selection_end_frame_spin.value()
            azimuth_start = self.selection_start_azimuth_spin.value()
            azimuth_end = self.selection_end_azimuth_spin.value()

            self.draw_selection_on_current_plot(frame_start, frame_end, azimuth_start, azimuth_end)
        except Exception:
            pass

    def calculate_selection_average(self):
        """Calculate average value in the selected region and draw selection box."""
        import numpy as np

        if not self.current_dataset:
            self.selection_average_label.setText("Avg: No data")
            return

        current_tab = self.analysis_tabs.currentWidget()
        if not current_tab:
            self.selection_average_label.setText("Avg: No tab")
            return

        try:
            # Get selection bounds from UI (Y Range is in plot y-axis units: time or depth)
            y_start = self.selection_start_frame_spin.value()
            y_end = self.selection_end_frame_spin.value()
            azimuth_start = self.selection_start_azimuth_spin.value()
            azimuth_end = self.selection_end_azimuth_spin.value()

            # Get measurement/peak from current tab params
            params = current_tab.get_params()
            measurement = params.get("measurement", "strain")
            peak_idx = params.get("peak_idx", 0) or 0

            if measurement not in self.current_dataset.col_idx:
                self.selection_average_label.setText("Avg: Err")
                return

            # Compute slice — Data shape: (peaks, frames, azimuths, measurements)
            meas_idx = self.current_dataset.col_idx[measurement]
            data_slice = self.current_dataset.data[peak_idx, :, :, meas_idx].compute()
            frames = self.current_dataset.frame_numbers[peak_idx, :].compute()
            azimuths = self.current_dataset.azimuth_angles[peak_idx, :].compute()

            # Filter out invalid frames (zero)
            valid_mask = frames != 0
            data_slice = data_slice[valid_mask, :]
            frames = frames[valid_mask]

            # Create Y mask based on frame mode
            if self.use_frame_numbers_check.isChecked():
                # Spinbox values are frame numbers — mask directly
                index_values = frames
                y_mask = (frames >= y_start) & (frames <= y_end)
            else:
                # Spinbox values are time/depth — convert frames to same units
                is_in_situ, ylabel = self._get_y_axis_info()
                if is_in_situ:
                    exposure = self._exposure_value()
                    index_values = (frames * exposure) / 60  # time in minutes
                else:
                    index_values = np.arange(len(frames))  # depth indices
                y_mask = (index_values >= y_start) & (index_values <= y_end)
            az_mask = (azimuths >= azimuth_start) & (azimuths <= azimuth_end)

            if len(index_values) == data_slice.shape[0] and len(azimuths) == data_slice.shape[1]:
                sub_slice = data_slice[y_mask, :][:, az_mask]

                if sub_slice.size > 0:
                    avg = np.nanmean(sub_slice)
                    self.selection_average_label.setText(f"Avg: {avg:.4f}")
                else:
                    self.selection_average_label.setText("Avg: Empty")
            else:
                self.selection_average_label.setText("Avg: Dim Err")

            # Store selection for persistence across replots
            self._last_selection = (y_start, y_end, azimuth_start, azimuth_end)

            # Draw selection box on the current plot
            self.draw_selection_on_current_plot(y_start, y_end, azimuth_start, azimuth_end)

        except Exception as e:
            logger.error("Selection avg error: %s", e)
            self.selection_average_label.setText("Avg: Error")

    def capture_plot_to_gallery(self, tab):
        """Capture current plot as thumbnail and add to gallery."""
        try:
            # Get params first
            params = tab.get_params()

            # Override params with actual plot scaling to match preview EXACTLY
            # 1. Update params from plot limits
            vmin, vmax = self.plot_canvas.get_last_clim()
            if vmin is not None:
                params["vmin"] = float(vmin)
                params["vmax"] = float(vmax)
                params["auto_scale"] = False

            # 2. Render clean thumbnail
            pixmap = None
            if hasattr(self, "current_plot_data") and self.current_plot_data is not None:
                pixmap = self.plot_canvas.render_thumbnail(self.current_plot_data, params)

            # Fallback to grab if render failed or no data
            if not pixmap or pixmap.isNull():
                pixmap = self.plot_canvas.grab()

            if not pixmap or pixmap.isNull():
                return

            # Store data
            # Ensure tab_name is present for reloading
            if "tab_name" not in params:
                params["tab_name"] = getattr(tab, "tab_name", "Analysis")

            # Construct detailed label
            try:
                peak_idx = params.get("peak_idx", 0)
                params_peak_name = "Peak"
                if hasattr(self.current_dataset.params, "active_peaks") and peak_idx < len(
                    self.current_dataset.params.active_peaks
                ):
                    peak = self.current_dataset.params.active_peaks[peak_idx]
                    params_peak_name = f"{peak.name} ({peak.miller_index})"

                meas = params.get("measurement", "Data")
                date_str = datetime.now().strftime("%y-%m-%d %H:%M:%S")
                # 3-line label
                label_text = f"{params_peak_name}\n{meas}\n{date_str}"
            except Exception:
                label_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            img_data = {"params": params, "thumbnail": pixmap, "timestamp": label_text}

            # Add to internal list with limit
            self.images_gallery.insert(0, img_data)
            while len(self.images_gallery) > 64:
                self.images_gallery.pop()

            self.update_gallery_display()

        except Exception as e:
            QMessageBox.warning(self, "Gallery Error", f"Failed to capture thumbnail: {e}")

    def update_gallery_display(self):
        """Update the gallery list widget from internal storage."""
        self.gallery_list.clear()
        for img_data in self.images_gallery:
            item = QListWidgetItem()
            item.setData(Qt.UserRole, img_data)

            if "thumbnail" in img_data and img_data["thumbnail"]:
                icon_size = QtCore.QSize(120, 80)
                thumb = img_data["thumbnail"].scaled(
                    icon_size, Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
                item.setIcon(QtGui.QIcon(thumb))
            else:
                # Fallback
                pix = QtGui.QPixmap(120, 80)
                pix.fill(QtGui.QColor("#333333"))
                item.setIcon(QtGui.QIcon(pix))

            item.setText(img_data.get("timestamp", ""))
            self.gallery_list.addItem(item)

    def set_carousel_view(self):
        """Deprecated."""
        pass

    def save_analysis_params(self):
        """Save analysis parameters to JSON."""
        current_tab = self.analysis_tabs.currentWidget()
        if not current_tab:
            return

        params = current_tab.get_params()

        # Use name from input
        name = "analysis"
        if hasattr(self, "analysis_name_input"):
            name = self.analysis_name_input.text().strip() or "analysis"

        default_name = f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Parameters", default_name, "JSON Files (*.json)"
        )

        if file_path:
            try:
                import json

                with open(file_path, "w") as f:
                    json.dump(params, f, indent=4)
                QMessageBox.information(self, "Success", f"Parameters saved to:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to save parameters:\n{e!s}")

    def load_analysis_params(self):
        """Load analysis parameters from JSON."""
        current_tab = self.analysis_tabs.currentWidget()
        if not current_tab:
            return

        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load Parameters", "", "JSON Files (*.json);;PNG Files (*.png)"
        )

        if file_path:
            try:
                import json

                params = {}
                if file_path.endswith(".json"):
                    with open(file_path) as f:
                        params = json.load(f)

                if params:
                    current_tab.apply_params(params)
                    QMessageBox.information(self, "Success", "Parameters loaded successfully.")

            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load parameters:\n{e!s}")

    def on_gallery_item_clicked(self, item):
        """Handle gallery item click - regenerate the plot with correct type and theme."""
        plot_info = item.data(Qt.UserRole)
        if plot_info:
            params = dict(plot_info["params"])  # Copy to avoid mutating stored data

            # Resolve current theme and inject into params
            theme = self.current_settings.get("theme", "system")
            if theme == "system":
                theme = ThemeManager.get_system_theme_preference()
            params["theme"] = theme

            # Route to correct plot function based on stored plot_type
            if params.get("plot_type") == "Scatterplot":
                self.plot_scatterplot(params, "preview")
            else:
                self.plot_heatmap(params, "preview")

    def draw_selection_on_current_plot(self, y_start, y_end, azimuth_start, azimuth_end):
        """Draw selection box on the current plot.

        y_start/y_end may be frame numbers or index values depending on mode.
        Convert to index values (time/depth) since that's what data.index uses.
        """
        if self.current_plot_data is not None:
            if self.use_frame_numbers_check.isChecked() and self.current_dataset:
                # Convert frame numbers → index units (time or depth)
                is_in_situ, ylabel = self._get_y_axis_info()
                if is_in_situ:
                    exposure = self._exposure_value()
                    idx_start = (y_start * exposure) / 60
                    idx_end = (y_end * exposure) / 60
                else:
                    idx_start = y_start
                    idx_end = y_end
            else:
                idx_start = y_start
                idx_end = y_end
            self.plot_canvas.draw_selection_box(
                idx_start, idx_end, azimuth_start, azimuth_end, self.current_plot_data
            )

    def update_all_tabs_with_dataset(self, dataset):
        """Update analysis panel with a new dataset."""
        # Set as current dataset
        self.current_dataset = dataset

        # Update analysis tabs
        if hasattr(self, "heatmap_tab"):
            self.heatmap_tab.update_for_dataset(dataset)
        if hasattr(self, "scatterplot_tab"):
            self.scatterplot_tab.update_for_dataset(dataset)

        # Update main UI
        self.update_ui_state()

    def run_batch_analysis(self):
        """Run automated batch analysis for all measurements and azimuth ranges."""
        if not self.current_dataset:
            QMessageBox.warning(self, "No Dataset", "Please load a dataset first.")
            return

        try:
            # Get parameters — convert to frame numbers if in time/depth mode
            y_start = self.batch_start_frame_spin.value()
            y_end = self.batch_end_frame_spin.value()

            if self.use_frame_numbers_check.isChecked():
                frame_start = int(y_start)
                frame_end = int(y_end)
            else:
                is_in_situ, ylabel = self._get_y_axis_info()
                if is_in_situ:
                    exposure = self._exposure_value()
                    frame_start = int(y_start * 60 / exposure) if exposure > 0 else 0
                    frame_end = int(y_end * 60 / exposure) if exposure > 0 else 0
                else:
                    frame_start = int(y_start)
                    frame_end = int(y_end)

            # Get azimuth ranges from UI
            if self.azimuth_range_data:
                range_info = self.azimuth_range_data
            else:
                # Default ranges if none defined
                range_info = [
                    {"name": "Range_1", "lower": -5, "upper": 5},
                    {"name": "Range_2", "lower": 85, "upper": 95},
                    {"name": "Range_3", "lower": 175, "upper": 185},
                    {"name": "Range_4", "lower": -95, "upper": -85},
                ]

            # Get all available measurements
            measurements = list(self.current_dataset.col_idx.keys())

            # Get all peaks
            n_peaks = self.current_dataset.data.shape[0]

            # Calculate total operations for progress bar
            total_operations = n_peaks * len(measurements) * len(range_info)

            # Setup progress bar
            self.batch_progress.setVisible(True)
            self.batch_progress.setMaximum(total_operations)
            self.batch_progress.setValue(0)

            # Clear previous results
            self.batch_results = []

            # Process each peak
            operation_count = 0
            for peak_idx in range(n_peaks):
                # Get peak name
                if (
                    hasattr(self.current_dataset.params, "active_peaks")
                    and self.current_dataset.params.active_peaks
                    and peak_idx < len(self.current_dataset.params.active_peaks)
                ):
                    peak_name = self.current_dataset.params.active_peaks[peak_idx].name
                    peak_miller = self.current_dataset.params.active_peaks[peak_idx].miller_index
                else:
                    peak_name = f"Unknown {peak_idx+1}"
                    peak_miller = f"hkl{peak_idx+1}"

                # Read this peak's full block once. `data` is a lazy,
                # zarr-backed dask array whose on-disk chunk spans the entire
                # measurement axis, so a per-measurement `.compute()` re-reads
                # and re-decompresses the whole peak block every iteration.
                # Reading it once and slicing in NumPy is value-identical and
                # drops N_measurements-1 redundant block reads per peak (same for
                # the loop-invariant frame/azimuth vectors). Boolean-mask cleaning
                # below always rebinds to fresh copies, so the cached arrays are
                # never mutated across measurement iterations.
                try:
                    peak_block = self.current_dataset.data[peak_idx].compute()
                    peak_frames = self.current_dataset.frame_numbers[peak_idx, :].compute()
                    peak_azimuths = self.current_dataset.azimuth_angles[peak_idx, :].compute()
                except Exception as e:
                    logger.error("Error reading peak block %s: %s", peak_name, e)
                    continue

                # Process each measurement
                for measurement in measurements:
                    try:
                        # Get measurement data (NumPy slice of the cached block)
                        measurement_idx = self.current_dataset.col_idx[measurement]
                        data_slice = peak_block[:, :, measurement_idx]
                        frames = peak_frames
                        azimuths = peak_azimuths

                        # Clean data
                        valid_az_mask = azimuths != 0
                        azimuths = azimuths[valid_az_mask]
                        data_slice = data_slice[:, valid_az_mask]

                        valid_frame_mask = frames != 0
                        if len(frames) > 0 and frames[0] == 0:
                            valid_frame_mask[0] = True
                        frames = frames[valid_frame_mask]
                        data_slice = data_slice[valid_frame_mask, :]

                        # Process each azimuth range
                        for range_data in range_info:
                            az_start = range_data["lower"]
                            az_end = range_data["upper"]
                            range_name = range_data["name"]
                            try:
                                # Extract range averages
                                avg_value = self.extract_range_average(
                                    data_slice,
                                    frames,
                                    azimuths,
                                    frame_start,
                                    frame_end,
                                    az_start,
                                    az_end,
                                )

                                # Store result
                                self.batch_results.append(
                                    {
                                        "Peak": peak_name,
                                        "Miller_Index": peak_miller,
                                        "Measurement": measurement,
                                        "Range_Name": range_name,
                                        "Azimuth_Range": f"({az_start},{az_end})",
                                        "Frame_Start": frame_start,
                                        "Frame_End": frame_end,
                                        "Average_Value": avg_value,
                                    }
                                )

                            except Exception as e:
                                logger.error(
                                    "Error processing %s-%s-%s(%s,%s): %s",
                                    peak_name,
                                    measurement,
                                    range_name,
                                    az_start,
                                    az_end,
                                    e,
                                )
                                # Store error result
                                self.batch_results.append(
                                    {
                                        "Peak": peak_name,
                                        "Miller_Index": peak_miller,
                                        "Measurement": measurement,
                                        "Range_Name": range_name,
                                        "Azimuth_Range": f"({az_start},{az_end})",
                                        "Frame_Start": frame_start,
                                        "Frame_End": frame_end,
                                        "Average_Value": f"Error: {e!s}",
                                    }
                                )

                            # Update progress
                            operation_count += 1
                            self.batch_progress.setValue(operation_count)
                            QApplication.processEvents()  # Keep UI responsive

                    except Exception as e:
                        logger.error("Error processing %s-%s: %s", peak_name, measurement, e)
                        continue

            # Update UI
            self.batch_progress.setVisible(False)
            self.batch_results_label.setText(
                f"Results: {len(self.batch_results)} entries generated"
            )
            self.export_csv_btn.setEnabled(True)

            QMessageBox.information(
                self,
                "Analysis Complete",
                f"Batch analysis complete!\n{len(self.batch_results)} entries generated.\nUse Export buttons to save results.",
            )

        except Exception as e:
            self.batch_progress.setVisible(False)
            QMessageBox.critical(self, "Analysis Error", f"Error during batch analysis:\n{e!s}")

    def extract_range_average(
        self, data_slice, frames, azimuths, frame_start, frame_end, az_start, az_end
    ):
        """Extract average value for specific frame and azimuth range."""
        # Create masks
        frame_mask = (frames >= frame_start) & (frames <= frame_end)
        azimuth_mask = (azimuths >= az_start) & (azimuths <= az_end)

        # Extract selected data
        selected_data = data_slice[frame_mask, :][:, azimuth_mask]

        if selected_data.size == 0:
            return "No data in range"

        # Calculate average (exclude zeros AND NaN). Suppressed/absent peaks are
        # NaN, and np.nan != 0 is True — so a plain "!= 0" filter would keep them
        # and poison the mean. Require finite-and-nonzero.
        valid = np.isfinite(selected_data) & (selected_data != 0)
        non_zero_data = selected_data[valid]
        if len(non_zero_data) == 0:
            return "No valid data in range"

        return float(np.mean(non_zero_data))

    def export_batch_csv(self):
        """Export batch analysis results to CSV."""
        if not self.batch_results:
            QMessageBox.warning(self, "No Results", "No batch analysis results to export.")
            return

        try:
            # Get save location
            filename, _ = QFileDialog.getSaveFileName(
                self,
                "Save Batch Analysis Results",
                f"batch_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                "CSV Files (*.csv)",
            )

            if not filename:
                return

            # Create DataFrame and save
            import pandas as pd

            df = pd.DataFrame(self.batch_results)
            df.to_csv(filename, index=False)

            QMessageBox.information(self, "Export Complete", f"Results exported to:\n{filename}")

        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Failed to export CSV:\n{e!s}")

    def export_batch_excel(self):
        """Export batch analysis results to Excel using template format."""
        if not self.batch_results:
            QMessageBox.warning(self, "No Results", "No batch analysis results to export.")
            return

        try:
            # Get save location
            filename, _ = QFileDialog.getSaveFileName(
                self,
                "Save Batch Analysis Results",
                f"batch_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                "Excel Files (*.xlsx)",
            )

            if not filename:
                return

            import openpyxl

            # Organize data by peak and measurement type
            organized_data = self._organize_batch_data_for_template()

            # Create new workbook with simple template structure
            wb = openpyxl.Workbook()
            # Remove default sheet
            if "Sheet" in wb.sheetnames:
                wb.remove(wb["Sheet"])

            # Create single data sheet
            sheet = wb.create_sheet("Batch_Analysis_Data")
            self._create_simple_template_sheet(sheet, organized_data)

            # Save the workbook
            wb.save(filename)
            wb.close()

            QMessageBox.information(
                self,
                "Export Complete",
                f"Results exported to:\n{filename}\n\nSheet created: Batch_Analysis_Data\n\nData is formatted according to your template structure.",
            )

        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Failed to export Excel:\n{e!s}")
            # Fallback to CSV if Excel export fails
            reply = QMessageBox.question(
                self, "Excel Failed", "Excel export failed. Export as CSV instead?"
            )
            if reply == QMessageBox.Yes:
                self.export_batch_csv()

    def _organize_batch_data_for_template(self):
        """Organize batch results into template-compatible structure."""
        import pandas as pd

        # Convert to DataFrame for easier manipulation
        df = pd.DataFrame(self.batch_results)

        # Organize by peak
        organized = {}

        for peak in df["Peak"].unique():
            peak_data = df[df["Peak"] == peak]
            organized[peak] = {}

            # Get Miller index for this peak
            miller_index = peak_data["Miller_Index"].iloc[0] if len(peak_data) > 0 else "hkl"
            organized[peak]["miller_index"] = miller_index

            # Organize by measurement type
            for measurement in peak_data["Measurement"].unique():
                measurement_data = peak_data[peak_data["Measurement"] == measurement]
                organized[peak][measurement] = {}

                # Organize by range name (azimuthal range)
                for _, row in measurement_data.iterrows():
                    range_name = row["Range_Name"]
                    try:
                        avg_value = float(row["Average_Value"])
                    except (ValueError, TypeError):
                        avg_value = 0.0

                    organized[peak][measurement][range_name] = avg_value

        return organized

    def _parse_range_name(self, range_name):
        """Extract base name by removing parenthetical content."""
        import re

        # Remove content in parentheses: "(-) Normal" -> "Normal"
        base_name = re.sub(r"\([^)]*\)", "", range_name).strip()
        return base_name if base_name else range_name

    def _group_ranges_by_base(self, range_list):
        """Group ranges by their base names."""
        groups = {}
        for range_name in range_list:
            base_name = self._parse_range_name(range_name)
            if base_name not in groups:
                groups[base_name] = []
            groups[base_name].append(range_name)
        return groups

    def _calculate_column_layout(self, range_list):
        """Calculate the complete column layout with data, averages, and ratios."""
        groups = self._group_ranges_by_base(range_list)
        base_names = sorted(groups.keys())  # Sort for consistent ordering

        layout = {
            "data_columns": range_list,  # Original range names
            "average_columns": [f"Avg {base}" for base in base_names],
            "ratio_columns": [],
        }

        # Create ratios
        if len(base_names) == 2:
            layout["ratio_columns"] = [f"{base_names[0]}/{base_names[1]}"]
        elif len(base_names) > 2:
            for i in range(len(base_names)):
                for j in range(i + 1, len(base_names)):
                    layout["ratio_columns"].append(f"{base_names[i]}/{base_names[j]}")

        return layout, groups

    def _create_average_formula(self, groups, base_name, current_row, range_to_col_mapping):
        """Create average formula for a base name group."""
        range_names = groups[base_name]
        col_refs = []

        for range_name in range_names:
            if range_name in range_to_col_mapping:
                col_refs.append(f"{range_to_col_mapping[range_name]}{current_row}")

        if col_refs:
            return f'=AVERAGE({",".join(col_refs)})'
        return 0

    def _create_ratio_formula(self, avg_col_mapping, ratio_name, current_row):
        """Create ratio formula between average columns."""
        parts = ratio_name.split("/")
        if len(parts) == 2:
            numerator_col = avg_col_mapping.get(f"Avg {parts[0]}")
            denominator_col = avg_col_mapping.get(f"Avg {parts[1]}")
            if numerator_col and denominator_col:
                return f"={numerator_col}{current_row}/{denominator_col}{current_row}"
        return 0

    def _create_simple_template_sheet(self, sheet, organized_data):
        """Create a simple template-formatted sheet with smart grouping and calculations."""
        from openpyxl.styles import Font, PatternFill

        # Header styling
        header_font = Font(bold=True, size=12)
        header_fill = PatternFill(start_color="E6E6FA", end_color="E6E6FA", fill_type="solid")

        # Add title and sample info
        sheet["B1"] = "Azimuthal Analysis Results"
        sheet["B1"].font = Font(bold=True, size=14)

        sheet["B2"] = "Sample:"
        if hasattr(self.current_dataset, "params") and hasattr(
            self.current_dataset.params, "sample"
        ):
            sheet["C2"] = self.current_dataset.params.sample

        # Get all range names and calculate smart layout
        all_ranges = set()
        for peak_data in organized_data.values():
            for measurement_data in peak_data.values():
                if isinstance(measurement_data, dict):
                    all_ranges.update(measurement_data.keys())

        range_list = sorted(all_ranges)
        layout, groups = self._calculate_column_layout(range_list)

        # Calculate total columns needed
        total_cols_needed = (
            len(layout["data_columns"])
            + len(layout["average_columns"])
            + len(layout["ratio_columns"])
        )
        base_cols = [
            chr(68 + i) for i in range(min(total_cols_needed, 20))
        ]  # D through X (max 20 cols)

        # Create column mappings
        col_idx = 0
        range_to_col_mapping = {}
        avg_col_mapping = {}
        ratio_col_mapping = {}

        # Map data columns
        for range_name in layout["data_columns"]:
            if col_idx < len(base_cols):
                range_to_col_mapping[range_name] = base_cols[col_idx]
                col_idx += 1

        # Map average columns
        for avg_name in layout["average_columns"]:
            if col_idx < len(base_cols):
                avg_col_mapping[avg_name] = base_cols[col_idx]
                col_idx += 1

        # Map ratio columns
        for ratio_name in layout["ratio_columns"]:
            if col_idx < len(base_cols):
                ratio_col_mapping[ratio_name] = base_cols[col_idx]
                col_idx += 1

        # Setup headers for each peak
        available_peaks = list(organized_data.keys())
        current_row = 4

        for _peak_idx, peak_name in enumerate(available_peaks):
            peak_data = organized_data[peak_name]

            # Peak header
            sheet[f"B{current_row}"] = "Peak:"
            sheet[f"B{current_row}"].font = header_font
            sheet[f"B{current_row}"].fill = header_fill

            miller_index = peak_data.get("miller_index", peak_name)
            sheet[f"C{current_row}"] = miller_index
            sheet[f"C{current_row}"].font = header_font

            # Data column headers
            for range_name in layout["data_columns"]:
                if range_name in range_to_col_mapping:
                    col = range_to_col_mapping[range_name]
                    sheet[f"{col}{current_row}"] = range_name
                    sheet[f"{col}{current_row}"].font = header_font
                    sheet[f"{col}{current_row}"].fill = header_fill

            # Average column headers
            for avg_name in layout["average_columns"]:
                if avg_name in avg_col_mapping:
                    col = avg_col_mapping[avg_name]
                    sheet[f"{col}{current_row}"] = avg_name
                    sheet[f"{col}{current_row}"].font = header_font
                    sheet[f"{col}{current_row}"].fill = header_fill

            # Ratio column headers
            for ratio_name in layout["ratio_columns"]:
                if ratio_name in ratio_col_mapping:
                    col = ratio_col_mapping[ratio_name]
                    sheet[f"{col}{current_row}"] = ratio_name
                    sheet[f"{col}{current_row}"].font = header_font
                    sheet[f"{col}{current_row}"].fill = header_fill

            current_row += 1

            # Get actual measurement names from the peak data
            measurements = []
            if peak_name in organized_data:
                measurements = [key for key in organized_data[peak_name] if key != "miller_index"]

            # Sort measurements for consistent ordering (put common ones first)
            measurement_priority = ["d", "strain", "area", "pos", "sigma", "gamma"]
            priority_measurements = [m for m in measurement_priority if m in measurements]
            other_measurements = [m for m in measurements if m not in measurement_priority]
            measurements = priority_measurements + sorted(other_measurements)

            for measurement in measurements:
                sheet[f"B{current_row}"] = measurement

                # Add data if available
                if measurement in peak_data:
                    measurement_data = peak_data[measurement]

                    # Fill data for each azimuthal range
                    for range_name in layout["data_columns"]:
                        if range_name in range_to_col_mapping and range_name in measurement_data:
                            col = range_to_col_mapping[range_name]
                            try:
                                value = float(measurement_data[range_name])
                                sheet[f"{col}{current_row}"] = value
                            except (ValueError, TypeError):
                                sheet[f"{col}{current_row}"] = 0.0

                # Fill average formulas (outside the if block)
                for avg_name in layout["average_columns"]:
                    if avg_name in avg_col_mapping:
                        col = avg_col_mapping[avg_name]
                        base_name = avg_name.replace("Avg ", "")
                        formula = self._create_average_formula(
                            groups, base_name, current_row, range_to_col_mapping
                        )
                        sheet[f"{col}{current_row}"] = formula

                # Fill ratio formulas
                for ratio_name in layout["ratio_columns"]:
                    if ratio_name in ratio_col_mapping:
                        col = ratio_col_mapping[ratio_name]
                        formula = self._create_ratio_formula(
                            avg_col_mapping, ratio_name, current_row
                        )
                        sheet[f"{col}{current_row}"] = formula

                current_row += 1

            # Add spacing between peaks
            current_row += 1

        # Auto-adjust column widths
        for col_letter in base_cols[:col_idx]:
            sheet.column_dimensions[col_letter].width = 15

    def update_ranges_display(self):
        """Update the azimuth ranges list widget display."""
        self.azimuth_ranges_list.clear()
        for range_data in self.azimuth_range_data:
            item_text = f"{range_data['name']}: ({range_data['lower']}, {range_data['upper']})°"
            self.azimuth_ranges_list.addItem(item_text)

    def add_azimuth_range(self):
        """Add a new azimuth range."""
        dialog = AzimuthRangeDialog(self)
        if dialog.exec() == QDialog.Accepted:
            range_data = dialog.get_range_data()
            self.azimuth_range_data.append(range_data)
            self.update_ranges_display()
            self.schedule_settings_save()

    def edit_azimuth_range(self):
        """Edit the selected azimuth range."""
        current_row = self.azimuth_ranges_list.currentRow()
        if current_row < 0:
            QMessageBox.warning(self, "No Selection", "Please select a range to edit.")
            return

        current_data = self.azimuth_range_data[current_row]
        dialog = AzimuthRangeDialog(self, current_data)
        if dialog.exec() == QDialog.Accepted:
            range_data = dialog.get_range_data()
            self.azimuth_range_data[current_row] = range_data
            self.update_ranges_display()
            self.schedule_settings_save()

    def delete_azimuth_range(self):
        """Delete the selected azimuth range."""
        current_row = self.azimuth_ranges_list.currentRow()
        if current_row < 0:
            QMessageBox.warning(self, "No Selection", "Please select a range to delete.")
            return

        range_data = self.azimuth_range_data[current_row]
        reply = QMessageBox.question(
            self, "Confirm Delete", f"Delete range '{range_data['name']}'?"
        )
        if reply == QMessageBox.Yes:
            self.azimuth_range_data.pop(current_row)
            self.update_ranges_display()
            self.schedule_settings_save()

    def reset_default_ranges(self):
        """Reset to the default azimuth ranges."""
        reply = QMessageBox.question(
            self,
            "Reset Ranges",
            "Reset to default azimuth ranges? This will remove all custom ranges.",
        )
        if reply == QMessageBox.Yes:
            self.azimuth_range_data = [
                {"name": "Near Loading", "lower": -5, "upper": 5},
                {"name": "Transverse 1", "lower": 85, "upper": 95},
                {"name": "Opposite Loading", "lower": 175, "upper": 185},
                {"name": "Transverse 2", "lower": -95, "upper": -85},
            ]
            self.update_ranges_display()
            self.schedule_settings_save()


class AzimuthRangeDialog(QDialog):
    """Dialog for adding or editing azimuth ranges."""

    def __init__(self, parent=None, range_data=None):
        super().__init__(parent)
        self.setWindowTitle("Define Azimuth Range")
        self.setModal(True)
        self.resize(300, 150)

        layout = QFormLayout(self)

        # Range name
        self.name_edit = QLineEdit()
        if range_data:
            self.name_edit.setText(range_data["name"])
        else:
            self.name_edit.setText("Custom Range")
        layout.addRow("Range Name:", self.name_edit)

        # Lower limit
        self.lower_spin = QDoubleSpinBox()
        self.lower_spin.setRange(-360.0, 360.0)
        self.lower_spin.setSingleStep(1.0)
        self.lower_spin.setSuffix("°")
        if range_data:
            self.lower_spin.setValue(range_data["lower"])
        else:
            self.lower_spin.setValue(-10.0)
        layout.addRow("Lower Limit:", self.lower_spin)

        # Upper limit
        self.upper_spin = QDoubleSpinBox()
        self.upper_spin.setRange(-360.0, 360.0)
        self.upper_spin.setSingleStep(1.0)
        self.upper_spin.setSuffix("°")
        if range_data:
            self.upper_spin.setValue(range_data["upper"])
        else:
            self.upper_spin.setValue(10.0)
        layout.addRow("Upper Limit:", self.upper_spin)

        # Buttons
        button_layout = QHBoxLayout()
        self.ok_btn = QPushButton("OK")
        self.ok_btn.clicked.connect(self.accept)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)

        button_layout.addWidget(self.ok_btn)
        button_layout.addWidget(self.cancel_btn)
        layout.addRow("", button_layout)

        # Validation
        self.lower_spin.valueChanged.connect(self.validate_range)
        self.upper_spin.valueChanged.connect(self.validate_range)
        self.name_edit.textChanged.connect(self.validate_range)

        self.validate_range()

    def validate_range(self):
        """Validate the range inputs and enable/disable OK button."""
        name = self.name_edit.text().strip()
        lower = self.lower_spin.value()
        upper = self.upper_spin.value()

        valid = len(name) > 0 and upper > lower
        self.ok_btn.setEnabled(valid)

        if not valid and upper <= lower:
            self.upper_spin.setStyleSheet("QDoubleSpinBox { border: 2px solid red; }")
        else:
            self.upper_spin.setStyleSheet("")

    def get_range_data(self):
        """Get the range data from the dialog."""
        return {
            "name": self.name_edit.text().strip(),
            "lower": self.lower_spin.value(),
            "upper": self.upper_spin.value(),
        }


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")  # Modern look

    window = DataAnalyzer()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
