# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Analysis Tab Widget
===================
Individual analysis tab with parameters and controls.
Refactored to support separate Heatmap and Scatterplot tabs.
"""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from XRD.core.logging_config import get_logger

logger = get_logger(__name__)


class BaseAnalysisTab(QWidget):
    """Base class for analysis tabs (Heatmap and Scatterplot)."""

    plotRequested = Signal(dict, str)  # Signal to generate plot
    selectionBoxRequested = Signal(
        int, int, float, float
    )  # frame_start, frame_end, az_start, az_end

    def __init__(self, tab_name="Analysis", dataset=None):
        super().__init__()
        self.tab_name = tab_name
        self.dataset = dataset
        self.current_measurement = "strain"
        self.current_peak_idx = 0
        self.setup_ui()

    def setup_ui(self):
        """Setup the common analysis tab UI."""
        # Main layout for the widget
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(10)

        # Scroll area for content
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QScrollArea.NoFrame)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        # Content widget
        self.content_widget = QWidget()
        self.content_layout = QVBoxLayout(self.content_widget)
        self.content_layout.setSpacing(12)
        self.content_layout.setContentsMargins(5, 10, 5, 10)

        # 1. Data Selection Group (Common)
        self.setup_data_group()

        # 2. Specific UI (Overridden by subclasses)
        self.setup_specific_ui()

        # 3. Range Selection Group (Common)
        self.setup_range_group()

        self.content_layout.addStretch()

        # Finalize Scroll Area
        scroll_area.setWidget(self.content_widget)
        self.main_layout.addWidget(scroll_area)

    def setup_data_group(self):
        self.data_group = QGroupBox("Data Selection")
        self.data_layout = QFormLayout()
        self.data_layout.setContentsMargins(5, 10, 5, 10)
        self.data_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        self.data_layout.setLabelAlignment(Qt.AlignLeft)

        self.measurement_combo = QComboBox()
        self.measurement_combo.addItems(["strain", "d", "area", "sigma", "gamma", "pos"])
        self.measurement_combo.setMinimumWidth(160)
        self.measurement_combo.currentTextChanged.connect(self.on_measurement_changed)

        self.peak_combo = QComboBox()
        self.peak_combo.setMinimumWidth(160)
        self.peak_combo.currentIndexChanged.connect(self.on_peak_changed)

        self.data_layout.addRow("Measurement:", self.measurement_combo)
        self.data_layout.addRow("Peak:", self.peak_combo)

        # Math Options merged here
        self.delta_check = QCheckBox("Apply delta (time-based)")
        self.delta_check.toggled.connect(self.on_delta_toggled)
        self.abs_check = QCheckBox("Apply absolute value")
        self.abs_check.toggled.connect(self.on_abs_toggled)
        self.pct_check = QCheckBox("Apply percentage (meas/ref)")
        self.pct_check.toggled.connect(self.on_pct_toggled)

        math_layout = QVBoxLayout()
        math_layout.setSpacing(4)
        math_layout.addWidget(self.delta_check)
        math_layout.addWidget(self.abs_check)
        math_layout.addWidget(self.pct_check)

        # Full-span row (no label column) so the long self-describing checkbox
        # labels are not clipped inside the narrow field column.
        self.data_layout.addRow(math_layout)

        # Sliding Average
        self.sliding_avg_check = QCheckBox("Sliding Average")
        self.sliding_avg_check.setChecked(False)
        self.sliding_avg_check.setToolTip(
            "Apply rolling average across frames (temporal smoothing)."
        )

        self.sliding_avg_spin = QSpinBox()
        self.sliding_avg_spin.setRange(2, 100)
        self.sliding_avg_spin.setValue(5)
        self.sliding_avg_spin.setEnabled(False)
        self.sliding_avg_spin.setMaximumWidth(80)
        self.sliding_avg_spin.setToolTip("Window size for the sliding average.")

        self.sliding_avg_check.toggled.connect(self.sliding_avg_spin.setEnabled)

        avg_layout = QHBoxLayout()
        avg_layout.setSpacing(8)
        avg_layout.addWidget(self.sliding_avg_check)
        avg_layout.addWidget(QLabel("Window:"))
        avg_layout.addWidget(self.sliding_avg_spin)
        avg_layout.addStretch()

        self.data_layout.addRow(avg_layout)

        self.data_group.setLayout(self.data_layout)
        self.content_layout.addWidget(self.data_group)

    def setup_range_group(self):
        range_group = QGroupBox("Frame/Time Range")
        range_layout = QVBoxLayout()
        range_layout.setSpacing(12)
        range_layout.setContentsMargins(5, 10, 5, 10)

        self.range_button_group = QButtonGroup()

        self.full_range_radio = QRadioButton("Full Dataset")
        self.full_range_radio.setChecked(True)
        self.time_range_radio = QRadioButton("Time Range")
        self.frame_range_radio = QRadioButton("Frame Range")

        self.range_button_group.addButton(self.full_range_radio, 0)
        self.range_button_group.addButton(self.time_range_radio, 1)
        self.range_button_group.addButton(self.frame_range_radio, 2)
        self.range_button_group.buttonClicked.connect(self.on_range_type_changed)

        # Range Inputs
        self.start_time_spin = QDoubleSpinBox()
        self.start_time_spin.setRange(0.0, 999.0)
        self.start_time_spin.setValue(0.0)
        self.start_time_spin.setEnabled(False)
        self.start_time_spin.setMaximumWidth(80)

        self.end_time_spin = QDoubleSpinBox()
        self.end_time_spin.setRange(0.0, 999.0)
        self.end_time_spin.setValue(10.0)
        self.end_time_spin.setEnabled(False)
        self.end_time_spin.setMaximumWidth(80)

        self.start_frame_spin = QSpinBox()
        self.start_frame_spin.setRange(0, 999999)
        self.start_frame_spin.setEnabled(False)
        self.start_frame_spin.setMaximumWidth(80)

        self.end_frame_spin = QSpinBox()
        self.end_frame_spin.setRange(0, 999999)
        self.end_frame_spin.setValue(1000)
        self.end_frame_spin.setEnabled(False)
        self.end_frame_spin.setMaximumWidth(80)

        self.auto_detect_btn = QPushButton("Auto-detect")
        self.auto_detect_btn.clicked.connect(self.auto_detect_range)
        self.auto_detect_btn.setEnabled(False)

        # Layout Construction
        range_layout.addWidget(self.full_range_radio)

        # Time Section
        time_container = QWidget()
        time_layout = QHBoxLayout(time_container)
        time_layout.setContentsMargins(20, 0, 0, 0)  # Indent inputs
        time_layout.addWidget(QLabel("Start:"))
        time_layout.addWidget(self.start_time_spin)
        time_layout.addWidget(QLabel("End:"))
        time_layout.addWidget(self.end_time_spin)
        time_layout.addStretch()

        range_layout.addWidget(self.time_range_radio)
        range_layout.addWidget(time_container)

        # Frame Section
        frame_container = QWidget()
        frame_layout = QHBoxLayout(frame_container)
        frame_layout.setContentsMargins(20, 0, 0, 0)  # Indent inputs
        frame_layout.addWidget(QLabel("Start:"))
        frame_layout.addWidget(self.start_frame_spin)
        frame_layout.addWidget(QLabel("End:"))
        frame_layout.addWidget(self.end_frame_spin)
        frame_layout.addStretch()

        range_layout.addWidget(self.frame_range_radio)
        range_layout.addWidget(frame_container)

        range_layout.addWidget(self.auto_detect_btn)

        range_group.setLayout(range_layout)
        self.content_layout.addWidget(range_group)

    def setup_specific_ui(self):
        """Override to add specific UI elements."""
        pass

    def update_for_dataset(self, dataset):
        """Update tab for new dataset."""
        self.dataset = dataset
        if dataset:
            self.peak_combo.clear()
            if hasattr(dataset.params, "active_peaks") and dataset.params.active_peaks:
                logger.info("Populating peak combo with metadata peaks:")
                for i, peak in enumerate(dataset.params.active_peaks):
                    logger.info(
                        "  Combo Index %s: %s (%s) at %s",
                        i,
                        peak.name,
                        peak.miller_index,
                        peak.position,
                    )
                    self.peak_combo.addItem(f"{peak.name} ({peak.miller_index})", i)
            else:
                n_peaks = dataset.data.shape[0] if dataset.data is not None else 3
                for i in range(n_peaks):
                    self.peak_combo.addItem(f"Unknown {i+1} (hkl{i+1})", i)

            # Dynamically populate measurement dropdown from dataset columns
            if hasattr(dataset, "measurement_cols") and dataset.measurement_cols:
                self.measurement_combo.blockSignals(True)
                prev = self.measurement_combo.currentText()
                self.measurement_combo.clear()
                base_cols = [
                    col
                    for col in dataset.measurement_cols
                    if not col.startswith(("delta ", "abs ", "pct "))
                ]
                self.measurement_combo.addItems(base_cols)
                idx = self.measurement_combo.findText(prev)
                if idx >= 0:
                    self.measurement_combo.setCurrentIndex(idx)
                self.measurement_combo.blockSignals(False)

            # Trigger limit update (if applicable)
            if hasattr(self, "update_spinbox_limits"):
                self.update_spinbox_limits()

        self.log_exposure_debug()

    def on_measurement_changed(self):
        self.update_current_measurement()
        if hasattr(self, "update_spinbox_limits"):
            self.update_spinbox_limits()

    def on_peak_changed(self):
        self.current_peak_idx = self.peak_combo.currentData() or 0

    def on_range_type_changed(self, button):
        range_type = self.range_button_group.checkedId()
        if range_type == 0:  # Full Range
            self.start_time_spin.setEnabled(False)
            self.end_time_spin.setEnabled(False)
            self.start_frame_spin.setEnabled(False)
            self.end_frame_spin.setEnabled(False)
            self.auto_detect_btn.setEnabled(False)
        elif range_type == 1:  # Time Range
            self.start_time_spin.setEnabled(True)
            self.end_time_spin.setEnabled(True)
            self.start_frame_spin.setEnabled(False)
            self.end_frame_spin.setEnabled(False)
            self.auto_detect_btn.setEnabled(True)
        elif range_type == 2:  # Frame Range
            self.start_time_spin.setEnabled(False)
            self.end_time_spin.setEnabled(False)
            self.start_frame_spin.setEnabled(True)
            self.end_frame_spin.setEnabled(True)
            self.auto_detect_btn.setEnabled(True)

    def on_delta_toggled(self, checked):
        if checked:
            if self.abs_check.isChecked():
                self.abs_check.setChecked(False)
            if self.pct_check.isChecked():
                self.pct_check.setChecked(False)
        self.update_current_measurement()

    def on_abs_toggled(self, checked):
        if checked:
            if self.delta_check.isChecked():
                self.delta_check.setChecked(False)
            if self.pct_check.isChecked():
                self.pct_check.setChecked(False)
        self.update_current_measurement()

    def on_pct_toggled(self, checked):
        if checked:
            if self.delta_check.isChecked():
                self.delta_check.setChecked(False)
            if self.abs_check.isChecked():
                self.abs_check.setChecked(False)
        self.update_current_measurement()

    def update_current_measurement(self):
        base = self.measurement_combo.currentText()
        if self.delta_check.isChecked():
            self.current_measurement = f"delta {base}"
        elif self.abs_check.isChecked():
            self.current_measurement = f"abs {base}"
        elif self.pct_check.isChecked():
            self.current_measurement = f"pct {base}"
        else:
            self.current_measurement = base

    def get_common_params(self):
        """Get common parameters."""
        range_id = self.range_button_group.checkedId()
        range_types = ["full", "time", "frame"]

        return {
            "measurement": self.current_measurement,
            "peak_idx": self.peak_combo.currentData(),
            "delta": self.delta_check.isChecked(),
            "abs": self.abs_check.isChecked(),
            "pct": self.pct_check.isChecked(),
            "range_type": range_types[range_id] if 0 <= range_id < 3 else "full",
            "start_time": self.start_time_spin.value(),
            "end_time": self.end_time_spin.value(),
            "start_frame": self.start_frame_spin.value(),
            "end_frame": self.end_frame_spin.value(),
            "show_frame_ticks": False,  # Controlled by global toggle in DataAnalyzer
            "sliding_avg": self.sliding_avg_check.isChecked(),
            "sliding_avg_window": self.sliding_avg_spin.value(),
        }

    def apply_common_params(self, params):
        if "measurement" in params:
            self.measurement_combo.setCurrentText(params["measurement"])

        if "delta" in params:
            self.delta_check.setChecked(bool(params["delta"]))
        if "abs" in params:
            self.abs_check.setChecked(bool(params["abs"]))
        if "pct" in params:
            self.pct_check.setChecked(bool(params["pct"]))

        if "range_type" in params:
            rtype = params["range_type"]
            if rtype == "full":
                self.full_range_radio.setChecked(True)
            elif rtype == "time":
                self.time_range_radio.setChecked(True)
            elif rtype == "frame":
                self.frame_range_radio.setChecked(True)
            self.on_range_type_changed(None)

        if "start_time" in params:
            self.start_time_spin.setValue(float(params["start_time"]))
        if "end_time" in params:
            self.end_time_spin.setValue(float(params["end_time"]))
        if "start_frame" in params:
            self.start_frame_spin.setValue(int(params["start_frame"]))
        if "end_frame" in params:
            self.end_frame_spin.setValue(int(params["end_frame"]))
        # show_frame_ticks now controlled by global toggle in DataAnalyzer
        if "sliding_avg" in params:
            self.sliding_avg_check.setChecked(bool(params["sliding_avg"]))
        if "sliding_avg_window" in params:
            self.sliding_avg_spin.setValue(int(params["sliding_avg_window"]))

    # Helper methods (copied from original)
    def time_to_frame(self, time_minutes):
        exposure = 1.0
        if self.dataset and hasattr(self.dataset, "params"):
            try:
                exposure = float(self.dataset.params.exposure)
            except (ValueError, TypeError, AttributeError):
                exposure = 1.0
        if exposure <= 0:
            exposure = 1.0
        return int(time_minutes * 60 / exposure)

    def frame_to_time(self, frame_number):
        exposure = 1.0
        if self.dataset and hasattr(self.dataset, "params"):
            try:
                exposure = float(self.dataset.params.exposure)
            except (ValueError, TypeError, AttributeError):
                exposure = 1.0
        if exposure <= 0:
            exposure = 1.0
        return (frame_number * exposure) / 60

    def log_exposure_debug(self):
        if self.dataset and hasattr(self.dataset, "params"):
            try:
                exp = self.dataset.params.exposure
                logger.debug("DEBUG: Dataset Exposure: %s (type: %s)", exp, type(exp))
            except Exception as e:
                logger.debug("DEBUG: Could not read exposure: %s", e)
        else:
            logger.debug("DEBUG: No dataset or params loaded.")

    def get_dataset_frame_bounds(self):
        if not self.dataset:
            return 0, 1000
        try:
            peak_idx = self.current_peak_idx
            frames = self.dataset.frame_numbers[peak_idx, :].compute()
            valid_frames = frames[frames != 0]
            if len(valid_frames) == 0:
                return 0, 1000
            return int(valid_frames.min()), int(valid_frames.max())
        except Exception:
            return 0, 1000

    def get_dataset_time_bounds(self):
        min_frame, max_frame = self.get_dataset_frame_bounds()
        min_time = self.frame_to_time(min_frame)
        max_time = self.frame_to_time(max_frame)
        return min_time, max_time

    def clamp_value(self, value, min_val, max_val):
        return max(min_val, min(value, max_val))

    def validate_and_clamp_range(self, start_val, end_val, min_val, max_val, value_type="value"):
        original_start, original_end = start_val, end_val
        start_clamped = self.clamp_value(start_val, min_val, max_val)
        end_clamped = self.clamp_value(end_val, min_val, max_val)
        if start_clamped > end_clamped:
            start_clamped, end_clamped = end_clamped, start_clamped

        adjustments = []
        if original_start != start_clamped:
            if original_start < min_val:
                adjustments.append(f"Start {value_type} {original_start:.2f} was too low")
            elif original_start > max_val:
                adjustments.append(f"Start {value_type} {original_start:.2f} was too high")
        if original_end != end_clamped:
            if original_end < min_val:
                adjustments.append(f"End {value_type} {original_end:.2f} was too low")
            elif original_end > max_val:
                adjustments.append(f"End {value_type} {original_end:.2f} was too high")
        if original_start > original_end:
            adjustments.append(f"Start/end {value_type} values were swapped")

        if adjustments:
            message = "Range values adjusted:\n" + "\n".join(adjustments)
            QMessageBox.information(self, "Range Adjusted", message)

        return start_clamped, end_clamped

    def auto_detect_range(self):
        if not self.dataset:
            QMessageBox.warning(self, "No Dataset", "Please load a dataset first.")
            return

        try:
            peak_idx = self.current_peak_idx
            frames = self.dataset.frame_numbers[peak_idx, :].compute()
            valid_mask = frames != 0
            if len(frames) > 0 and frames[0] == 0:
                valid_mask[0] = True
            valid_frames = frames[valid_mask]

            if len(valid_frames) == 0:
                QMessageBox.warning(self, "No Valid Frames", "No valid frames found.")
                return

            min_frame = int(valid_frames.min())
            max_frame = int(valid_frames.max())
            range_type = self.range_button_group.checkedId()

            if range_type == 1:  # Time
                min_time = self.frame_to_time(min_frame)
                max_time = self.frame_to_time(max_frame)
                self.start_time_spin.setValue(min_time)
                self.end_time_spin.setValue(max_time)
                self.start_time_spin.setRange(0, max_time)
                self.end_time_spin.setRange(0, max_time)
            elif range_type == 2:  # Frame
                self.start_frame_spin.setValue(min_frame)
                self.end_frame_spin.setValue(max_frame)
                self.start_frame_spin.setRange(min_frame, max_frame)
                self.end_frame_spin.setRange(min_frame, max_frame)

        except Exception as e:
            QMessageBox.warning(self, "Auto-detect Error", f"Could not auto-detect range: {e!s}")

    def request_preview(self):
        if self.dataset:
            params = self.get_params()
            params["tab_name"] = self.tab_name
            self.plotRequested.emit(params, "preview")

    def request_generation(self):
        if self.dataset:
            params = self.get_params()
            params["tab_name"] = self.tab_name
            self.plotRequested.emit(params, "generate")


class HeatmapTab(BaseAnalysisTab):
    """Features Heatmap graph controls (Visualization, Graphing Mode)."""

    def setup_specific_ui(self):
        # Add Graphing Mode to Data Selection Group
        self.graphing_mode_combo = QComboBox()
        self.graphing_mode_combo.addItems(["Standard", "Robust", "Robust L.L.", "Standard L.L."])
        self.graphing_mode_combo.setMinimumWidth(160)

        self.data_layout.insertRow(2, "Mode:", self.graphing_mode_combo)  # Insert after Peak

        # Add Visualization Group
        viz_group = QGroupBox("Visualization")
        viz_layout = QFormLayout()
        viz_layout.setFieldGrowthPolicy(QFormLayout.FieldsStayAtSizeHint)

        self.colormap_combo = QComboBox()
        self.colormap_combo.addItems(
            ["icefire", "viridis", "plasma", "inferno", "coolwarm", "RdBu_r"]
        )
        self.colormap_combo.setMinimumWidth(150)

        self.vmin_spin = QDoubleSpinBox()
        self.vmin_spin.setRange(-1e9, 1e9)
        self.vmin_spin.setSingleStep(0.001)
        self.vmin_spin.setDecimals(4)
        self.vmin_spin.setValue(-0.005)
        self.vmin_spin.setMaximumWidth(120)

        self.vmax_spin = QDoubleSpinBox()
        self.vmax_spin.setRange(-1e9, 1e9)
        self.vmax_spin.setSingleStep(0.001)
        self.vmax_spin.setDecimals(4)
        self.vmax_spin.setValue(0.005)
        self.vmax_spin.setMaximumWidth(120)

        self.auto_scale_check = QCheckBox()
        self.auto_scale_check.setChecked(True)
        self.auto_scale_check.toggled.connect(self.on_auto_scale_toggled)

        viz_layout.addRow("Colormap:", self.colormap_combo)
        viz_layout.addRow("Min Value:", self.vmin_spin)
        viz_layout.addRow("Max Value:", self.vmax_spin)
        viz_layout.addRow("Auto Scale:", self.auto_scale_check)

        viz_group.setLayout(viz_layout)
        self.content_layout.addWidget(viz_group)

        # Add Azimuth Range Selection (Consistent with Scatterplot)
        az_group = QGroupBox("Azimuth Range")
        az_layout = QHBoxLayout()
        az_layout.setContentsMargins(5, 10, 5, 10)

        self.azimuth_start_spin = QDoubleSpinBox()
        self.azimuth_start_spin.setRange(-360, 360)
        self.azimuth_start_spin.setValue(-180)
        self.azimuth_start_spin.setSuffix("°")
        self.azimuth_start_spin.setMaximumWidth(90)

        self.azimuth_end_spin = QDoubleSpinBox()
        self.azimuth_end_spin.setRange(-360, 360)
        self.azimuth_end_spin.setValue(180)
        self.azimuth_end_spin.setSuffix("°")
        self.azimuth_end_spin.setMaximumWidth(90)

        az_layout.addWidget(QLabel("Min:"))
        az_layout.addWidget(self.azimuth_start_spin)
        az_layout.addWidget(QLabel("Max:"))
        az_layout.addWidget(self.azimuth_end_spin)
        az_layout.addStretch()

        az_group.setLayout(az_layout)
        self.content_layout.addWidget(az_group)

    def on_auto_scale_toggled(self, checked):
        self.vmin_spin.setEnabled(not checked)
        self.vmax_spin.setEnabled(not checked)

    def update_spinbox_limits(self):
        """Update SpinBox limits and step size based on measurement type."""
        measurement = self.measurement_combo.currentText().lower()
        if hasattr(self, "vmin_spin"):  # Ensure initialized
            if "area" in measurement:
                self.vmin_spin.setDecimals(1)
                self.vmax_spin.setDecimals(1)
                self.vmin_spin.setSingleStep(10.0)
                self.vmax_spin.setSingleStep(10.0)
                if self.auto_scale_check.isChecked():
                    self.vmin_spin.setValue(0)
                    self.vmax_spin.setValue(1000)
            elif "strain" in measurement:
                self.vmin_spin.setDecimals(5)
                self.vmax_spin.setDecimals(5)
                self.vmin_spin.setSingleStep(0.0001)
                self.vmax_spin.setSingleStep(0.0001)
            else:
                self.vmin_spin.setDecimals(4)
                self.vmax_spin.setDecimals(4)
                self.vmin_spin.setSingleStep(0.01)
                self.vmax_spin.setSingleStep(0.01)

    def get_params(self):
        params = self.get_common_params()
        params.update(
            {
                "plot_type": "Heatmap",
                "mode": self.graphing_mode_combo.currentText(),
                "colormap": self.colormap_combo.currentText(),
                "vmin": self.vmin_spin.value(),
                "vmax": self.vmax_spin.value(),
                "auto_scale": self.auto_scale_check.isChecked(),
                "azimuth_start": self.azimuth_start_spin.value(),
                "azimuth_end": self.azimuth_end_spin.value(),
            }
        )
        return params

    def apply_params(self, params):
        self.apply_common_params(params)
        if "mode" in params:
            self.graphing_mode_combo.setCurrentText(params["mode"])
        if "colormap" in params:
            self.colormap_combo.setCurrentText(params["colormap"])
        if "vmin" in params:
            self.vmin_spin.setValue(float(params["vmin"]))
        if "vmax" in params:
            self.vmax_spin.setValue(float(params["vmax"]))
        if "auto_scale" in params:
            self.auto_scale_check.setChecked(bool(params["auto_scale"]))
        if "azimuth_start" in params:
            self.azimuth_start_spin.setValue(float(params["azimuth_start"]))
        if "azimuth_end" in params:
            self.azimuth_end_spin.setValue(float(params["azimuth_end"]))


class ScatterplotTab(BaseAnalysisTab):
    """Features Scatterplot (1D) controls. Simplified UI."""

    def setup_specific_ui(self):
        # Data display toggles (can show both simultaneously)
        self.show_avg_check = QCheckBox("Average (Mean)")
        self.show_avg_check.setChecked(True)
        self.show_raw_check = QCheckBox("Raw Data")
        self.show_raw_check.setChecked(False)

        mode_layout = QHBoxLayout()
        mode_layout.setSpacing(12)
        mode_layout.addWidget(self.show_avg_check)
        mode_layout.addWidget(self.show_raw_check)
        mode_layout.addStretch()

        # Robust/Outlier Toggle
        self.outlier_check = QCheckBox("Remove Outliers (Robust)")
        self.outlier_check.setChecked(False)
        self.outlier_check.setToolTip(
            "Apply IQR filtering to remove statistical outliers before plotting."
        )

        # Full-span rows (no label column) so the self-describing checkbox
        # labels are not clipped inside the narrow field column.
        self.data_layout.insertRow(2, mode_layout)
        self.data_layout.insertRow(3, self.outlier_check)

        # Value Limits Group (Y-axis clamping, mirrors HeatmapTab vmin/vmax)
        lim_group = QGroupBox("Value Limits")
        lim_layout = QFormLayout()
        lim_layout.setFieldGrowthPolicy(QFormLayout.FieldsStayAtSizeHint)

        self.ymin_spin = QDoubleSpinBox()
        self.ymin_spin.setRange(-1e9, 1e9)
        self.ymin_spin.setSingleStep(0.001)
        self.ymin_spin.setDecimals(4)
        self.ymin_spin.setValue(-0.005)
        self.ymin_spin.setMaximumWidth(120)

        self.ymax_spin = QDoubleSpinBox()
        self.ymax_spin.setRange(-1e9, 1e9)
        self.ymax_spin.setSingleStep(0.001)
        self.ymax_spin.setDecimals(4)
        self.ymax_spin.setValue(0.005)
        self.ymax_spin.setMaximumWidth(120)

        self.auto_scale_check = QCheckBox()
        self.auto_scale_check.setChecked(True)
        self.auto_scale_check.toggled.connect(self.on_auto_scale_toggled)

        lim_layout.addRow("Min Value:", self.ymin_spin)
        lim_layout.addRow("Max Value:", self.ymax_spin)
        lim_layout.addRow("Auto Scale:", self.auto_scale_check)

        lim_group.setLayout(lim_layout)
        self.content_layout.addWidget(lim_group)

        # Disable spinboxes by default (auto scale is on)
        self.ymin_spin.setEnabled(False)
        self.ymax_spin.setEnabled(False)

        # Add Azimuth Range Selection (matching HeatmapTab pattern)
        az_group = QGroupBox("Azimuth Range")
        az_layout = QHBoxLayout()
        az_layout.setContentsMargins(5, 10, 5, 10)

        self.azimuth_start_spin = QDoubleSpinBox()
        self.azimuth_start_spin.setRange(-360, 360)
        self.azimuth_start_spin.setValue(-180)
        self.azimuth_start_spin.setSuffix("°")
        self.azimuth_start_spin.setMaximumWidth(90)

        self.azimuth_end_spin = QDoubleSpinBox()
        self.azimuth_end_spin.setRange(-360, 360)
        self.azimuth_end_spin.setValue(180)
        self.azimuth_end_spin.setSuffix("°")
        self.azimuth_end_spin.setMaximumWidth(90)

        az_layout.addWidget(QLabel("Min:"))
        az_layout.addWidget(self.azimuth_start_spin)
        az_layout.addWidget(QLabel("Max:"))
        az_layout.addWidget(self.azimuth_end_spin)
        az_layout.addStretch()

        az_group.setLayout(az_layout)
        self.content_layout.addWidget(az_group)

    def on_auto_scale_toggled(self, checked):
        self.ymin_spin.setEnabled(not checked)
        self.ymax_spin.setEnabled(not checked)

    def update_spinbox_limits(self):
        """Update SpinBox limits and step size based on measurement type."""
        measurement = self.measurement_combo.currentText().lower()
        if hasattr(self, "ymin_spin"):
            if "area" in measurement:
                self.ymin_spin.setDecimals(1)
                self.ymax_spin.setDecimals(1)
                self.ymin_spin.setSingleStep(10.0)
                self.ymax_spin.setSingleStep(10.0)
            elif "strain" in measurement:
                self.ymin_spin.setDecimals(5)
                self.ymax_spin.setDecimals(5)
                self.ymin_spin.setSingleStep(0.0001)
                self.ymax_spin.setSingleStep(0.0001)
            else:
                self.ymin_spin.setDecimals(4)
                self.ymax_spin.setDecimals(4)
                self.ymin_spin.setSingleStep(0.01)
                self.ymax_spin.setSingleStep(0.01)

    def get_params(self):
        params = self.get_common_params()
        params.update(
            {
                "plot_type": "Scatterplot",
                "show_avg": self.show_avg_check.isChecked(),
                "show_raw": self.show_raw_check.isChecked(),
                "remove_outliers": self.outlier_check.isChecked(),
                "azimuth_start": self.azimuth_start_spin.value(),
                "azimuth_end": self.azimuth_end_spin.value(),
                "ymin": self.ymin_spin.value(),
                "ymax": self.ymax_spin.value(),
                "auto_scale": self.auto_scale_check.isChecked(),
                "colormap": "viridis",  # Ignored but prevents crashes
                "vmin": 0,
                "vmax": 0,
            }
        )
        return params

    def apply_params(self, params):
        self.apply_common_params(params)
        if "show_avg" in params:
            self.show_avg_check.setChecked(bool(params["show_avg"]))
        if "show_raw" in params:
            self.show_raw_check.setChecked(bool(params["show_raw"]))
        if "remove_outliers" in params:
            self.outlier_check.setChecked(bool(params["remove_outliers"]))
        if "azimuth_start" in params:
            self.azimuth_start_spin.setValue(params["azimuth_start"])
        if "azimuth_end" in params:
            self.azimuth_end_spin.setValue(params["azimuth_end"])
        if "ymin" in params:
            self.ymin_spin.setValue(float(params["ymin"]))
        if "ymax" in params:
            self.ymax_spin.setValue(float(params["ymax"]))
        if "auto_scale" in params:
            self.auto_scale_check.setChecked(bool(params["auto_scale"]))


# Alias for backward compatibility if needed, though we will update DataAnalyzer
AnalysisTab = HeatmapTab
