# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
PRISMA Main Launcher
====================
Unified launcher application with tabbed interface for all PRISMA functionality.

Features:
- Tab 1: Recipe Builder - Create XRD processing recipes
- Tab 2: Data Analyzer - Visualize and analyze XRD datasets
- File menu: Workspace selection and settings
- Tools menu: Check for updates
- Help menu: About dialog and documentation
"""

import os
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QAction, QDesktopServices, QFont
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
)

# Import version
from XRD import __version__
from XRD.gui.data_analyzer import DataAnalyzer
from XRD.gui.recipe_builder import RecipeBuilder

# Import ThemeManager
from XRD.gui.theme_manager import ThemeManager
from XRD.gui.widgets.process_tab import ProcessTab

# Import utility modules
from XRD.utils.config_manager import get_config_manager
from XRD.utils.update_checker import check_for_updates


class UpdateCheckThread(QThread):
    """Background thread for checking updates without blocking GUI."""

    update_found = Signal(dict)  # Emits update info dict
    no_update = Signal()  # Emits when no update available
    error = Signal(str)  # Emits error message

    def __init__(self, force=False):
        super().__init__()
        self.force = force

    def run(self):
        """Check for updates in background."""
        try:
            update_info = check_for_updates(force=self.force)
            if update_info and update_info.get("update_available"):
                self.update_found.emit(update_info)
            else:
                self.no_update.emit()
        except Exception as e:
            self.error.emit(str(e))


class UpdateDialog(QDialog):
    """Dialog to notify user about available updates."""

    def __init__(self, update_info, parent=None):
        super().__init__(parent)
        self.update_info = update_info
        self.init_ui()

    def init_ui(self):
        """Initialize update dialog UI."""
        self.setWindowTitle("PRISMA Update Available")
        self.setModal(True)
        self.setMinimumWidth(500)

        layout = QVBoxLayout()

        # Title
        title_label = QLabel("🎉 PRISMA Update Available!")
        title_font = QFont()
        title_font.setPointSize(14)
        title_font.setBold(True)
        title_label.setFont(title_font)
        layout.addWidget(title_label)

        # Version info
        current_version = self.update_info.get("current_version", "Unknown")
        latest_version = self.update_info.get("latest_version", "Unknown")

        version_text = (
            f"<p><b>Current version:</b> {current_version}<br>"
            f"<b>Latest version:</b> {latest_version}</p>"
        )
        version_label = QLabel(version_text)
        layout.addWidget(version_label)

        # Release notes link
        release_url = self.update_info.get("release_notes_url", "")
        if release_url:
            notes_text = f'<p>View release notes:<br><a href="{release_url}">{release_url}</a></p>'
            notes_label = QLabel(notes_text)
            notes_label.setOpenExternalLinks(True)
            notes_label.setWordWrap(True)
            layout.addWidget(notes_label)

        # Download button
        download_url = self.update_info.get("download_url")
        if download_url:
            download_btn = QPushButton("Download Update")
            download_btn.clicked.connect(lambda: self.open_download(download_url))
            layout.addWidget(download_btn)

        # Buttons
        button_layout = QHBoxLayout()
        button_layout.addStretch()

        close_btn = QPushButton("Remind Me Later")
        close_btn.clicked.connect(self.accept)
        button_layout.addWidget(close_btn)

        # Opt-out checkbox handled separately if needed

        layout.addLayout(button_layout)
        self.setLayout(layout)

    def open_download(self, url):
        """Open download URL in browser."""
        from PySide6.QtCore import QUrl

        QDesktopServices.openUrl(QUrl(url))
        self.accept()


class AboutDialog(QDialog):
    """About dialog with PRISMA information."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        """Initialize about dialog UI."""
        self.setWindowTitle("About PRISMA")
        self.setModal(True)
        self.setMinimumWidth(500)

        layout = QVBoxLayout()

        # Title
        title_label = QLabel("PRISMA")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(title_label)

        # Subtitle
        subtitle_label = QLabel(
            "Parallel Refinement and Integration System<br>" "for Multi-Azimuthal Analysis"
        )
        subtitle_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(subtitle_label)

        # Version
        version_label = QLabel(f"Version {__version__}")
        version_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(version_label)

        # Description
        description = QTextBrowser()
        description.setOpenExternalLinks(True)
        description.setHtml(
            """
            <p>A Python application for processing X-ray diffraction (XRD) image data.</p>

            <p><b>Features:</b></p>
            <ul>
                <li>Recipe-based XRD data processing</li>
                <li>GSAS-II integration for peak fitting</li>
                <li>Multi-frame image support (TIFF, EDF, GE5)</li>
                <li>HPC deployment via mpi4py.futures (pure MPI)</li>
                <li>Strain analysis and visualization</li>
            </ul>

            <p><b>Authors:</b> William Gonzalez, Adrian Guzman, Luke Davenport, Cinta Lorenzo-Martin</p>

            <p><b>Links:</b></p>
            <ul>
                <li><a href="https://git.aps.anl.gov/parkjs/PRISMA">GitLab Repository</a></li>
                <li><a href="https://git.aps.anl.gov/parkjs/PRISMA/-/issues">Bug Tracker</a></li>
            </ul>

            <p><i>PRISMA uses GSAS-II for peak fitting. The Windows installer installs GSAS-II automatically; on other platforms it must be installed separately.</i></p>
        """
        )
        layout.addWidget(description)

        # Close button
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        layout.addWidget(close_btn)

        self.setLayout(layout)


class SettingsDialog(QDialog):
    """Dialog for configuring application settings."""

    def __init__(self, parent=None, current_theme="system"):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.resize(300, 150)

        layout = QVBoxLayout(self)

        # Theme Group
        theme_group = QGroupBox("Theme Selection")
        theme_layout = QVBoxLayout()

        self.theme_group = QButtonGroup(self)

        self.radio_system = QRadioButton("Match System")
        self.radio_dark = QRadioButton("Dark Mode")
        self.radio_light = QRadioButton("Light Mode")

        self.theme_group.addButton(self.radio_system, 0)
        self.theme_group.addButton(self.radio_dark, 1)
        self.theme_group.addButton(self.radio_light, 2)

        if current_theme == "system":
            self.radio_system.setChecked(True)
        elif current_theme == "light":
            self.radio_light.setChecked(True)
        else:
            self.radio_dark.setChecked(True)

        theme_layout.addWidget(self.radio_system)
        theme_layout.addWidget(self.radio_dark)
        theme_layout.addWidget(self.radio_light)
        theme_group.setLayout(theme_layout)

        layout.addWidget(theme_group)

        # Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        self.btn_ok = QPushButton("OK")
        self.btn_ok.clicked.connect(self.accept)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.reject)

        btn_layout.addWidget(self.btn_ok)
        btn_layout.addWidget(self.btn_cancel)
        layout.addLayout(btn_layout)

    def get_selected_theme(self):
        if self.radio_light.isChecked():
            return "light"
        if self.radio_dark.isChecked():
            return "dark"
        return "system"


class MainLauncher(QMainWindow):
    """
    Main PRISMA launcher window with tabbed interface.

    Provides unified access to:
    - Recipe Builder (Tab 1)
    - Data Analyzer (Tab 2)

    Plus menu bar for workspace settings and updates.
    """

    def __init__(self):
        super().__init__()
        self.config = get_config_manager()
        self.init_ui()

        # Check for workspace on first launch
        if self.config.is_first_launch():
            self.show_first_launch_wizard()

        # Check for updates (non-blocking)
        if self.config.should_check_updates():
            self.check_for_updates_background()

    def init_ui(self):
        """Initialize the user interface."""
        self.setWindowTitle(f"PRISMA v{__version__}")
        self.setMinimumSize(1200, 800)

        # Restore window geometry if available
        geometry = self.config.get_window_geometry()
        if geometry:
            self.setGeometry(geometry["x"], geometry["y"], geometry["width"], geometry["height"])
        else:
            # Center window on screen
            self.center_on_screen()

        # Create menu bar
        self.create_menu_bar()

        # Create tab widget
        self.tabs = QTabWidget()
        self.tabs.setTabPosition(QTabWidget.North)
        self.tabs.setMovable(False)

        # Set smaller font for tab bar text
        tab_font = QFont()
        tab_font.setPointSize(9)  # Smaller tab text for better visual balance
        # Size tabs for bold weight so the selected tab (rendered bold via QSS)
        # is not clipped — QTabBar computes tab widths from this widget font,
        # not the per-state ``:selected`` font.
        tab_font.setBold(True)
        self.tabs.setFont(tab_font)

        # Create tabs (simplified for now - will integrate full widgets later)
        self.create_recipe_builder_tab()
        self.create_process_tab()
        self.create_data_analyzer_tab()

        self.setCentralWidget(self.tabs)

        # Status bar
        self.statusBar().showMessage("Ready")

        # Update workspace-dependent tabs
        self.update_workspace_status()

    def center_on_screen(self):
        """Center window on screen."""
        screen = QApplication.desktop().screenGeometry()
        size = self.geometry()
        self.move((screen.width() - size.width()) // 2, (screen.height() - size.height()) // 2)

    def create_menu_bar(self):
        """Create application menu bar."""
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu("&File")

        workspace_action = QAction("Select &Workspace...", self)
        workspace_action.setShortcut("Ctrl+W")
        workspace_action.setStatusTip("Select workspace directory")
        workspace_action.triggered.connect(self.select_workspace)
        file_menu.addAction(workspace_action)

        settings_action = QAction("&Settings", self)
        settings_action.setStatusTip("Configure application settings")
        settings_action.triggered.connect(self.open_settings)
        file_menu.addAction(settings_action)

        file_menu.addSeparator()

        exit_action = QAction("E&xit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.setStatusTip("Exit application")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # Tools menu
        tools_menu = menubar.addMenu("&Tools")

        update_action = QAction("Check for &Updates", self)
        update_action.setStatusTip("Check for PRISMA updates")
        update_action.triggered.connect(self.check_for_updates_manual)
        tools_menu.addAction(update_action)

        # Help menu
        help_menu = menubar.addMenu("&Help")

        docs_action = QAction("&Documentation", self)
        docs_action.setShortcut("F1")
        docs_action.setStatusTip("Open documentation")
        docs_action.triggered.connect(self.open_documentation)
        help_menu.addAction(docs_action)

        help_menu.addSeparator()

        about_action = QAction("&About PRISMA", self)
        about_action.setStatusTip("About PRISMA")
        about_action.triggered.connect(self.show_about_dialog)
        help_menu.addAction(about_action)

    def create_recipe_builder_tab(self):
        """Create Recipe Builder tab with embedded widget."""
        from PySide6.QtWidgets import QVBoxLayout, QWidget

        # Create wrapper widget for the tab
        tab = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)  # No margins for full embedding

        # Get workspace and create RecipeBuilder with it
        workspace = self.config.get_workspace_path()
        self.recipe_builder = RecipeBuilder(workspace_path=workspace)
        recipe_widget = self.recipe_builder.centralWidget()

        # Embed the central widget in the tab
        layout.addWidget(recipe_widget)
        tab.setLayout(layout)

        self.tabs.addTab(tab, "Recipe Builder")

    def create_process_tab(self):
        """Create Process tab with embedded batch-run launcher widget."""
        from PySide6.QtWidgets import QVBoxLayout, QWidget

        # Create wrapper widget for the tab
        tab = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)  # No margins for full embedding

        # Get workspace and create ProcessTab with it
        workspace = self.config.get_workspace_path()
        self.process_tab = ProcessTab(workspace_path=workspace)

        layout.addWidget(self.process_tab)
        tab.setLayout(layout)

        self.tabs.addTab(tab, "Process")

    def create_data_analyzer_tab(self):
        """Create Data Analyzer tab with embedded widget."""
        from PySide6.QtWidgets import QVBoxLayout, QWidget

        # Create wrapper widget for the tab
        tab = QWidget()
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)  # No margins for full embedding

        # Get workspace and create DataAnalyzer with it
        workspace = self.config.get_workspace_path()
        self.data_analyzer = DataAnalyzer(workspace_path=workspace)
        analyzer_widget = self.data_analyzer.centralWidget()

        # Embed the central widget in the tab
        layout.addWidget(analyzer_widget)
        tab.setLayout(layout)

        self.tabs.addTab(tab, "Data Analyzer")

    def show_first_launch_wizard(self):
        """Show first-launch workspace setup wizard."""
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Information)
        msg.setWindowTitle("Welcome to PRISMA")
        msg.setText("Welcome to PRISMA!\n\nLet's set up your workspace directory.")
        msg.setInformativeText(
            "The workspace contains your data, processed results, and recipes.\n\n"
            "Would you like to select a workspace now?"
        )
        msg.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        msg.setDefaultButton(QMessageBox.Yes)

        result = msg.exec()

        if result == QMessageBox.Yes:
            self.select_workspace()
        else:
            # Remind user to set workspace later
            self.statusBar().showMessage(
                "Please select a workspace (File → Select Workspace)", 10000
            )

        # Mark first launch complete
        self.config.set_first_launch_complete()

    def update_workspace_status(self):
        """Update workspace-dependent UI elements."""
        workspace = self.config.get_workspace_path()

        # Update Recipe Builder with new workspace
        if hasattr(self, "recipe_builder"):
            self.recipe_builder.workspace_path = workspace
            self.recipe_builder.default_values["home_dir"] = workspace if workspace else os.getcwd()
            # Update the displayed home directory field if it exists
            if hasattr(self.recipe_builder, "home_dir_edit"):
                self.recipe_builder.home_dir_edit.setText(workspace if workspace else "")

        # Update Process tab with new workspace
        if hasattr(self, "process_tab"):
            self.process_tab.set_workspace(workspace)

        # Update Data Analyzer with new workspace
        if hasattr(self, "data_analyzer"):
            self.data_analyzer.workspace_path = workspace
            if workspace:
                self.data_analyzer.current_settings["paths"]["last_zarr_folder"] = workspace

        # Update window title to show workspace
        if workspace:
            self.setWindowTitle(f"PRISMA v{__version__} - {Path(workspace).name}")
        else:
            self.setWindowTitle(f"PRISMA v{__version__} - No Workspace")

    def open_settings(self):
        """Open settings dialog."""
        current_theme = "system"
        if hasattr(self, "data_analyzer"):
            current_theme = self.data_analyzer.current_settings.get("theme", "system")

        dialog = SettingsDialog(self, current_theme)
        if dialog.exec() == QDialog.Accepted:
            new_theme = dialog.get_selected_theme()

            QApplication.setOverrideCursor(Qt.WaitCursor)
            self.statusBar().showMessage("Applying theme...")
            QApplication.processEvents()
            try:
                # Apply global
                ThemeManager.load_stylesheet(QApplication.instance(), new_theme)

                # Update DataAnalyzer if loaded
                if hasattr(self, "data_analyzer"):
                    self.data_analyzer.current_settings["theme"] = new_theme
                    self.data_analyzer.settings_manager.save_settings(
                        self.data_analyzer.current_settings
                    )

                    # Apply local overrides
                    resolved_theme = new_theme
                    if resolved_theme == "system":
                        resolved_theme = ThemeManager.get_system_theme_preference()

                    self.data_analyzer.apply_gallery_style(resolved_theme)
                    self.data_analyzer.plot_canvas.set_theme(resolved_theme)
            finally:
                QApplication.restoreOverrideCursor()
                self.statusBar().showMessage("Ready", 3000)

    def select_workspace(self):
        """Handle workspace selection."""
        start_dir = self.config.get_workspace_path() or os.path.expanduser("~")

        # Open directory dialog
        workspace = QFileDialog.getExistingDirectory(self, "Select Workspace Directory", start_dir)

        if workspace:
            # Update configuration
            self.config.set_workspace_path(workspace)

            # Update UI (also propagates the new workspace to every embedded tab,
            # including the Data Analyzer)
            self.update_workspace_status()

    def check_for_updates_background(self):
        """Check for updates in background (non-blocking)."""
        self.update_thread = UpdateCheckThread(force=False)
        self.update_thread.update_found.connect(self.show_update_dialog)
        # Silently ignore no_update and error for background checks
        self.update_thread.start()

    def check_for_updates_manual(self):
        """Check for updates manually (user-initiated)."""
        self.statusBar().showMessage("Checking for updates...")

        self.update_thread = UpdateCheckThread(force=True)
        self.update_thread.update_found.connect(self.show_update_dialog)
        self.update_thread.no_update.connect(self.show_no_update_message)
        self.update_thread.error.connect(self.show_update_error)
        self.update_thread.start()

    def show_update_dialog(self, update_info):
        """Show update dialog when update is available."""
        dialog = UpdateDialog(update_info, self)
        dialog.exec()
        self.statusBar().showMessage("Update available!")

    def show_no_update_message(self):
        """Show message when no update is available (manual check)."""
        QMessageBox.information(
            self, "No Updates", f"PRISMA is up to date!\n\nCurrent version: {__version__}"
        )
        self.statusBar().showMessage("PRISMA is up to date")

    def show_update_error(self, error_msg):
        """Show error message if update check fails."""
        QMessageBox.warning(
            self,
            "Update Check Failed",
            f"Could not check for updates:\n\n{error_msg}\n\n"
            "Please check your internet connection.",
        )
        self.statusBar().showMessage("Update check failed")

    def open_documentation(self):
        """Open documentation in browser."""
        from PySide6.QtCore import QUrl

        docs_url = "https://git.aps.anl.gov/parkjs/PRISMA/-/blob/main/README.md"
        QDesktopServices.openUrl(QUrl(docs_url))

    def show_about_dialog(self):
        """Show about dialog."""
        dialog = AboutDialog(self)
        dialog.exec()

    def closeEvent(self, event):
        """Handle window close event - save geometry."""
        # Save window geometry
        geometry = self.geometry()
        self.config.set_window_geometry(
            geometry.x(), geometry.y(), geometry.width(), geometry.height()
        )

        event.accept()


def main():
    """Main entry point for PRISMA launcher."""
    app = QApplication(sys.argv)
    app.setApplicationName("PRISMA")
    app.setApplicationVersion(__version__)

    # Apply global theme at QApplication level
    # Respects system dark mode preference
    from XRD.gui.data_analyzer import SettingsManager
    from XRD.gui.theme_manager import ThemeManager

    # Load saved theme preference
    try:
        settings_mgr = SettingsManager()
        saved_settings = settings_mgr.load_settings()
        saved_theme = saved_settings.get("theme", "system")
    except Exception:
        saved_theme = "system"

    ThemeManager.load_stylesheet(app, saved_theme)

    launcher = MainLauncher()
    launcher.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
