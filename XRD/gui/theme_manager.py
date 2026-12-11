# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""Centralized light/dark theme management for the PRISMA GUI.

Provides :class:`ThemeManager`, which loads Qt stylesheets, tracks the user's
theme preference via ``QSettings``, and applies themes at the ``QApplication``
level so all windows and dialogs stay visually consistent.
"""

import os
import sys

from PySide6.QtCore import QSettings

from XRD.core.logging_config import get_logger

logger = get_logger(__name__)


class ThemeManager:
    """
    Manages application theme settings and system integration.
    Detects system dark mode preference and loads appropriate stylesheets.
    """

    @staticmethod
    def get_system_theme_preference():
        """
        Detect system theme preference (Dark/Light).
        Returns: 'dark' or 'light'
        """
        try:
            if sys.platform == "win32":
                settings = QSettings(
                    "HKEY_CURRENT_USER\\Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize",
                    QSettings.NativeFormat,
                )
                # AppsUseLightTheme: 0 = Dark, 1 = Light
                # Note: If key doesn't exist, QSettings might return 0 or None. Safest fallback is Dark for scientific tools.
                val = settings.value("AppsUseLightTheme")
                if val == 0:
                    return "dark"
                elif val == 1:
                    return "light"
            # Fallback for other OS or detection failure
            return "dark"
        except Exception as e:
            logger.error("Error detecting system theme: %s", e)
            return "dark"

    @staticmethod
    def load_stylesheet(app_or_window, mode="system"):
        """
        Load and apply the application stylesheet.
        mode: 'dark', 'light', or 'system'
        """
        try:
            # Resolve mode
            if mode == "system":
                theme_type = ThemeManager.get_system_theme_preference()
            else:
                theme_type = mode

            # Define filename
            filename = "styles_light.qss" if theme_type == "light" else "styles.qss"

            # Build candidate paths for the stylesheet file
            candidates = []

            # PyInstaller frozen exe: assets are extracted to sys._MEIPASS
            if getattr(sys, "frozen", False):
                bundle_dir = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
                candidates.append(os.path.join(bundle_dir, "XRD", "gui", "assets", filename))

            # Development: relative to this file's location
            current_dir = os.path.dirname(os.path.abspath(__file__))
            candidates.append(os.path.join(current_dir, "assets", filename))
            candidates.append(os.path.join(current_dir, "..", "assets", filename))
            candidates.append(os.path.join(os.getcwd(), "XRD", "gui", "assets", filename))

            style_path = None
            for candidate in candidates:
                if os.path.exists(candidate):
                    style_path = os.path.abspath(candidate)
                    break

            if not style_path:
                logger.warning("WARNING: Could not find styles.qss in search paths.")
                return False

            logger.info("Loading stylesheet from: %s", style_path)

            with open(style_path) as f:
                qss = f.read()

                # Apply to QApplication if passed, or QMainWindow
                app_or_window.setStyleSheet(qss)
                return True

        except Exception as e:
            logger.error("CRITICAL: Failed to load stylesheet: %s", e)
            return False
