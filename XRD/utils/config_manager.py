# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Configuration Manager
=====================
Centralized user settings and preferences management for PRISMA.

Handles:
- Workspace directory selection
- GSAS-II installation path
- Update check preferences
- GUI settings and preferences

Settings are stored in ~/.prisma/config.json
"""

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Default configuration values
DEFAULT_CONFIG = {
    "workspace_path": None,  # Will be set on first launch
    "gsas_path": None,  # GSAS-II installation directory
    "check_updates": True,  # Enable auto-update checks
    "last_update_check": None,  # ISO timestamp of last update check
    "show_update_notifications": True,  # Show update notification dialogs
    "window_geometry": None,  # Main window position/size (saved as dict)
    "recent_recipes": [],  # List of recently opened recipe files
    "max_recent_recipes": 10,  # Maximum number of recent recipes to track
    "theme": "default",  # GUI theme (future use)
    "first_launch": True,  # Flag for first-time setup wizard
    # --- Process tab: run mode + local runtime ---
    "run_mode": "local",  # Last-used Process-tab backend: "local" | "remote"
    "local_workers": None,  # Local ProcessPool size (None = auto: cpu_count-1)
    # --- Remote HPC (Globus one-click). Beta users paste flow_id + local_collection;
    #     the rest are usually baked into the deployed Flow but overridable here. ---
    "globus_flow_id": None,  # Deployed PRISMA Globus Flow UUID (beta pastes this)
    "globus_local_collection": None,  # User's Globus Connect Personal collection UUID
    "globus_endpoint_id": None,  # (advanced) Compute endpoint UUID; usually flow-baked
    "globus_dest_collection": None,  # (advanced) eagle guest collection UUID; flow-baked
    "remote_home_dir": None,  # Remote workspace root on Crux (e.g. /eagle/<proj>/...)
    "remote_project_allocation": None,  # PBS -A allocation; usually flow-baked
    "remote_num_nodes": 4,  # Allocation slider default: nodes
    "remote_workers_per_node": 64,  # Allocation slider default: MPI ranks per node
    "remote_walltime_hours": 2,  # Allocation slider default: walltime (hours)
    "remote_transport": "direct",  # "direct" (maintainer single-user endpoint) | "flow" (beta MEP)
    "last_flow_run_id": None,  # Most recent flow run id (resume polling after restart)
}


class ConfigManager:
    """
    Manages user configuration and preferences.

    Configuration is stored in JSON format at ~/.prisma/config.json
    Provides thread-safe access to settings.
    """

    def __init__(self, config_path: str | None = None):
        """
        Initialize configuration manager.

        Args:
            config_path: Custom path to config file (default: ~/.prisma/config.json)
        """
        if config_path is None:
            config_dir = Path.home() / ".prisma"
            config_dir.mkdir(parents=True, exist_ok=True)
            config_path = config_dir / "config.json"

        self.config_path = Path(config_path)
        self.config = self._load_config()

    def _load_config(self) -> dict[str, Any]:
        """
        Load configuration from file.

        Returns:
            Dictionary of configuration settings

        If file doesn't exist or is invalid, returns default configuration.
        """
        if not self.config_path.exists():
            logger.info(f"No config file found, creating default at {self.config_path}")
            return DEFAULT_CONFIG.copy()

        try:
            with open(self.config_path) as f:
                loaded_config = json.load(f)

            # Merge with defaults to ensure all keys exist
            config = DEFAULT_CONFIG.copy()
            config.update(loaded_config)

            logger.info(f"Loaded configuration from {self.config_path}")
            return config

        except (OSError, json.JSONDecodeError) as e:
            logger.error(f"Error loading config file: {e}. Using defaults.")
            return DEFAULT_CONFIG.copy()

    def save_config(self) -> bool:
        """
        Save current configuration to file.

        Returns:
            True if save successful, False otherwise
        """
        try:
            # Ensure directory exists
            self.config_path.parent.mkdir(parents=True, exist_ok=True)

            # Write config with pretty formatting
            with open(self.config_path, "w") as f:
                json.dump(self.config, f, indent=2)

            logger.debug(f"Configuration saved to {self.config_path}")
            return True

        except OSError as e:
            logger.error(f"Error saving config file: {e}")
            return False

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value.

        Args:
            key: Configuration key
            default: Default value if key doesn't exist

        Returns:
            Configuration value or default
        """
        return self.config.get(key, default)

    def set(self, key: str, value: Any, save: bool = True) -> bool:
        """
        Set configuration value.

        Args:
            key: Configuration key
            value: New value
            save: Automatically save config to file (default: True)

        Returns:
            True if successful
        """
        self.config[key] = value

        if save:
            return self.save_config()
        return True

    def get_workspace_path(self) -> str | None:
        """
        Get configured workspace directory path.

        Returns:
            Workspace path or None if not configured
        """
        return self.config.get("workspace_path")

    def set_workspace_path(self, path: str, save: bool = True) -> bool:
        """
        Set workspace directory path.

        Args:
            path: Absolute path to workspace directory
            save: Automatically save config (default: True)

        Returns:
            True if successful
        """
        # Convert to absolute path
        abs_path = os.path.abspath(path)

        self.config["workspace_path"] = abs_path
        logger.info(f"Workspace set to: {abs_path}")

        if save:
            return self.save_config()
        return True

    def get_gsas_path(self) -> str | None:
        """
        Get GSAS-II installation directory path.

        Returns:
            GSAS-II path or None if not configured
        """
        return self.config.get("gsas_path")

    def set_gsas_path(self, path: str, save: bool = True) -> bool:
        """
        Set GSAS-II installation directory.

        Args:
            path: Absolute path to GSAS-II directory
            save: Automatically save config (default: True)

        Returns:
            True if successful
        """
        abs_path = os.path.abspath(path)

        self.config["gsas_path"] = abs_path
        logger.info(f"GSAS-II path set to: {abs_path}")

        if save:
            return self.save_config()
        return True

    # ------------------------------------------------------------------ #
    # Process tab: run mode, local runtime, and remote HPC (Globus)
    # ------------------------------------------------------------------ #

    def get_run_mode(self) -> str:
        """Last-used Process-tab backend: "local" or "remote"."""
        return self.config.get("run_mode", "local")

    def set_run_mode(self, mode: str, save: bool = True) -> bool:
        """Persist the last-used Process-tab backend."""
        return self.set("run_mode", mode, save=save)

    def get_local_workers(self) -> int | None:
        """Local ProcessPool worker count (None = auto: cpu_count - 1)."""
        return self.config.get("local_workers")

    def set_local_workers(self, workers: int | None, save: bool = True) -> bool:
        """Set the local ProcessPool worker count (None = auto)."""
        return self.set("local_workers", workers, save=save)

    def get_globus_flow_id(self) -> str | None:
        """Deployed PRISMA Globus Flow UUID (the primary id a beta user pastes)."""
        return self.config.get("globus_flow_id")

    def set_globus_flow_id(self, flow_id: str | None, save: bool = True) -> bool:
        """Set the Globus Flow UUID (empty string is normalized to None)."""
        return self.set("globus_flow_id", (flow_id or None), save=save)

    def get_globus_local_collection(self) -> str | None:
        """User's Globus Connect Personal collection UUID (the data source)."""
        return self.config.get("globus_local_collection")

    def set_globus_local_collection(self, collection_id: str | None, save: bool = True) -> bool:
        """Set the local Globus Connect Personal collection UUID."""
        return self.set("globus_local_collection", (collection_id or None), save=save)

    def get_remote_allocation(self) -> tuple[int, int, int]:
        """Return the allocation-slider values (num_nodes, workers_per_node, walltime_hours)."""
        return (
            int(self.config.get("remote_num_nodes", 4)),
            int(self.config.get("remote_workers_per_node", 64)),
            int(self.config.get("remote_walltime_hours", 2)),
        )

    def set_remote_allocation(
        self,
        num_nodes: int,
        workers_per_node: int,
        walltime_hours: int,
        save: bool = True,
    ) -> bool:
        """Persist the allocation-slider values for remote runs."""
        self.config["remote_num_nodes"] = int(num_nodes)
        self.config["remote_workers_per_node"] = int(workers_per_node)
        self.config["remote_walltime_hours"] = int(walltime_hours)
        if save:
            return self.save_config()
        return True

    def get_last_flow_run_id(self) -> str | None:
        """Most recent Globus Flow run id (used to resume polling after restart)."""
        return self.config.get("last_flow_run_id")

    def set_last_flow_run_id(self, run_id: str | None, save: bool = True) -> bool:
        """Remember the most recent Globus Flow run id."""
        return self.set("last_flow_run_id", run_id, save=save)

    def get_remote_transport(self) -> str:
        """Remote transport: "direct" (maintainer single-user endpoint) or "flow" (beta MEP)."""
        return self.config.get("remote_transport", "direct")

    def set_remote_transport(self, transport: str, save: bool = True) -> bool:
        """Set the remote transport ("direct" | "flow")."""
        return self.set("remote_transport", transport, save=save)

    def get_remote_settings(self) -> dict[str, Any]:
        """Aggregate the remote/Globus configuration for RemoteRunService.

        Combines the pasted ids, flow-baked overrides, and the allocation-slider
        values into a single dict the remote backend can consume.
        """
        nodes, workers_per_node, walltime = self.get_remote_allocation()
        return {
            "transport": self.config.get("remote_transport", "direct"),
            "flow_id": self.config.get("globus_flow_id"),
            "local_collection": self.config.get("globus_local_collection"),
            "endpoint_id": self.config.get("globus_endpoint_id"),
            "dest_collection": self.config.get("globus_dest_collection"),
            "remote_home_dir": self.config.get("remote_home_dir"),
            "project_allocation": self.config.get("remote_project_allocation"),
            "num_nodes": nodes,
            "workers_per_node": workers_per_node,
            "walltime_hours": walltime,
        }

    def is_first_launch(self) -> bool:
        """
        Check if this is the first time PRISMA is being launched.

        Returns:
            True if first launch
        """
        return self.config.get("first_launch", True)

    def set_first_launch_complete(self, save: bool = True) -> bool:
        """
        Mark first-time setup as complete.

        Args:
            save: Automatically save config (default: True)

        Returns:
            True if successful
        """
        return self.set("first_launch", False, save=save)

    def add_recent_recipe(self, recipe_path: str, save: bool = True) -> bool:
        """
        Add recipe to recent files list.

        Args:
            recipe_path: Absolute path to recipe file
            save: Automatically save config (default: True)

        Returns:
            True if successful
        """
        recent = self.config.get("recent_recipes", [])

        # Remove if already in list
        if recipe_path in recent:
            recent.remove(recipe_path)

        # Add to front of list
        recent.insert(0, recipe_path)

        # Trim to max length
        max_recent = self.config.get("max_recent_recipes", 10)
        self.config["recent_recipes"] = recent[:max_recent]

        if save:
            return self.save_config()
        return True

    def get_recent_recipes(self) -> list:
        """
        Get list of recently opened recipe files.

        Returns:
            List of recipe file paths (most recent first)
        """
        recent = self.config.get("recent_recipes", [])

        # Filter out files that no longer exist
        existing = [path for path in recent if os.path.exists(path)]

        # Update config if any were removed
        if len(existing) != len(recent):
            self.config["recent_recipes"] = existing
            self.save_config()

        return existing

    def should_check_updates(self) -> bool:
        """
        Check if auto-update checking is enabled.

        Returns:
            True if updates should be checked
        """
        return self.config.get("check_updates", True)

    def set_check_updates(self, enabled: bool, save: bool = True) -> bool:
        """
        Enable or disable auto-update checking.

        Args:
            enabled: True to enable update checks
            save: Automatically save config (default: True)

        Returns:
            True if successful
        """
        return self.set("check_updates", enabled, save=save)

    def get_window_geometry(self) -> dict[str, int] | None:
        """
        Get saved main window geometry.

        Returns:
            Dictionary with 'x', 'y', 'width', 'height' or None
        """
        return self.config.get("window_geometry")

    def set_window_geometry(
        self, x: int, y: int, width: int, height: int, save: bool = True
    ) -> bool:
        """
        Save main window geometry.

        Args:
            x: Window x position
            y: Window y position
            width: Window width
            height: Window height
            save: Automatically save config (default: True)

        Returns:
            True if successful
        """
        geometry = {"x": x, "y": y, "width": width, "height": height}
        return self.set("window_geometry", geometry, save=save)

    def reset_to_defaults(self, save: bool = True) -> bool:
        """
        Reset configuration to default values.

        Args:
            save: Automatically save config (default: True)

        Returns:
            True if successful
        """
        self.config = DEFAULT_CONFIG.copy()
        logger.warning("Configuration reset to defaults")

        if save:
            return self.save_config()
        return True


# Singleton instance for global access
_config_manager_instance = None


def get_config_manager() -> ConfigManager:
    """
    Get global configuration manager instance (singleton).

    Returns:
        ConfigManager instance
    """
    global _config_manager_instance

    if _config_manager_instance is None:
        _config_manager_instance = ConfigManager()

    return _config_manager_instance


if __name__ == "__main__":
    # Test the config manager
    logging.basicConfig(level=logging.INFO)

    config = ConfigManager()

    print("\n" + "=" * 60)
    print("PRISMA Configuration Manager Test")
    print("=" * 60)

    print(f"\nConfig file location: {config.config_path}")
    print(f"First launch: {config.is_first_launch()}")
    print(f"Workspace path: {config.get_workspace_path()}")
    print(f"GSAS-II path: {config.get_gsas_path()}")
    print(f"Check for updates: {config.should_check_updates()}")
    print(f"Recent recipes: {config.get_recent_recipes()}")

    print("\n" + "=" * 60)
