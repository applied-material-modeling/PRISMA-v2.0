# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for XRD.utils.config_manager module
=========================================

Tests for ConfigManager class and related utilities.
"""

import json
import os
from pathlib import Path

from XRD.utils.config_manager import (
    DEFAULT_CONFIG,
    ConfigManager,
    get_config_manager,
)

# =============================================================================
# ConfigManager Initialization Tests
# =============================================================================


class TestConfigManagerInit:
    """Tests for ConfigManager initialization."""

    def test_init_with_custom_path(self, tmp_path: Path):
        """Test initialization with custom config path."""
        config_path = tmp_path / "test_config.json"
        manager = ConfigManager(str(config_path))

        assert manager.config_path == config_path
        assert manager.config is not None

    def test_init_creates_default_config(self, tmp_path: Path):
        """Test that initialization creates default config when file doesn't exist."""
        config_path = tmp_path / "nonexistent_config.json"
        manager = ConfigManager(str(config_path))

        # Should have default values
        for key in DEFAULT_CONFIG:
            assert key in manager.config

    def test_init_loads_existing_config(self, tmp_path: Path):
        """Test that initialization loads existing config file."""
        config_path = tmp_path / "config.json"

        # Create config file
        test_config = {
            "workspace_path": "/custom/workspace",
            "gsas_path": "/custom/gsas",
            "check_updates": False,
        }
        config_path.write_text(json.dumps(test_config))

        manager = ConfigManager(str(config_path))

        assert manager.get("workspace_path") == "/custom/workspace"
        assert manager.get("gsas_path") == "/custom/gsas"
        assert manager.get("check_updates") is False

    def test_init_merges_with_defaults(self, tmp_path: Path):
        """Test that partial config file is merged with defaults."""
        config_path = tmp_path / "config.json"

        # Create partial config
        partial_config = {"workspace_path": "/custom/workspace"}
        config_path.write_text(json.dumps(partial_config))

        manager = ConfigManager(str(config_path))

        # Custom value should be preserved
        assert manager.get("workspace_path") == "/custom/workspace"
        # Default values should be present
        assert manager.get("check_updates") is True
        assert manager.get("max_recent_recipes") == 10

    def test_init_handles_invalid_json(self, tmp_path: Path):
        """Test that invalid JSON file falls back to defaults."""
        config_path = tmp_path / "config.json"
        config_path.write_text("{ invalid json }")

        manager = ConfigManager(str(config_path))

        # Should have default values
        assert manager.config == DEFAULT_CONFIG


# =============================================================================
# ConfigManager get/set Tests
# =============================================================================


class TestConfigManagerGetSet:
    """Tests for get/set methods."""

    def test_get_existing_key(self, tmp_path: Path):
        """Test getting existing configuration key."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        assert manager.get("check_updates") is True

    def test_get_nonexistent_key_with_default(self, tmp_path: Path):
        """Test getting nonexistent key returns default."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        assert manager.get("nonexistent_key", "default_value") == "default_value"

    def test_get_nonexistent_key_without_default(self, tmp_path: Path):
        """Test getting nonexistent key returns None."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        assert manager.get("nonexistent_key") is None

    def test_set_saves_to_file(self, tmp_path: Path):
        """Test that set with save=True persists to file."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        manager.set("test_key", "test_value", save=True)

        # Reload from file
        loaded = json.loads(config_path.read_text())
        assert loaded["test_key"] == "test_value"

    def test_set_without_save(self, tmp_path: Path):
        """Test that set with save=False doesn't persist to file."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        manager.set("test_key", "test_value", save=False)

        # Value should be in memory
        assert manager.get("test_key") == "test_value"

        # But not in file (file may not exist yet or have old content)
        if config_path.exists():
            loaded = json.loads(config_path.read_text())
            assert "test_key" not in loaded or loaded.get("test_key") != "test_value"


# =============================================================================
# ConfigManager Workspace Path Tests
# =============================================================================


class TestConfigManagerWorkspacePath:
    """Tests for workspace path methods."""

    def test_get_workspace_path_default(self, tmp_path: Path):
        """Test get_workspace_path returns None by default."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        assert manager.get_workspace_path() is None

    def test_set_workspace_path(self, tmp_path: Path):
        """Test setting workspace path."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        workspace = tmp_path / "workspace"
        workspace.mkdir()

        result = manager.set_workspace_path(str(workspace))

        assert result is True
        # Should be converted to absolute path
        assert manager.get_workspace_path() == os.path.abspath(str(workspace))

    def test_set_workspace_path_without_save(self, tmp_path: Path):
        """Test setting workspace path without saving."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        workspace = tmp_path / "workspace"
        workspace.mkdir()

        manager.set_workspace_path(str(workspace), save=False)

        assert manager.get_workspace_path() is not None


# =============================================================================
# ConfigManager GSAS Path Tests
# =============================================================================


class TestConfigManagerGsasPath:
    """Tests for GSAS-II path methods."""

    def test_get_gsas_path_default(self, tmp_path: Path):
        """Test get_gsas_path returns None by default."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        assert manager.get_gsas_path() is None

    def test_set_gsas_path(self, tmp_path: Path):
        """Test setting GSAS-II path."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        gsas_path = tmp_path / "GSAS-II"
        gsas_path.mkdir()

        result = manager.set_gsas_path(str(gsas_path))

        assert result is True
        assert manager.get_gsas_path() == os.path.abspath(str(gsas_path))


# =============================================================================
# ConfigManager First Launch Tests
# =============================================================================


class TestConfigManagerFirstLaunch:
    """Tests for first launch methods."""

    def test_is_first_launch_default(self, tmp_path: Path):
        """Test is_first_launch returns True by default."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        assert manager.is_first_launch() is True

    def test_set_first_launch_complete(self, tmp_path: Path):
        """Test marking first launch as complete."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        result = manager.set_first_launch_complete()

        assert result is True
        assert manager.is_first_launch() is False

    def test_first_launch_persists(self, tmp_path: Path):
        """Test that first launch state persists across reloads."""
        config_path = tmp_path / "config.json"
        manager1 = ConfigManager(str(config_path))
        manager1.set_first_launch_complete()

        # Create new manager instance
        manager2 = ConfigManager(str(config_path))

        assert manager2.is_first_launch() is False


# =============================================================================
# ConfigManager Recent Recipes Tests
# =============================================================================


class TestConfigManagerRecentRecipes:
    """Tests for recent recipes methods."""

    def test_get_recent_recipes_default(self, tmp_path: Path):
        """Test get_recent_recipes returns empty list by default."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        assert manager.get_recent_recipes() == []

    def test_add_recent_recipe(self, tmp_path: Path):
        """Test adding a recipe to recent list."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        recipe_path = tmp_path / "recipe.json"
        recipe_path.touch()  # Create file so it exists

        result = manager.add_recent_recipe(str(recipe_path))

        assert result is True
        assert str(recipe_path) in manager.get_recent_recipes()

    def test_add_recent_recipe_moves_to_front(self, tmp_path: Path):
        """Test that adding existing recipe moves it to front."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        # Create recipe files
        recipe1 = tmp_path / "recipe1.json"
        recipe2 = tmp_path / "recipe2.json"
        recipe1.touch()
        recipe2.touch()

        manager.add_recent_recipe(str(recipe1))
        manager.add_recent_recipe(str(recipe2))

        # recipe2 should be first
        assert manager.get_recent_recipes()[0] == str(recipe2)

        # Add recipe1 again
        manager.add_recent_recipe(str(recipe1))

        # recipe1 should now be first
        assert manager.get_recent_recipes()[0] == str(recipe1)

    def test_add_recent_recipe_respects_max(self, tmp_path: Path):
        """Test that recent recipes list respects max limit."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        # Set lower max for testing
        manager.set("max_recent_recipes", 3, save=False)

        # Create and add 5 recipes
        for i in range(5):
            recipe = tmp_path / f"recipe{i}.json"
            recipe.touch()
            manager.add_recent_recipe(str(recipe))

        # Should only have 3
        recent = manager.get_recent_recipes()
        assert len(recent) == 3

    def test_get_recent_recipes_filters_nonexistent(self, tmp_path: Path):
        """Test that get_recent_recipes filters out nonexistent files."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        # Create recipe that exists
        existing = tmp_path / "existing.json"
        existing.touch()

        # Add both existing and nonexistent
        manager.config["recent_recipes"] = [
            str(existing),
            "/nonexistent/recipe.json",
        ]

        recent = manager.get_recent_recipes()

        assert len(recent) == 1
        assert str(existing) in recent


# =============================================================================
# ConfigManager Update Check Tests
# =============================================================================


class TestConfigManagerUpdateCheck:
    """Tests for update check methods."""

    def test_should_check_updates_default(self, tmp_path: Path):
        """Test should_check_updates returns True by default."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        assert manager.should_check_updates() is True

    def test_set_check_updates_disable(self, tmp_path: Path):
        """Test disabling update checks."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        manager.set_check_updates(False)

        assert manager.should_check_updates() is False

    def test_set_check_updates_enable(self, tmp_path: Path):
        """Test enabling update checks."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        manager.set_check_updates(False)
        manager.set_check_updates(True)

        assert manager.should_check_updates() is True


# =============================================================================
# ConfigManager Window Geometry Tests
# =============================================================================


class TestConfigManagerWindowGeometry:
    """Tests for window geometry methods."""

    def test_get_window_geometry_default(self, tmp_path: Path):
        """Test get_window_geometry returns None by default."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        assert manager.get_window_geometry() is None

    def test_set_window_geometry(self, tmp_path: Path):
        """Test setting window geometry."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        result = manager.set_window_geometry(100, 200, 800, 600)

        assert result is True
        geometry = manager.get_window_geometry()
        assert geometry["x"] == 100
        assert geometry["y"] == 200
        assert geometry["width"] == 800
        assert geometry["height"] == 600

    def test_window_geometry_persists(self, tmp_path: Path):
        """Test that window geometry persists across reloads."""
        config_path = tmp_path / "config.json"
        manager1 = ConfigManager(str(config_path))
        manager1.set_window_geometry(100, 200, 800, 600)

        # Create new manager instance
        manager2 = ConfigManager(str(config_path))
        geometry = manager2.get_window_geometry()

        assert geometry["x"] == 100
        assert geometry["y"] == 200


# =============================================================================
# ConfigManager Reset Tests
# =============================================================================


class TestConfigManagerReset:
    """Tests for reset_to_defaults method."""

    def test_reset_to_defaults(self, tmp_path: Path):
        """Test resetting configuration to defaults."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        # Make some changes
        manager.set_workspace_path(str(tmp_path / "workspace"))
        manager.set_first_launch_complete()
        manager.set_check_updates(False)

        # Reset
        result = manager.reset_to_defaults()

        assert result is True
        assert manager.get_workspace_path() is None
        assert manager.is_first_launch() is True
        assert manager.should_check_updates() is True

    def test_reset_persists(self, tmp_path: Path):
        """Test that reset persists to file."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        manager.set_workspace_path(str(tmp_path))
        manager.reset_to_defaults()

        # Reload
        manager2 = ConfigManager(str(config_path))

        assert manager2.get_workspace_path() is None


# =============================================================================
# ConfigManager Save Tests
# =============================================================================


class TestConfigManagerSave:
    """Tests for save_config method."""

    def test_save_creates_file(self, tmp_path: Path):
        """Test that save_config creates the config file."""
        config_path = tmp_path / "subdir" / "config.json"
        manager = ConfigManager(str(config_path))

        result = manager.save_config()

        assert result is True
        assert config_path.exists()

    def test_save_creates_directory(self, tmp_path: Path):
        """Test that save_config creates parent directories."""
        config_path = tmp_path / "deep" / "nested" / "dir" / "config.json"
        manager = ConfigManager(str(config_path))

        result = manager.save_config()

        assert result is True
        assert config_path.parent.exists()

    def test_save_produces_valid_json(self, tmp_path: Path):
        """Test that saved config is valid JSON."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        manager.set("test_key", {"nested": "value"})

        # Should not raise
        loaded = json.loads(config_path.read_text())
        assert loaded["test_key"]["nested"] == "value"


# =============================================================================
# Singleton Tests
# =============================================================================


class TestConfigManagerSingleton:
    """Tests for get_config_manager singleton function."""

    def test_get_config_manager_returns_instance(self):
        """Test that get_config_manager returns a ConfigManager instance."""
        # Note: This uses the global singleton, so we just test it returns an instance
        manager = get_config_manager()
        assert isinstance(manager, ConfigManager)

    def test_get_config_manager_returns_same_instance(self):
        """Test that get_config_manager returns the same instance."""
        manager1 = get_config_manager()
        manager2 = get_config_manager()

        assert manager1 is manager2


# =============================================================================
# Edge Cases
# =============================================================================


class TestConfigManagerEdgeCases:
    """Tests for edge cases and error handling."""

    def test_empty_config_file(self, tmp_path: Path):
        """Test handling of empty config file."""
        config_path = tmp_path / "config.json"
        config_path.write_text("")

        manager = ConfigManager(str(config_path))

        # Should fall back to defaults
        assert manager.is_first_launch() is True

    def test_config_with_extra_keys(self, tmp_path: Path):
        """Test that extra keys in config file are preserved."""
        config_path = tmp_path / "config.json"
        config_path.write_text(
            json.dumps(
                {
                    "custom_key": "custom_value",
                    "workspace_path": "/test",
                }
            )
        )

        manager = ConfigManager(str(config_path))

        # Custom key should be accessible
        assert manager.get("custom_key") == "custom_value"
        # Standard key should be loaded
        assert manager.get("workspace_path") == "/test"

    def test_unicode_values(self, tmp_path: Path):
        """Test handling of unicode values."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        # Set unicode value
        manager.set("test_unicode", "日本語テスト")

        # Reload and check
        manager2 = ConfigManager(str(config_path))
        assert manager2.get("test_unicode") == "日本語テスト"

    def test_large_recent_recipes_list(self, tmp_path: Path):
        """Test handling of large recent recipes list."""
        config_path = tmp_path / "config.json"
        manager = ConfigManager(str(config_path))

        # Add many recipes
        for i in range(100):
            recipe = tmp_path / f"recipe{i}.json"
            recipe.touch()
            manager.add_recent_recipe(str(recipe))

        # Should respect max limit
        recent = manager.get_recent_recipes()
        assert len(recent) <= manager.get("max_recent_recipes")
