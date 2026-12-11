# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
Tests for XRD.core.image_loader module
======================================

Tests for ImageLoader class, ImageFrameInfo dataclass, and related utilities.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from XRD.core.image_loader import (
    ImageFrameInfo,
    ImageLoader,
    get_image_files,
    validate_frame_ordering,
)

# =============================================================================
# ImageFrameInfo Tests
# =============================================================================


class TestImageFrameInfo:
    """Tests for ImageFrameInfo dataclass."""

    def test_creation_single_frame(self):
        """Test creating ImageFrameInfo for single-frame file."""
        info = ImageFrameInfo(
            file_path="/path/to/image.tif",
            frame_index=0,
            file_frame_index=0,
            is_multiframe=False,
            metadata={},
        )
        assert info.file_path == "/path/to/image.tif"
        assert info.frame_index == 0
        assert info.file_frame_index == 0
        assert info.is_multiframe is False
        assert info.metadata == {}

    def test_creation_multiframe(self):
        """Test creating ImageFrameInfo for multi-frame file."""
        info = ImageFrameInfo(
            file_path="/path/to/image.edf",
            frame_index=5,
            file_frame_index=2,
            is_multiframe=True,
            metadata={"timestamp": "2025-01-20T10:00:00"},
        )
        assert info.file_path == "/path/to/image.edf"
        assert info.frame_index == 5
        assert info.file_frame_index == 2
        assert info.is_multiframe is True
        assert info.metadata["timestamp"] == "2025-01-20T10:00:00"

    def test_metadata_storage(self):
        """Test that metadata dictionary can store various types."""
        metadata = {
            "timestamp": "2025-01-20",
            "exposure": 0.5,
            "motor_pos": [100.0, 200.0],
            "nested": {"key": "value"},
        }
        info = ImageFrameInfo(
            file_path="/path/to/image.edf",
            frame_index=0,
            file_frame_index=0,
            is_multiframe=True,
            metadata=metadata,
        )
        assert info.metadata["exposure"] == 0.5
        assert info.metadata["motor_pos"] == [100.0, 200.0]
        assert info.metadata["nested"]["key"] == "value"


# =============================================================================
# ImageLoader.is_supported Tests
# =============================================================================


class TestImageLoaderIsSupported:
    """Tests for ImageLoader.is_supported() method."""

    @pytest.mark.parametrize(
        "filepath,expected",
        [
            # Single-frame formats
            ("image.tif", True),
            ("image.tiff", True),
            ("image.TIF", True),
            ("image.TIFF", True),
            ("/path/to/image.tif", True),
            # Multi-frame formats
            ("image.edf", True),
            ("image.edf.ge5", True),
            ("image.edf.ge1", True),
            ("image.EDF.GE5", True),
            ("/path/to/image.edf", True),
            # Unsupported formats
            ("image.jpg", False),
            ("image.png", False),
            ("image.bmp", False),
            ("image.raw", False),
            ("image", False),
            ("", False),
        ],
    )
    def test_format_detection(self, filepath: str, expected: bool):
        """Test detection of supported/unsupported formats."""
        assert ImageLoader.is_supported(filepath) == expected


# =============================================================================
# ImageLoader.is_multiframe Tests
# =============================================================================


class TestImageLoaderIsMultiframe:
    """Tests for ImageLoader.is_multiframe() method."""

    @pytest.mark.parametrize(
        "filepath,expected",
        [
            # Single-frame formats
            ("image.tif", False),
            ("image.tiff", False),
            ("image.TIF", False),
            # Multi-frame formats
            ("image.edf", True),
            ("image.edf.ge5", True),
            ("image.edf.ge1", True),
            ("image.edf.ge2", True),
            ("image.edf.ge3", True),
            ("image.edf.ge4", True),
            ("image.EDF.GE5", True),
            # Unsupported formats (not multiframe)
            ("image.jpg", False),
            ("image.png", False),
        ],
    )
    def test_multiframe_detection(self, filepath: str, expected: bool):
        """Test detection of multi-frame formats."""
        assert ImageLoader.is_multiframe(filepath) == expected


# =============================================================================
# ImageLoader._get_extension Tests
# =============================================================================


class TestImageLoaderGetExtension:
    """Tests for ImageLoader._get_extension() method."""

    @pytest.mark.parametrize(
        "filepath,expected",
        [
            # Simple extensions
            ("image.tif", ".tif"),
            ("image.tiff", ".tiff"),
            ("image.edf", ".edf"),
            ("image.TIF", ".tif"),
            ("image.TIFF", ".tiff"),
            ("image.EDF", ".edf"),
            # Compound extensions
            ("image.edf.ge5", ".edf.ge5"),
            ("image.edf.ge1", ".edf.ge1"),
            ("image.edf.ge2", ".edf.ge2"),
            ("image.edf.ge3", ".edf.ge3"),
            ("image.edf.ge4", ".edf.ge4"),
            ("image.EDF.GE5", ".edf.ge5"),
            ("IMAGE.EDF.GE1", ".edf.ge1"),
            # Paths with directories
            ("/path/to/image.tif", ".tif"),
            ("/path/to/image.edf.ge5", ".edf.ge5"),
            ("C:/Data/image.edf", ".edf"),
        ],
    )
    def test_extension_extraction(self, filepath: str, expected: str):
        """Test extraction of file extensions."""
        assert ImageLoader._get_extension(filepath) == expected

    def test_no_extension(self):
        """Test handling of files without extensions."""
        assert ImageLoader._get_extension("image") == ""
        assert ImageLoader._get_extension("/path/to/image") == ""


# =============================================================================
# ImageLoader.discover_frames Tests
# =============================================================================


class TestImageLoaderDiscoverFrames:
    """Tests for ImageLoader.discover_frames() method."""

    def test_discover_single_frame_files(self, tmp_path: Path):
        """Test discovering single-frame .tif files."""
        # Create test files
        (tmp_path / "image_001.tif").touch()
        (tmp_path / "image_002.tif").touch()
        (tmp_path / "image_003.tif").touch()

        frames = ImageLoader.discover_frames(str(tmp_path))

        assert len(frames) == 3
        assert all(not f.is_multiframe for f in frames)
        assert all(f.file_frame_index == 0 for f in frames)
        assert [f.frame_index for f in frames] == [0, 1, 2]

    def test_discover_with_frame_range(self, tmp_path: Path):
        """Test discovering frames with start/end range."""
        # Create 10 test files
        for i in range(10):
            (tmp_path / f"image_{i:03d}.tif").touch()

        # Get frames 3-6
        frames = ImageLoader.discover_frames(
            str(tmp_path),
            start_frame=3,
            end_frame=7,
        )

        assert len(frames) == 4
        assert [f.frame_index for f in frames] == [3, 4, 5, 6]

    def test_discover_with_step(self, tmp_path: Path):
        """Test discovering frames with step parameter."""
        # Create 10 test files
        for i in range(10):
            (tmp_path / f"image_{i:03d}.tif").touch()

        # Get every 2nd frame
        frames = ImageLoader.discover_frames(str(tmp_path), step=2)

        assert len(frames) == 5
        assert [f.frame_index for f in frames] == [0, 2, 4, 6, 8]

    def test_discover_empty_directory(self, tmp_path: Path):
        """Test discovering frames in empty directory."""
        frames = ImageLoader.discover_frames(str(tmp_path))
        assert len(frames) == 0

    def test_discover_no_supported_files(self, tmp_path: Path):
        """Test discovering frames with no supported files."""
        (tmp_path / "image.jpg").touch()
        (tmp_path / "image.png").touch()
        (tmp_path / "readme.txt").touch()

        frames = ImageLoader.discover_frames(str(tmp_path))
        assert len(frames) == 0

    def test_discover_mixed_formats(self, tmp_path: Path):
        """Test discovering frames with mixed supported and unsupported formats."""
        (tmp_path / "image_001.tif").touch()
        (tmp_path / "image_002.tif").touch()
        (tmp_path / "image.jpg").touch()  # Unsupported
        (tmp_path / "readme.txt").touch()  # Unsupported

        frames = ImageLoader.discover_frames(str(tmp_path))

        assert len(frames) == 2
        assert all(f.file_path.endswith(".tif") for f in frames)


# =============================================================================
# ImageLoader.get_frame_count Tests (with mock)
# =============================================================================


class TestImageLoaderGetFrameCount:
    """Tests for ImageLoader.get_frame_count() method."""

    def test_frame_count_without_fabio(self):
        """Test get_frame_count when fabio is not available."""
        with patch("XRD.core.image_loader.FABIO_AVAILABLE", False):
            result = ImageLoader.get_frame_count("/path/to/image.edf")
            assert result is None

    def test_frame_count_with_fabio(self):
        """Test get_frame_count with mocked fabio."""
        mock_img = MagicMock()
        mock_img.nframes = 10

        with patch("XRD.core.image_loader.FABIO_AVAILABLE", True):
            with patch("XRD.core.image_loader.fabio") as mock_fabio:
                mock_fabio.open.return_value = mock_img
                result = ImageLoader.get_frame_count("/path/to/image.edf")

        assert result == 10
        mock_fabio.open.assert_called_once_with("/path/to/image.edf")

    def test_frame_count_error_handling(self):
        """Test get_frame_count handles errors gracefully."""
        with patch("XRD.core.image_loader.FABIO_AVAILABLE", True):
            with patch("XRD.core.image_loader.fabio") as mock_fabio:
                mock_fabio.open.side_effect = Exception("File not found")
                result = ImageLoader.get_frame_count("/path/to/nonexistent.edf")

        assert result is None


# =============================================================================
# ImageLoader.get_frame_metadata Tests (with mock)
# =============================================================================


class TestImageLoaderGetFrameMetadata:
    """Tests for ImageLoader.get_frame_metadata() method."""

    def test_metadata_without_fabio(self):
        """Test get_frame_metadata when fabio is not available."""
        with patch("XRD.core.image_loader.FABIO_AVAILABLE", False):
            result = ImageLoader.get_frame_metadata("/path/to/image.edf", 0)
            assert result == {}

    def test_metadata_with_fabio(self):
        """Test get_frame_metadata with mocked fabio."""
        mock_frame = MagicMock()
        mock_frame.header = {"timestamp": "2025-01-20", "exposure": "0.5"}

        mock_img = MagicMock()
        mock_img.getframe.return_value = mock_frame

        with patch("XRD.core.image_loader.FABIO_AVAILABLE", True):
            with patch("XRD.core.image_loader.fabio") as mock_fabio:
                mock_fabio.open.return_value = mock_img
                result = ImageLoader.get_frame_metadata("/path/to/image.edf", 5)

        assert result["timestamp"] == "2025-01-20"
        assert result["exposure"] == "0.5"
        mock_img.getframe.assert_called_once_with(5)


# =============================================================================
# ImageLoader.extract_frame_to_tif Tests (with mock)
# =============================================================================


class TestImageLoaderExtractFrameToTif:
    """Tests for ImageLoader.extract_frame_to_tif() method."""

    def test_extract_without_fabio(self):
        """Test extract_frame_to_tif when fabio is not available."""
        frame_info = ImageFrameInfo(
            file_path="/path/to/image.edf",
            frame_index=0,
            file_frame_index=0,
            is_multiframe=True,
            metadata={},
        )

        with patch("XRD.core.image_loader.FABIO_AVAILABLE", False):
            result = ImageLoader.extract_frame_to_tif(frame_info, "/output/image.tif")

        assert result is False

    def test_extract_multiframe(self):
        """Test extracting frame from multiframe file."""
        frame_info = ImageFrameInfo(
            file_path="/path/to/image.edf",
            frame_index=5,
            file_frame_index=2,
            is_multiframe=True,
            metadata={},
        )

        mock_frame = MagicMock()
        mock_frame.data = np.zeros((100, 100), dtype=np.uint16)
        mock_frame.header = {}

        mock_img = MagicMock()
        mock_img.getframe.return_value = mock_frame

        mock_tif = MagicMock()

        with patch("XRD.core.image_loader.FABIO_AVAILABLE", True):
            with patch("XRD.core.image_loader.fabio") as mock_fabio:
                mock_fabio.open.return_value = mock_img
                mock_fabio.tifimage.TifImage.return_value = mock_tif

                result = ImageLoader.extract_frame_to_tif(frame_info, "/output/image.tif")

        assert result is True
        mock_img.getframe.assert_called_once_with(2)
        mock_tif.write.assert_called_once_with("/output/image.tif")


# =============================================================================
# ImageLoader.load_frame_data Tests (with mock)
# =============================================================================


class TestImageLoaderLoadFrameData:
    """Tests for ImageLoader.load_frame_data() method."""

    def test_load_without_fabio(self):
        """Test load_frame_data when fabio is not available."""
        frame_info = ImageFrameInfo(
            file_path="/path/to/image.edf",
            frame_index=0,
            file_frame_index=0,
            is_multiframe=True,
            metadata={},
        )

        with patch("XRD.core.image_loader.FABIO_AVAILABLE", False):
            result = ImageLoader.load_frame_data(frame_info)

        assert result is None

    def test_load_single_frame(self):
        """Test loading single-frame file."""
        frame_info = ImageFrameInfo(
            file_path="/path/to/image.tif",
            frame_index=0,
            file_frame_index=0,
            is_multiframe=False,
            metadata={},
        )

        expected_data = np.random.rand(100, 100).astype(np.float32)
        mock_img = MagicMock()
        mock_img.data = expected_data

        with patch("XRD.core.image_loader.FABIO_AVAILABLE", True):
            with patch("XRD.core.image_loader.fabio") as mock_fabio:
                mock_fabio.open.return_value = mock_img
                result = ImageLoader.load_frame_data(frame_info)

        np.testing.assert_array_equal(result, expected_data)

    def test_load_multiframe(self):
        """Test loading frame from multiframe file."""
        frame_info = ImageFrameInfo(
            file_path="/path/to/image.edf",
            frame_index=5,
            file_frame_index=2,
            is_multiframe=True,
            metadata={},
        )

        expected_data = np.random.rand(100, 100).astype(np.float32)
        mock_frame = MagicMock()
        mock_frame.data = expected_data

        mock_img = MagicMock()
        mock_img.getframe.return_value = mock_frame

        with patch("XRD.core.image_loader.FABIO_AVAILABLE", True):
            with patch("XRD.core.image_loader.fabio") as mock_fabio:
                mock_fabio.open.return_value = mock_img
                result = ImageLoader.load_frame_data(frame_info)

        np.testing.assert_array_equal(result, expected_data)
        mock_img.getframe.assert_called_once_with(2)


# =============================================================================
# validate_frame_ordering Tests
# =============================================================================


class TestValidateFrameOrdering:
    """Tests for validate_frame_ordering() function."""

    def test_empty_list(self):
        """Test validation of empty frame list."""
        assert validate_frame_ordering([]) is True

    def test_single_frame(self):
        """Test validation with single frame."""
        frames = [
            ImageFrameInfo(
                file_path="/path/image.tif",
                frame_index=0,
                file_frame_index=0,
                is_multiframe=False,
                metadata={},
            )
        ]
        assert validate_frame_ordering(frames) is True

    def test_valid_ordering(self):
        """Test validation with correctly ordered frames."""
        frames = [
            ImageFrameInfo(
                file_path=f"/path/image_{i}.tif",
                frame_index=i,
                file_frame_index=0,
                is_multiframe=False,
                metadata={},
            )
            for i in range(5)
        ]
        assert validate_frame_ordering(frames) is True

    def test_valid_ordering_with_gaps(self):
        """Test validation with gaps in frame indices (e.g., step=2)."""
        frames = [
            ImageFrameInfo(
                file_path=f"/path/image_{i}.tif",
                frame_index=i * 2,  # 0, 2, 4, 6, 8
                file_frame_index=0,
                is_multiframe=False,
                metadata={},
            )
            for i in range(5)
        ]
        assert validate_frame_ordering(frames) is True

    def test_invalid_ordering_duplicate(self):
        """Test validation with duplicate frame indices."""
        frames = [
            ImageFrameInfo(
                file_path="/path/image_0.tif",
                frame_index=0,
                file_frame_index=0,
                is_multiframe=False,
                metadata={},
            ),
            ImageFrameInfo(
                file_path="/path/image_1.tif",
                frame_index=0,  # Duplicate!
                file_frame_index=0,
                is_multiframe=False,
                metadata={},
            ),
        ]
        assert validate_frame_ordering(frames) is False

    def test_invalid_ordering_decreasing(self):
        """Test validation with decreasing frame indices."""
        frames = [
            ImageFrameInfo(
                file_path="/path/image_0.tif",
                frame_index=2,
                file_frame_index=0,
                is_multiframe=False,
                metadata={},
            ),
            ImageFrameInfo(
                file_path="/path/image_1.tif",
                frame_index=1,  # Decreasing!
                file_frame_index=0,
                is_multiframe=False,
                metadata={},
            ),
        ]
        assert validate_frame_ordering(frames) is False

    def test_ordering_with_timestamps(self):
        """Test validation with timestamp metadata."""
        frames = [
            ImageFrameInfo(
                file_path=f"/path/image_{i}.tif",
                frame_index=i,
                file_frame_index=0,
                is_multiframe=False,
                metadata={"timestamp": f"2025-01-20T{i:02d}:00:00"},
            )
            for i in range(3)
        ]
        assert validate_frame_ordering(frames) is True


# =============================================================================
# get_image_files Tests
# =============================================================================


class TestGetImageFiles:
    """Tests for get_image_files() backward-compatibility function."""

    def test_returns_file_paths(self, tmp_path: Path):
        """Test that get_image_files returns list of file paths."""
        # Create test files
        (tmp_path / "image_001.tif").touch()
        (tmp_path / "image_002.tif").touch()
        (tmp_path / "image_003.tif").touch()

        files = get_image_files(str(tmp_path))

        assert len(files) == 3
        assert all(f.endswith(".tif") for f in files)

    def test_with_frame_range(self, tmp_path: Path):
        """Test get_image_files with frame range."""
        for i in range(5):
            (tmp_path / f"image_{i:03d}.tif").touch()

        files = get_image_files(str(tmp_path), start_frame=1, end_frame=4)

        assert len(files) == 3

    def test_with_step(self, tmp_path: Path):
        """Test get_image_files with step parameter."""
        for i in range(6):
            (tmp_path / f"image_{i:03d}.tif").touch()

        files = get_image_files(str(tmp_path), step=2)

        assert len(files) == 3


# =============================================================================
# Integration Tests
# =============================================================================


class TestImageLoaderIntegration:
    """Integration tests for ImageLoader with real files."""

    def test_full_workflow_single_frame(self, tmp_path: Path):
        """Test full workflow with single-frame files."""
        # Create test directory with files
        image_dir = tmp_path / "images"
        image_dir.mkdir()

        for i in range(5):
            (image_dir / f"frame_{i:04d}.tif").touch()

        # Discover frames
        frames = ImageLoader.discover_frames(str(image_dir))

        # Validate ordering
        assert validate_frame_ordering(frames)

        # Check frame info
        assert len(frames) == 5
        for i, frame in enumerate(frames):
            assert frame.frame_index == i
            assert frame.is_multiframe is False
            assert "frame_" in frame.file_path
