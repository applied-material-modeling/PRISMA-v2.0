# Copyright © 2026, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: PRISMA: Parallel Refinement and Integration System for Multi-azimuthal Analysis
# Version: 1.2
# By: Argonne National Laboratory
# Authors: William D. Gonzalez & Cinta Lorenzo-Martin, 2026
# BSD Open Source License — see the LICENSE file in the project root for the
# full license text and disclaimer.

"""
PRISMA Logging Configuration
============================

Centralized logging setup for consistent, structured logging across PRISMA.
Provides rotating file handlers, colored console output, and configurable
log levels for different deployment environments.

Usage:
    from XRD.core.logging_config import setup_logging, get_logger

    # At application startup
    setup_logging(level="INFO", log_file=Path("~/.prisma/logs/prisma.log"))

    # In any module
    logger = get_logger(__name__)
    logger.info("Processing started", extra={"recipe": recipe_name})

Log Levels:
    DEBUG   - Detailed diagnostic info (dev only)
    INFO    - General operational messages
    WARNING - Potential issues that don't stop execution
    ERROR   - Errors that affect operation
    CRITICAL - Fatal errors requiring immediate attention

Author: William Gonzalez
Date: January 2026
Version: 1.2.0
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import ClassVar, TextIO

# Module-level logger instance
_root_logger: logging.Logger | None = None

# Default log format with timestamps and context
DEFAULT_FORMAT = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Detailed format for file logging
FILE_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d | %(message)s"

# Compact format for console
CONSOLE_FORMAT = "%(levelname)-8s | %(name)s | %(message)s"


class ColoredFormatter(logging.Formatter):
    """
    Formatter that adds ANSI color codes to log levels for terminal output.

    Only applies colors when output is a TTY to avoid polluting log files
    or piped output with escape codes.

    Attributes:
        COLORS: Mapping of log levels to ANSI color codes.
        RESET: ANSI code to reset text formatting.
    """

    COLORS: ClassVar[dict[int, str]] = {
        logging.DEBUG: "\033[36m",  # Cyan
        logging.INFO: "\033[32m",  # Green
        logging.WARNING: "\033[33m",  # Yellow
        logging.ERROR: "\033[31m",  # Red
        logging.CRITICAL: "\033[35m",  # Magenta
    }
    RESET = "\033[0m"

    def __init__(
        self,
        fmt: str | None = None,
        datefmt: str | None = None,
        stream: TextIO | None = None,
    ) -> None:
        super().__init__(fmt, datefmt)
        self._stream = stream or sys.stdout
        self._use_colors = hasattr(self._stream, "isatty") and self._stream.isatty()

    def format(self, record: logging.LogRecord) -> str:
        """Format the record with optional color coding."""
        message = super().format(record)

        if self._use_colors:
            color = self.COLORS.get(record.levelno, "")
            if color:
                # Color the level name portion
                level_name = record.levelname
                message = message.replace(
                    level_name,
                    f"{color}{level_name}{self.RESET}",
                    1,
                )

        return message


def setup_logging(
    level: str = "INFO",
    log_file: Path | str | None = None,
    max_bytes: int = 10_000_000,
    backup_count: int = 5,
    console: bool = True,
    colored: bool = True,
) -> logging.Logger:
    """
    Configure application-wide logging for PRISMA.

    Sets up the root PRISMA logger with optional file and console handlers.
    Should be called once at application startup, typically in the main
    entry point.

    Args:
        level: Log level string (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_file: Path to log file. If None, no file logging.
        max_bytes: Maximum log file size before rotation (default 10MB).
        backup_count: Number of rotated log files to keep.
        console: Whether to log to stdout.
        colored: Whether to use ANSI colors in console output.

    Returns:
        The configured root PRISMA logger.

    Example:
        # Development configuration
        setup_logging(level="DEBUG", log_file=Path("debug.log"))

        # Production configuration
        setup_logging(
            level="INFO",
            log_file=Path("/var/log/prisma/prisma.log"),
            max_bytes=50_000_000,
            backup_count=10,
        )
    """
    global _root_logger

    # Get or create the root PRISMA logger
    logger = logging.getLogger("prisma")
    logger.setLevel(getattr(logging, level.upper()))

    # Clear any existing handlers to allow reconfiguration
    logger.handlers.clear()

    # Prevent propagation to root logger (avoid duplicate messages)
    logger.propagate = False

    # Console handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.DEBUG)

        console_formatter: logging.Formatter
        if colored:
            console_formatter = ColoredFormatter(
                fmt=CONSOLE_FORMAT,
                datefmt=DEFAULT_DATE_FORMAT,
                stream=sys.stdout,
            )
        else:
            console_formatter = logging.Formatter(
                fmt=CONSOLE_FORMAT,
                datefmt=DEFAULT_DATE_FORMAT,
            )

        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)

    # File handler with rotation
    if log_file:
        log_path = Path(log_file).expanduser()
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = RotatingFileHandler(
            log_path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)

        file_formatter = logging.Formatter(
            fmt=FILE_FORMAT,
            datefmt=DEFAULT_DATE_FORMAT,
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

        # Log startup marker
        logger.info(
            f"Logging initialized - file: {log_path}, level: {level}",
            extra={"startup": True},
        )

    _root_logger = logger
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance for a specific module.

    Creates a child logger under the PRISMA namespace. If setup_logging()
    has not been called, configures a basic console logger automatically.

    Args:
        name: Logger name, typically __name__ from the calling module.

    Returns:
        A logger instance configured as a child of the PRISMA root logger.

    Example:
        # In XRD/core/gsas_processing.py
        logger = get_logger(__name__)
        logger.info("Starting peak fitting")
        logger.debug("Peak params: %s", peak_params)
    """
    global _root_logger

    # Auto-configure if not already set up
    if _root_logger is None:
        setup_logging()

    # Create child logger under prisma namespace
    # Convert module paths like "XRD.core.gsas_processing" to "prisma.core.gsas_processing"
    if name.startswith("XRD"):
        name = "prisma" + name[3:]
    elif not name.startswith("prisma"):
        name = f"prisma.{name}"

    return logging.getLogger(name)


def set_level(level: str) -> None:
    """
    Change the log level at runtime.

    Useful for enabling debug logging during troubleshooting without
    restarting the application.

    Args:
        level: New log level string (DEBUG, INFO, WARNING, ERROR, CRITICAL).

    Example:
        # Enable debug logging for troubleshooting
        set_level("DEBUG")

        # Return to normal logging
        set_level("INFO")
    """
    global _root_logger

    if _root_logger is None:
        setup_logging(level=level)
    else:
        _root_logger.setLevel(getattr(logging, level.upper()))


def add_file_handler(
    log_file: Path | str,
    level: str = "DEBUG",
    max_bytes: int = 10_000_000,
    backup_count: int = 5,
) -> None:
    """
    Add an additional file handler to the logger.

    Useful for writing specific log types (errors only, processing logs)
    to separate files.

    Args:
        log_file: Path to the log file.
        level: Minimum level for this handler.
        max_bytes: Maximum file size before rotation.
        backup_count: Number of backup files to keep.

    Example:
        # Add separate error log
        add_file_handler(
            Path("~/.prisma/logs/errors.log"),
            level="ERROR",
        )
    """
    global _root_logger

    if _root_logger is None:
        setup_logging()
    assert _root_logger is not None

    log_path = Path(log_file).expanduser()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(getattr(logging, level.upper()))

    file_formatter = logging.Formatter(
        fmt=FILE_FORMAT,
        datefmt=DEFAULT_DATE_FORMAT,
    )
    file_handler.setFormatter(file_formatter)

    _root_logger.addHandler(file_handler)


def log_exception(
    logger: logging.Logger,
    message: str,
    exc_info: bool = True,
    **context: object,
) -> None:
    """
    Log an exception with structured context.

    Convenience function for consistent exception logging that preserves
    traceback and adds relevant context.

    Args:
        logger: Logger instance to use.
        message: Error message describing what failed.
        exc_info: Whether to include traceback (default True).
        **context: Additional key-value pairs to include in the log.

    Example:
        try:
            process_frame(frame)
        except Exception:
            log_exception(
                logger,
                "Frame processing failed",
                frame_idx=frame_idx,
                image_path=str(image_path),
            )
            raise
    """
    extra_msg = ""
    if context:
        extra_msg = " | " + " | ".join(f"{k}={v}" for k, v in context.items())

    logger.error(f"{message}{extra_msg}", exc_info=exc_info)


def create_processing_log(
    output_dir: Path,
    recipe_name: str,
) -> Path:
    """
    Create a dedicated log file for a processing run.

    Creates a timestamped log file in the output directory for tracking
    all operations during batch processing.

    Args:
        output_dir: Directory where the log file should be created.
        recipe_name: Name of the recipe being processed.

    Returns:
        Path to the created log file.

    Example:
        log_path = create_processing_log(output_dir, recipe_name)
        add_file_handler(log_path, level="DEBUG")
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_name = f"{recipe_name}_{timestamp}.log"
    log_path = output_dir / log_name

    add_file_handler(log_path, level="DEBUG")

    get_logger(__name__).info(
        f"Processing log created: {log_path}",
        extra={"recipe": recipe_name},
    )

    return log_path
