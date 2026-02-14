"""
Centralized logging with file and console output.
Low-confidence extractions are logged to a separate file for review.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from app.config import settings


def setup_logger(name: str = "invoice_system") -> logging.Logger:
    """Configure and return the application logger."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger  # already configured

    logger.setLevel(getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO))

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # General log file
    log_file = settings.LOG_DIR / "app.log"
    fh = logging.FileHandler(str(log_file), encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


def get_low_confidence_logger() -> logging.Logger:
    """Separate logger for flagging low-confidence extraction results."""
    logger = logging.getLogger("low_confidence")
    if logger.handlers:
        return logger

    logger.setLevel(logging.WARNING)

    fmt = logging.Formatter(
        "%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    lc_file = settings.LOG_DIR / "low_confidence.log"
    fh = logging.FileHandler(str(lc_file), encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


logger = setup_logger()
low_confidence_logger = get_low_confidence_logger()




