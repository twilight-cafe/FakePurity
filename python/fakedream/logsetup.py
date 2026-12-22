"""Logging setup: one console handler, one size-rotated file handler."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

LEVELS = {
    "trace": logging.DEBUG,
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
    "off": logging.CRITICAL + 10,
}

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def configure_logging(
    *,
    level: str,
    log_file: Optional[Path],
    console: bool,
    max_bytes: int = 10 * 1024 * 1024,
    max_files: int = 5,
) -> logging.Logger:
    """Install handlers on the ``fakedream`` logger and return it."""

    logger = logging.getLogger("fakedream")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(LEVELS[level])
    logger.propagate = False
    formatter = logging.Formatter(_FORMAT)

    if console:
        stream = logging.StreamHandler(stream=sys.stderr)
        stream.setFormatter(formatter)
        logger.addHandler(stream)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        rotating = RotatingFileHandler(
            log_file,
            maxBytes=max_bytes,
            backupCount=max_files,
            encoding="utf-8",
            delay=True,
        )
        rotating.setFormatter(formatter)
        logger.addHandler(rotating)

    if not logger.handlers:
        logger.addHandler(logging.NullHandler())
    return logger
