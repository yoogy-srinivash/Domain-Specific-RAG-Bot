"""Structured application logging without leaking secrets."""

from __future__ import annotations

import logging
import sys
from typing import Optional

from app.config import get_settings


def configure_logging(level: Optional[str] = None) -> logging.Logger:
    """Configure root logger with concise structured formatting."""
    settings = get_settings()
    log_level = (level or settings.log_level).upper()

    root = logging.getLogger("rag_platform")
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        root.addHandler(handler)
    root.setLevel(getattr(logging, log_level, logging.INFO))
    root.propagate = False
    return root


def get_logger(name: str) -> logging.Logger:
    """Get a namespaced child logger."""
    configure_logging()
    return logging.getLogger(f"rag_platform.{name}")
