"""Logging utilities."""
from __future__ import annotations
import logging


def setup_logging(name: str = "foggydetect", level: int = logging.INFO) -> logging.Logger:
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        level=level,
    )
    return logging.getLogger(name)
