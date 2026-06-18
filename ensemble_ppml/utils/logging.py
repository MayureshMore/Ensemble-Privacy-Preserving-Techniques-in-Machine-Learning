"""Lightweight console logging.

We attach a dedicated handler to our own logger (rather than relying on
``logging.basicConfig``) because imported libraries may configure the root logger
first, which would otherwise swallow our INFO messages.
"""
from __future__ import annotations

import logging
import sys

_LOGGER_NAME = "ensemble_ppml"
_CONFIGURED = False


def get_logger(name: str = _LOGGER_NAME, level: int = logging.INFO) -> logging.Logger:
    global _CONFIGURED
    logger = logging.getLogger(name)
    if not _CONFIGURED:
        handler = logging.StreamHandler(stream=sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False  # don't double-log via the root logger
        _CONFIGURED = True
    return logger
