"""
logger.py - Professional rotating-file logging.

Creates three log files under logs/:
    application.log  - everything (INFO+)
    error.log        - warnings and errors only
    alerts.log       - accident alert audit trail

Usage:
    from src.logger import get_logger, get_alert_logger
    log = get_logger(__name__)
    log.info("hello")
"""
from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from config import CONFIG

_INITIALISED = False
_FMT = logging.Formatter(
    "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S"
)


def _file_handler(path: Path, level: int) -> RotatingFileHandler:
    handler = RotatingFileHandler(
        path,
        maxBytes=int(CONFIG.logging.get("max_bytes", 5_242_880)),
        backupCount=int(CONFIG.logging.get("backup_count", 3)),
        encoding="utf-8",
    )
    handler.setLevel(level)
    handler.setFormatter(_FMT)
    return handler


def _init() -> None:
    global _INITIALISED
    if _INITIALISED:
        return
    log_dir = CONFIG.resolve(CONFIG.logging.get("dir", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(getattr(logging, str(CONFIG.logging.get("level", "INFO")).upper(), logging.INFO))

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(_FMT)
    root.addHandler(console)
    root.addHandler(_file_handler(log_dir / "application.log", logging.INFO))
    root.addHandler(_file_handler(log_dir / "error.log", logging.WARNING))

    alerts = logging.getLogger("alerts")
    alerts.addHandler(_file_handler(log_dir / "alerts.log", logging.INFO))

    # Quieten noisy third-party loggers
    for noisy in ("urllib3", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _INITIALISED = True


def get_logger(name: str = "app") -> logging.Logger:
    _init()
    return logging.getLogger(name)


def get_alert_logger() -> logging.Logger:
    _init()
    return logging.getLogger("alerts")
