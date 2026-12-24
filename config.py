"""
config.py - Central configuration loader.

Loads config.yaml + .env (secrets) into one dot-accessible object.
Every other module imports `from config import CONFIG`.

Run standalone to validate your configuration:
    python config.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_FILE = PROJECT_ROOT / "config.yaml"

# Folders auto-created on first run (requirement: auto folder creation)
REQUIRED_FOLDERS = [
    "weights", "dataset", "dataset/images/train", "dataset/images/val",
    "dataset/labels/train", "dataset/labels/val", "logs", "reports",
    "output", "screenshots", "videos", "alerts", "database", "models",
]


class _Section:
    """Dot-access wrapper around a dict: cfg.model.confidence_threshold"""

    def __init__(self, data: dict[str, Any]):
        for key, value in data.items():
            setattr(self, key, _Section(value) if isinstance(value, dict) else value)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __repr__(self) -> str:  # pragma: no cover
        return f"_Section({self.__dict__})"


class Config(_Section):
    def __init__(self) -> None:
        if not CONFIG_FILE.exists():
            sys.exit(f"[CONFIG ERROR] Missing config file: {CONFIG_FILE}\n"
                     f"Restore it from the repository or re-download the project.")
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
        except yaml.YAMLError as exc:
            sys.exit(f"[CONFIG ERROR] config.yaml is not valid YAML:\n{exc}")

        super().__init__(data)

        # Secrets from .env (never stored in config.yaml)
        load_dotenv(PROJECT_ROOT / ".env")
        self.secrets = _Section({
            "smtp_host": os.getenv("SMTP_HOST", ""),
            "smtp_port": int(os.getenv("SMTP_PORT", "587") or 587),
            "smtp_user": os.getenv("SMTP_USER", ""),
            "smtp_password": os.getenv("SMTP_PASSWORD", ""),
            "email_from": os.getenv("EMAIL_FROM", ""),
            "twilio_sid": os.getenv("TWILIO_ACCOUNT_SID", ""),
            "twilio_token": os.getenv("TWILIO_AUTH_TOKEN", ""),
            "twilio_from": os.getenv("TWILIO_FROM_NUMBER", ""),
            "gmaps_key": os.getenv("GOOGLE_MAPS_API_KEY", ""),
        })
        self.project_root = PROJECT_ROOT
        self._validate()

    # ------------------------------------------------------------------
    def _validate(self) -> None:
        errors: list[str] = []
        st = self.input.get("source_type", "webcam")
        if st not in ("webcam", "usb", "ip", "rtsp", "file"):
            errors.append(f"input.source_type '{st}' invalid "
                          f"(use webcam|usb|ip|rtsp|file)")
        if st in ("ip", "rtsp") and not self.input.get("camera_url"):
            errors.append("input.camera_url must be set for ip/rtsp sources")
        if not (0.0 < float(self.model.confidence_threshold) <= 1.0):
            errors.append("model.confidence_threshold must be in (0, 1]")
        if errors:
            sys.exit("[CONFIG ERROR]\n  - " + "\n  - ".join(errors))

    # ------------------------------------------------------------------
    def resolve(self, relative: str) -> Path:
        """Resolve a path from config relative to the project root."""
        p = Path(relative)
        return p if p.is_absolute() else self.project_root / p

    def ensure_folders(self) -> None:
        """Create every required folder (safe to call repeatedly)."""
        for folder in REQUIRED_FOLDERS:
            (self.project_root / folder).mkdir(parents=True, exist_ok=True)

    @property
    def device(self) -> str:
        """Resolve 'auto' -> cuda if available, else cpu."""
        requested = str(self.model.get("device", "auto")).lower()
        if requested != "auto":
            return requested
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"


CONFIG = Config()


if __name__ == "__main__":
    CONFIG.ensure_folders()
    print("Configuration OK")
    print(f"  Project root : {CONFIG.project_root}")
    print(f"  Input source : {CONFIG.input.source_type}")
    print(f"  Model        : {CONFIG.model.vehicle_weights}")
    print(f"  Device       : {CONFIG.device}")
    print(f"  Alerts mode  : {CONFIG.alerts.mode}")
    print(f"  Email set up : {bool(CONFIG.secrets.smtp_user and CONFIG.secrets.smtp_password)}")
    print(f"  SMS set up   : {bool(CONFIG.secrets.twilio_sid)}")
    print("  All required folders created/verified.")
