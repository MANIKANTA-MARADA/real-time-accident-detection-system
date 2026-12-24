"""
setup_check.py - One-shot environment verification.

    python setup_check.py

Checks: Python version, required packages, GPU/CUDA, FFmpeg, webcam,
folders, database, and .env configuration. Run this FIRST after install.
"""
from __future__ import annotations

import importlib
import shutil
import subprocess
import sys

OK, FAIL, WARN = "[ OK ]", "[FAIL]", "[WARN]"


def check(label: str, ok: bool, hint: str = "", warn: bool = False) -> bool:
    tag = OK if ok else (WARN if warn else FAIL)
    print(f"{tag} {label}")
    if not ok and hint:
        print(f"       -> {hint}")
    return ok


def main() -> int:
    print("=" * 60)
    print(" ENVIRONMENT CHECK - Accident Detection System")
    print("=" * 60)
    problems = 0

    # Python version
    version_ok = sys.version_info >= (3, 11)
    if not check(f"Python {sys.version.split()[0]} (need 3.11+)", version_ok,
                 "Install Python 3.11+ from https://www.python.org/downloads/"):
        problems += 1

    # Packages
    for module, pip_name in [
        ("cv2", "opencv-python"), ("numpy", "numpy"), ("yaml", "PyYAML"),
        ("dotenv", "python-dotenv"), ("ultralytics", "ultralytics"),
        ("torch", "torch"), ("streamlit", "streamlit"),
        ("pandas", "pandas"), ("plotly", "plotly"),
    ]:
        try:
            importlib.import_module(module)
            check(f"package: {pip_name}", True)
        except ImportError:
            check(f"package: {pip_name}", False,
                  f"pip install {pip_name}   (or: pip install -r requirements.txt)")
            problems += 1

    # GPU
    try:
        import torch
        cuda = torch.cuda.is_available()
        name = torch.cuda.get_device_name(0) if cuda else "none"
        check(f"CUDA GPU: {name}", True) if cuda else check(
            "CUDA GPU not detected - will run on CPU (slower but works)",
            True, warn=True)
    except Exception:
        check("torch not importable - GPU check skipped", False, warn=True)

    # FFmpeg (optional, improves video codec support)
    check("FFmpeg on PATH", shutil.which("ffmpeg") is not None,
          "Optional. Install: winget install Gyan.FFmpeg  (then reopen terminal)",
          warn=True)

    # NVIDIA driver
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True,
                             timeout=10)
        check("NVIDIA driver (nvidia-smi)", out.returncode == 0,
              "No NVIDIA GPU/driver - CPU mode will be used", warn=True)
    except Exception:
        check("NVIDIA driver not found - CPU mode will be used", True, warn=True)

    # Config + folders + database
    try:
        from config import CONFIG
        CONFIG.ensure_folders()
        check("config.yaml loaded and folders created", True)
        check(f"compute device resolved: {CONFIG.device}", True)
        from src.database import Database
        Database()
        check("SQLite database ready (database/accidents.db)", True)
        email_ok = bool(CONFIG.secrets.smtp_user and CONFIG.secrets.smtp_password)
        sms_ok = bool(CONFIG.secrets.twilio_sid)
        check(f"Email alerts: {'REAL' if email_ok else 'MOCK (no .env creds)'}",
              True, warn=not email_ok)
        check(f"SMS alerts: {'REAL' if sms_ok else 'MOCK (no .env creds)'}",
              True, warn=not sms_ok)
    except SystemExit as exc:
        check("configuration", False, str(exc))
        problems += 1
    except Exception as exc:
        check("config/database init", False, str(exc))
        problems += 1

    # Webcam (only if configured as source)
    try:
        from config import CONFIG
        if CONFIG.input.source_type in ("webcam", "usb"):
            import cv2
            cap = cv2.VideoCapture(int(CONFIG.input.get("camera_index", 0)),
                                   cv2.CAP_DSHOW)
            ok = cap.isOpened()
            cap.release()
            check(f"camera index {CONFIG.input.get('camera_index', 0)} opens",
                  ok, "Check camera connection / privacy settings, or switch "
                      "input.source_type to 'file' in config.yaml")
            if not ok:
                problems += 1
    except Exception:
        pass

    print("=" * 60)
    if problems:
        print(f"RESULT: {problems} problem(s) found - fix the [FAIL] items above.")
        return 1
    print("RESULT: environment is ready.  Run:  python main.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
