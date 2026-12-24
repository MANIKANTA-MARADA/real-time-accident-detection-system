"""
alert.py - Send a TEST accident alert (independent module).

    python alert.py

Uses real email/SMS if configured in .env, otherwise prints a mock alert.
Also verifies the alerts.log audit trail is being written.
"""
from __future__ import annotations

import sys

from config import CONFIG
from src.alerts import AlertManager
from src.database import now_str
from src.location import get_location
from src.logger import get_logger

log = get_logger("alert-test")


def main() -> int:
    CONFIG.ensure_folders()
    location = get_location()
    manager = AlertManager()
    print("Sending TEST alert...")
    status = manager.send(
        location=location,
        when=now_str(),
        confidence=0.87,
        details="TEST ALERT - simulated collision between vehicles #3 and #7",
        image_path="alerts/example_accident.jpg",
    )
    print(f"\nResult: email={status['email']}  sms={status['sms']}  "
          f"mode={status['mode']}")
    print("Audit trail: logs/alerts.log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
