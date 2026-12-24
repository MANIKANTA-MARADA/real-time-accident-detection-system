"""
alerts.py - Emergency alert dispatch (Email + SMS) with offline mock mode.

Behaviour (config: alerts.mode):
  "auto" - use real SMTP / Twilio if credentials exist in .env,
           otherwise fall back to MOCK (prints + logs the alert).
  "mock" - always mock (safe for demos, works fully offline).
  "off"  - alerts disabled.

Every alert (real or mock) is written to logs/alerts.log as an audit trail.
"""
from __future__ import annotations

import smtplib
import time
from email.message import EmailMessage
from pathlib import Path

from config import CONFIG
from src.location import Location
from src.logger import get_alert_logger, get_logger

log = get_logger("alerts")
alert_log = get_alert_logger()


def _split(csv: str) -> list[str]:
    return [x.strip() for x in str(csv or "").split(",") if x.strip()]


def build_message(location: Location, when: str, confidence: float,
                  details: str, image_path: str) -> str:
    return (
        "EMERGENCY - ROAD ACCIDENT DETECTED\n"
        f"Camera    : {location.camera_name}\n"
        f"Time      : {when}\n"
        f"Location  : {location.address}\n"
        f"Map       : {location.maps_link}\n"
        f"Confidence: {confidence:.0%}\n"
        f"Evidence  : {image_path}\n"
        f"Details   : {details}\n"
        "Please dispatch emergency services immediately."
    )


class AlertManager:
    def __init__(self) -> None:
        cfg = CONFIG.alerts
        sec = CONFIG.secrets
        self.enabled = bool(cfg.get("enabled", True)) and cfg.get("mode") != "off"
        self.mode = cfg.get("mode", "auto")
        self.min_gap = float(cfg.get("min_seconds_between_alerts", 60))
        self._last_sent = 0.0

        self.email_ok = all([sec.smtp_host, sec.smtp_user, sec.smtp_password])
        self.sms_ok = all([sec.twilio_sid, sec.twilio_token, sec.twilio_from])
        self.use_real_email = self.mode == "auto" and self.email_ok
        self.use_real_sms = self.mode == "auto" and self.sms_ok

        log.info("AlertManager ready (mode=%s, real_email=%s, real_sms=%s)",
                 self.mode, self.use_real_email, self.use_real_sms)

    # ------------------------------------------------------------------
    def send(self, location: Location, when: str, confidence: float,
             details: str, image_path: str) -> dict:
        """Dispatch alerts. Returns status dict for the database."""
        result = {"email": False, "sms": False, "mode": "off"}
        if not self.enabled:
            return result
        if time.time() - self._last_sent < self.min_gap:
            log.info("Alert suppressed (rate limit)")
            return result
        self._last_sent = time.time()

        message = build_message(location, when, confidence, details, image_path)
        subject = f"ACCIDENT ALERT - {location.camera_name} - {when}"

        if CONFIG.alerts.get("send_email", True):
            result["email"] = (self._send_email(subject, message, image_path)
                               if self.use_real_email
                               else self._mock("EMAIL", message))
        if CONFIG.alerts.get("send_sms", True):
            result["sms"] = (self._send_sms(message)
                             if self.use_real_sms
                             else self._mock("SMS", message))
        result["mode"] = "real" if (self.use_real_email or self.use_real_sms) else "mock"
        return result

    # ------------------------------------------------------------------
    def _mock(self, channel: str, message: str) -> bool:
        banner = f"[MOCK {channel} ALERT - configure .env for real delivery]"
        print(f"\n{'=' * 60}\n{banner}\n{message}\n{'=' * 60}\n")
        alert_log.info("%s | %s", banner, message.replace("\n", " | "))
        return True

    def _send_email(self, subject: str, body: str, image_path: str) -> bool:
        sec = CONFIG.secrets
        recipients = _split(CONFIG.alerts.get("email_recipients", ""))
        if not recipients:
            log.warning("No email recipients configured")
            return False
        try:
            msg = EmailMessage()
            msg["Subject"] = subject
            msg["From"] = sec.email_from or sec.smtp_user
            msg["To"] = ", ".join(recipients)
            msg.set_content(body)
            img = Path(image_path)
            if img.exists():
                msg.add_attachment(img.read_bytes(), maintype="image",
                                   subtype="jpeg", filename=img.name)
            with smtplib.SMTP(sec.smtp_host, sec.smtp_port, timeout=15) as smtp:
                smtp.starttls()
                smtp.login(sec.smtp_user, sec.smtp_password)
                smtp.send_message(msg)
            alert_log.info("REAL EMAIL sent to %s | %s", recipients, subject)
            log.info("Email alert sent to %s", recipients)
            return True
        except Exception as exc:
            log.error("Email alert FAILED (%s) - falling back to mock", exc)
            return self._mock("EMAIL-FALLBACK", body)

    def _send_sms(self, body: str) -> bool:
        sec = CONFIG.secrets
        recipients = _split(CONFIG.alerts.get("sms_recipients", ""))
        if not recipients:
            log.warning("No SMS recipients configured")
            return False
        try:
            from twilio.rest import Client
            client = Client(sec.twilio_sid, sec.twilio_token)
            short = body if len(body) <= 1500 else body[:1500]
            for number in recipients:
                client.messages.create(body=short, from_=sec.twilio_from,
                                       to=number)
            alert_log.info("REAL SMS sent to %s", recipients)
            log.info("SMS alert sent to %s", recipients)
            return True
        except Exception as exc:
            log.error("SMS alert FAILED (%s) - falling back to mock", exc)
            return self._mock("SMS-FALLBACK", body)
