"""
location.py - Accident location provider (Google Maps or offline mock).

If GOOGLE_MAPS_API_KEY is set in .env AND location.use_google_maps is true,
a live reverse-geocode is attempted. In every other case (or on any network
failure) the static camera location from config.yaml is returned, so the
system always works offline.
"""
from __future__ import annotations

from dataclasses import dataclass

from config import CONFIG
from src.logger import get_logger

log = get_logger("location")


@dataclass
class Location:
    camera_name: str
    latitude: float
    longitude: float
    address: str
    source: str  # "google_maps" | "mock"

    @property
    def maps_link(self) -> str:
        return f"https://www.google.com/maps?q={self.latitude},{self.longitude}"


def get_location() -> Location:
    cfg = CONFIG.location
    static = Location(
        camera_name=cfg.get("camera_name", "Camera"),
        latitude=float(cfg.get("latitude", 0.0)),
        longitude=float(cfg.get("longitude", 0.0)),
        address=cfg.get("address", "Unknown location"),
        source="mock",
    )
    if not (cfg.get("use_google_maps", False) and CONFIG.secrets.gmaps_key):
        return static

    try:
        import requests
        resp = requests.get(
            "https://maps.googleapis.com/maps/api/geocode/json",
            params={"latlng": f"{static.latitude},{static.longitude}",
                    "key": CONFIG.secrets.gmaps_key},
            timeout=5,
        )
        data = resp.json()
        if data.get("status") == "OK" and data.get("results"):
            static.address = data["results"][0]["formatted_address"]
            static.source = "google_maps"
            log.info("Google Maps reverse-geocode OK")
        else:
            log.warning("Google Maps returned status=%s - using mock address",
                        data.get("status"))
    except Exception as exc:
        log.warning("Google Maps unavailable (%s) - using offline address", exc)
    return static
