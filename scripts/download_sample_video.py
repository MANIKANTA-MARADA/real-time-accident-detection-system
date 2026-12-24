"""
download_sample_video.py - Fetch a small public-domain traffic video for
offline demos, saved to videos/sample_traffic.mp4.

    python scripts/download_sample_video.py

If the download fails (no internet), use ANY dashcam/CCTV/traffic mp4:
copy it to videos/ and set input.video_path in config.yaml.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CONFIG  # noqa: E402

# Public sample videos (tried in order)
URLS = [
    "https://github.com/intel-iot-devkit/sample-videos/raw/master/car-detection.mp4",
    "https://github.com/intel-iot-devkit/sample-videos/raw/master/person-bicycle-car-detection.mp4",
]


def main() -> int:
    import requests
    CONFIG.ensure_folders()
    target = CONFIG.resolve("videos/sample_traffic.mp4")
    if target.exists():
        print(f"Already exists: {target}")
        return 0
    for url in URLS:
        try:
            print(f"Downloading {url} ...")
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            target.write_bytes(resp.content)
            print(f"Saved: {target}  ({len(resp.content) / 1e6:.1f} MB)")
            print("Set config.yaml -> input.source_type: file  to use it.")
            return 0
        except Exception as exc:
            print(f"  failed: {exc}")
    print("Could not download. Place any traffic .mp4 in videos/ manually.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
