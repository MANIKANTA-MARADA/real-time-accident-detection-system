"""
video_source.py - Unified video input with automatic reconnection.

Supports: webcam | usb | ip | rtsp | file  (set in config.yaml -> input)

Usage:
    from src.video_source import VideoSource
    with VideoSource() as source:
        for frame in source.frames():
            ...
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

from config import CONFIG
from src.logger import get_logger

log = get_logger("video")


class VideoSourceError(RuntimeError):
    """Raised when a video source cannot be opened or recovered."""


class VideoSource:
    """Opens the configured input and yields frames, reconnecting on failure."""

    def __init__(self) -> None:
        cfg = CONFIG.input
        self.source_type: str = cfg.source_type
        self.is_file = self.source_type == "file"
        self.loop_video = bool(cfg.get("loop_video", False))
        self.process_width = int(cfg.get("process_width", 0))
        self.frame_skip = int(cfg.get("frame_skip", 0))
        self.reconnect_attempts = int(cfg.get("reconnect_attempts", 5))
        self.reconnect_delay = float(cfg.get("reconnect_delay_sec", 3))
        self.cap: Optional[cv2.VideoCapture] = None
        self.fps: float = 25.0

    # ------------------------------------------------------------------
    def _target(self):
        cfg = CONFIG.input
        if self.source_type in ("webcam", "usb"):
            return int(cfg.get("camera_index", 0))
        if self.source_type in ("ip", "rtsp"):
            url = cfg.get("camera_url", "")
            if not url:
                raise VideoSourceError("camera_url is empty in config.yaml")
            return url
        if self.source_type == "file":
            video_path = cfg.get("video_path", "")

            # If video_path is empty, open Windows File Explorer
            # so the user can select a video manually.
            if not video_path:
                try:
                    import tkinter as tk
                    from tkinter import filedialog

                    root = tk.Tk()
                    root.withdraw()
                    root.attributes("-topmost", True)

                    path = filedialog.askopenfilename(
                        title="Select Accident Detection Video",
                        filetypes=[
                            ("Video files", "*.mp4 *.avi *.mkv *.mov"),
                            ("MP4 files", "*.mp4"),
                            ("All files", "*.*"),
                        ],
                    )

                    root.destroy()

                except Exception as exc:
                    raise VideoSourceError(
                        f"Could not open video file selector: {exc}"
                    ) from exc

                if not path:
                    raise VideoSourceError("No video selected.")

                return str(path)

            # If a video_path is provided in config.yaml,
            # continue using that configured path.
            path = CONFIG.resolve(video_path)

            if not Path(path).exists():
                raise VideoSourceError(
                    f"Video file not found: {path}\n"
                    f"Select a valid video or set input.video_path in config.yaml"
                )

            return str(path)
        raise VideoSourceError(f"Unknown source_type: {self.source_type}")

    # ------------------------------------------------------------------
    def open(self) -> "VideoSource":
        target = self._target()
        backend = cv2.CAP_DSHOW if isinstance(target, int) else cv2.CAP_ANY
        log.info("Opening %s source: %s", self.source_type, target)
        self.cap = cv2.VideoCapture(target, backend)
        if not self.cap.isOpened():
            # Retry without DirectShow (some Windows drivers need default backend)
            self.cap = cv2.VideoCapture(target)
        if not self.cap.isOpened():
            raise VideoSourceError(
                f"Could not open {self.source_type} source '{target}'. "
                f"Check camera connection / URL / file path."
            )
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if fps and 1 < fps < 240:
            self.fps = fps
        log.info("Source opened (fps=%.1f)", self.fps)
        return self

    def _reconnect(self) -> bool:
        if self.is_file:
            return False
        for attempt in range(1, self.reconnect_attempts + 1):
            log.warning("Camera lost - reconnect attempt %d/%d",
                        attempt, self.reconnect_attempts)
            time.sleep(self.reconnect_delay)
            try:
                self.release()
                self.open()
                return True
            except VideoSourceError:
                continue
        return False

    # ------------------------------------------------------------------
    def frames(self) -> Iterator[np.ndarray]:
        """Yield BGR frames forever (until source ends or user quits)."""
        if self.cap is None:
            self.open()
        skipped = 0
        while True:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                if self.is_file and self.loop_video:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                if self.is_file:
                    log.info("End of video file.")
                    return
                if not self._reconnect():
                    raise VideoSourceError(
                        "Camera disconnected and reconnection failed.")
                continue

            if self.frame_skip and skipped < self.frame_skip:
                skipped += 1
                continue
            skipped = 0

            if self.process_width and frame.shape[1] > self.process_width:
                scale = self.process_width / frame.shape[1]
                frame = cv2.resize(frame, None, fx=scale, fy=scale,
                                   interpolation=cv2.INTER_AREA)
            yield frame

    # ------------------------------------------------------------------
    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self) -> "VideoSource":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.release()
