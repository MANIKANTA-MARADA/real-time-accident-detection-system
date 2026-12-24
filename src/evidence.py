"""
evidence.py - Accident evidence capture.

Keeps a rolling buffer of recent frames so that when an accident fires we
can save:
  * a JPG of the accident frame (screenshots/ + alerts/)
  * an MP4 clip covering N seconds before and after the event (alerts/)
"""
from __future__ import annotations

import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Deque, Optional

import cv2
import numpy as np

from config import CONFIG
from src.logger import get_logger

log = get_logger("evidence")


class EvidenceRecorder:
    def __init__(self, fps: float = 25.0) -> None:
        self.fps = max(5.0, min(fps, 60.0))
        pre = float(CONFIG.accident.get("clip_pre_sec", 5))
        self.post_frames_needed = int(float(CONFIG.accident.get("clip_post_sec", 5)) * self.fps)
        self.buffer: Deque[np.ndarray] = deque(maxlen=int(pre * self.fps))

        self.alerts_dir = CONFIG.resolve(CONFIG.output.get("alerts_dir", "alerts"))
        self.shots_dir = CONFIG.resolve(CONFIG.output.get("screenshots_dir", "screenshots"))
        self.alerts_dir.mkdir(parents=True, exist_ok=True)
        self.shots_dir.mkdir(parents=True, exist_ok=True)

        self._writer: Optional[cv2.VideoWriter] = None
        self._post_remaining = 0
        self._current_video: Optional[Path] = None

    # ------------------------------------------------------------------
    def push(self, frame: np.ndarray) -> None:
        """Call once per frame. Feeds the pre-buffer and any open clip."""
        self.buffer.append(frame.copy())
        if self._writer is not None:
            self._writer.write(frame)
            self._post_remaining -= 1
            if self._post_remaining <= 0:
                self._finish_clip()

    # ------------------------------------------------------------------
    def capture(self, annotated_frame: np.ndarray) -> tuple[str, str]:
        """Save accident image + start the evidence clip.
        Returns (image_path, video_path)."""
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        image_path = self.alerts_dir / f"accident_{stamp}.jpg"
        cv2.imwrite(str(image_path), annotated_frame)
        # Copy into screenshots/ too for easy browsing
        cv2.imwrite(str(self.shots_dir / f"accident_{stamp}.jpg"), annotated_frame)
        log.info("Accident image saved: %s", image_path)

        video_path = self.alerts_dir / f"accident_{stamp}.mp4"
        h, w = annotated_frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(video_path), fourcc, self.fps, (w, h))
        if not self._writer.isOpened():
            log.error("Could not open video writer (missing codecs?). "
                      "Clip will be skipped.")
            self._writer = None
            return str(image_path), ""

        # Dump the pre-accident buffer first
        for buffered in self.buffer:
            if buffered.shape[:2] == (h, w):
                self._writer.write(buffered)
        self._post_remaining = self.post_frames_needed
        self._current_video = video_path
        log.info("Evidence clip recording: %s", video_path)
        return str(image_path), str(video_path)

    def _finish_clip(self) -> None:
        if self._writer is not None:
            self._writer.release()
            log.info("Evidence clip finished: %s", self._current_video)
        self._writer = None
        self._current_video = None

    def close(self) -> None:
        self._finish_clip()
