"""
tracker.py - Per-vehicle motion history built on top of YOLO track IDs.

Maintains, for every tracked object: recent centre positions, smoothed
speed (px/frame), acceleration, and bounding box history. The accident
module reads these to detect collisions.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional

import numpy as np

HISTORY = 30  # frames of history kept per track


@dataclass
class Track:
    track_id: int
    label: str
    centers: Deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=HISTORY))
    boxes: Deque[tuple[int, int, int, int]] = field(default_factory=lambda: deque(maxlen=HISTORY))
    speeds: Deque[float] = field(default_factory=lambda: deque(maxlen=HISTORY))
    missed: int = 0
    stationary_frames: int = 0

    @property
    def box(self) -> Optional[tuple[int, int, int, int]]:
        return self.boxes[-1] if self.boxes else None

    @property
    def speed(self) -> float:
        """Smoothed current speed (px/frame)."""
        if len(self.speeds) < 2:
            return 0.0
        recent = list(self.speeds)[-5:]
        return float(np.mean(recent))

    @property
    def peak_speed(self) -> float:
        return float(max(self.speeds)) if self.speeds else 0.0

    @property
    def acceleration(self) -> float:
        """Change in speed over the last few frames (px/frame^2)."""
        if len(self.speeds) < 6:
            return 0.0
        recent = list(self.speeds)
        return float(np.mean(recent[-3:]) - np.mean(recent[-6:-3]))

    def update(self, box: tuple[int, int, int, int]) -> None:
        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0
        if self.centers:
            px, py = self.centers[-1]
            speed = float(np.hypot(cx - px, cy - py))
            self.speeds.append(speed)
            self.stationary_frames = self.stationary_frames + 1 if speed < 1.5 else 0
        self.centers.append((cx, cy))
        self.boxes.append(box)
        self.missed = 0


class MotionTracker:
    """Keeps Track objects in sync with YOLO detections."""

    def __init__(self, max_missed: int = 30) -> None:
        self.tracks: dict[int, Track] = {}
        self.max_missed = max_missed

    def update(self, detections: list[dict]) -> dict[int, Track]:
        seen: set[int] = set()
        for det in detections:
            tid = det["track_id"]
            if tid is None:
                continue
            track = self.tracks.get(tid)
            if track is None:
                track = Track(track_id=tid, label=det["label"])
                self.tracks[tid] = track
            track.update(det["box"])
            seen.add(tid)

        # Age out tracks that disappeared
        for tid in list(self.tracks):
            if tid not in seen:
                self.tracks[tid].missed += 1
                if self.tracks[tid].missed > self.max_missed:
                    del self.tracks[tid]
        return self.tracks


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection-over-Union of two xyxy boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(area_a + area_b - inter)
