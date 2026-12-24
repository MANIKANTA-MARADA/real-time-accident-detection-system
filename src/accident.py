"""
accident.py - Hybrid accident decision engine.

Signals (each adds points to an evidence score):
  +2  two vehicle boxes overlap heavily (possible collision)
  +2  a fast-moving vehicle suddenly loses most of its speed
  +1  sharp acceleration/direction jerk
  +1  vehicle stationary right after being fast (post-impact stop)
  +4  custom-trained accident model fires directly (if configured)

An accident event is raised when the score >= accident.score_threshold.
A cooldown prevents duplicate events for the same incident.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from config import CONFIG
from src.logger import get_logger
from src.tracker import Track, iou

log = get_logger("accident")

VEHICLE_LABELS = {"car", "motorcycle", "bus", "truck", "bicycle"}


@dataclass
class AccidentEvent:
    timestamp: float
    score: int
    reasons: list[str]
    vehicles: list[int]          # track ids involved
    boxes: list[tuple[int, int, int, int]]
    model_confidence: float = 0.0

    @property
    def confidence(self) -> float:
        """Normalised 0-1 confidence for reporting."""
        if self.model_confidence:
            return self.model_confidence
        return min(1.0, self.score / 8.0)

    @property
    def summary(self) -> str:
        return "; ".join(self.reasons)


@dataclass
class AccidentDetector:
    last_event_time: float = 0.0
    _recent_pairs: dict = field(default_factory=dict)

    def check(self, tracks: dict[int, Track],
              model_conf: float | None = None) -> AccidentEvent | None:
        cfg = CONFIG.accident
        now = time.time()
        if now - self.last_event_time < float(cfg.cooldown_sec):
            return None

        score = 0
        reasons: list[str] = []
        involved: list[int] = []
        boxes: list[tuple[int, int, int, int]] = []

        vehicles = [t for t in tracks.values()
                    if t.label in VEHICLE_LABELS and t.box is not None
                    and t.missed == 0]

        # --- Signal 1: heavy box overlap between two vehicles ----------
        for i in range(len(vehicles)):
            for j in range(i + 1, len(vehicles)):
                a, b = vehicles[i], vehicles[j]
                overlap = iou(a.box, b.box)
                if overlap >= float(cfg.overlap_iou):
                    moving = max(a.peak_speed, b.peak_speed) >= float(cfg.min_active_speed)
                    if moving:
                        score += 2
                        reasons.append(
                            f"vehicles #{a.track_id} & #{b.track_id} "
                            f"overlap IoU={overlap:.2f}")
                        involved += [a.track_id, b.track_id]
                        boxes += [a.box, b.box]

        # --- Signals 2-4: per-vehicle motion anomalies -----------------
        for t in vehicles:
            had_speed = t.peak_speed >= float(cfg.min_active_speed)
            if had_speed and t.peak_speed > 0:
                drop = 1.0 - (t.speed / t.peak_speed)
                if drop >= float(cfg.sudden_stop_ratio):
                    score += 2
                    reasons.append(f"#{t.track_id} sudden stop "
                                   f"({t.peak_speed:.1f}->{t.speed:.1f} px/f)")
                    _add(involved, boxes, t)
            if abs(t.acceleration) >= float(cfg.accel_jerk_threshold):
                score += 1
                reasons.append(f"#{t.track_id} sharp jerk "
                               f"(a={t.acceleration:.1f})")
                _add(involved, boxes, t)
            if had_speed and t.stationary_frames >= int(cfg.stationary_frames):
                score += 1
                reasons.append(f"#{t.track_id} stopped after impact")
                _add(involved, boxes, t)

        # --- Signal 5: custom accident model ---------------------------
        if model_conf is not None:
            score += 4
            reasons.append(f"accident model confidence {model_conf:.2f}")

        if score >= int(cfg.score_threshold) and reasons:
            self.last_event_time = now
            event = AccidentEvent(
                timestamp=now, score=score, reasons=reasons,
                vehicles=sorted(set(involved)), boxes=boxes,
                model_confidence=model_conf or 0.0,
            )
            log.warning("ACCIDENT DETECTED (score=%d): %s", score, event.summary)
            return event
        return None


def _add(involved: list[int], boxes: list, t: Track) -> None:
    if t.track_id not in involved:
        involved.append(t.track_id)
        if t.box:
            boxes.append(t.box)
