"""
detector.py - YOLO vehicle detection + built-in ByteTrack tracking.

Wraps ultralytics YOLO with:
  * automatic GPU/CPU device selection (config: model.device = auto)
  * automatic download of official weights if missing
  * corrupted-weights detection with a clear error message
  * optional second custom-trained "accident" model

Returned detections:
    {"track_id": int|None, "cls": int, "label": str,
     "conf": float, "box": (x1, y1, x2, y2)}
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from config import CONFIG
from src.logger import get_logger

log = get_logger("detector")


class ModelError(RuntimeError):
    """Raised for missing/corrupted weights or model load failures."""


def _load_model(weights: str):
    """Load a YOLO model with friendly error handling."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # missing dependency
        raise ModelError(
            "ultralytics is not installed. Activate the venv and run:\n"
            "    pip install -r requirements.txt"
        ) from exc

    weights_path = Path(weights)
    if not weights_path.is_absolute() and not weights_path.exists():
        local = CONFIG.resolve(f"weights/{weights}")
        if local.exists():
            weights_path = local

    is_official = weights_path.name.startswith(("yolov8", "yolov5", "yolo11"))
    if not weights_path.exists() and not is_official:
        raise ModelError(
            f"Model weights not found: {weights}\n"
            f"Put your .pt file in the weights/ folder, or use an official "
            f"model name like 'yolov8n.pt' (auto-downloaded)."
        )
    try:
        model = YOLO(str(weights_path) if weights_path.exists() else weights)
    except Exception as exc:
        raise ModelError(
            f"Failed to load weights '{weights}'. The file may be corrupted - "
            f"delete it and re-download / re-train. Details: {exc}"
        ) from exc
    return model


class VehicleDetector:
    """Detects and tracks vehicles frame-by-frame."""

    def __init__(self) -> None:
        self.device = CONFIG.device
        log.info("Loading vehicle model '%s' on device '%s'",
                 CONFIG.model.vehicle_weights, self.device)
        self.model = _load_model(CONFIG.model.vehicle_weights)
        self.names = self.model.names

        self.classes = list(CONFIG.model.vehicle_classes)
        if CONFIG.model.get("track_persons", False) and 0 not in self.classes:
            self.classes.append(0)  # COCO person

        self.accident_model = None
        acc_weights = CONFIG.model.get("accident_weights", "")
        if acc_weights:
            log.info("Loading custom accident model '%s'", acc_weights)
            self.accident_model = _load_model(acc_weights)

    # ------------------------------------------------------------------
    def track(self, frame: np.ndarray) -> list[dict]:
        """Run detection + ByteTrack on one frame; returns detection dicts."""
        results = self.model.track(
            frame,
            persist=True,
            conf=float(CONFIG.model.confidence_threshold),
            iou=float(CONFIG.model.iou_threshold),
            classes=self.classes,
            imgsz=int(CONFIG.model.get("image_size", 640)),
            device=self.device,
            tracker="bytetrack.yaml",
            verbose=False,
        )
        detections: list[dict] = []
        boxes = results[0].boxes
        if boxes is None:
            return detections
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls = int(box.cls[0])
            track_id = int(box.id[0]) if box.id is not None else None
            detections.append({
                "track_id": track_id,
                "cls": cls,
                "label": self.names.get(cls, str(cls)),
                "conf": float(box.conf[0]),
                "box": (int(x1), int(y1), int(x2), int(y2)),
            })
        return detections

    # ------------------------------------------------------------------
    def detect_accident_direct(self, frame: np.ndarray) -> Optional[float]:
        """If a custom accident model is configured, return its best
        'accident' confidence on this frame (else None)."""
        if self.accident_model is None:
            return None
        results = self.accident_model.predict(
            frame,
            conf=float(CONFIG.accident.get("model_confidence", 0.5)),
            device=self.device,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return None
        return float(max(b.conf[0] for b in boxes))
