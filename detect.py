"""
detect.py - Standalone vehicle detection / inference (no accident logic).

Examples:
    python detect.py                              # use source from config.yaml
    python detect.py --source videos/traffic.mp4  # a video file
    python detect.py --source 0                   # webcam index
    python detect.py --source images/crash.jpg --save
Output annotated media is written to output/.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from config import CONFIG
from src.logger import get_logger

log = get_logger("detect")


def main() -> int:
    parser = argparse.ArgumentParser(description="YOLO vehicle detection")
    parser.add_argument("--source", default=None,
                        help="camera index, video path, or image path "
                             "(default: from config.yaml)")
    parser.add_argument("--save", action="store_true",
                        help="save annotated output to output/")
    parser.add_argument("--conf", type=float,
                        default=float(CONFIG.model.confidence_threshold))
    args = parser.parse_args()

    CONFIG.ensure_folders()
    from src.detector import ModelError, VehicleDetector
    try:
        detector = VehicleDetector()
    except ModelError as exc:
        log.error("%s", exc)
        return 1

    out_dir = CONFIG.resolve(CONFIG.output.get("base_dir", "output"))

    # ----- image input ------------------------------------------------
    if args.source and Path(args.source).suffix.lower() in (
            ".jpg", ".jpeg", ".png", ".bmp"):
        img = cv2.imread(args.source)
        if img is None:
            log.error("Cannot read image: %s", args.source)
            return 1
        for det in detector.track(img):
            x1, y1, x2, y2 = det["box"]
            cv2.rectangle(img, (x1, y1), (x2, y2), (80, 200, 80), 2)
            cv2.putText(img, f"{det['label']} {det['conf']:.2f}",
                        (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (80, 200, 80), 2)
        out = out_dir / f"detected_{Path(args.source).name}"
        cv2.imwrite(str(out), img)
        log.info("Saved: %s", out)
        cv2.imshow("Detection (any key to close)", img)
        cv2.waitKey(0)
        return 0

    # ----- video / camera input ---------------------------------------
    if args.source is not None:
        src = int(args.source) if args.source.isdigit() else args.source
        cap = cv2.VideoCapture(src)
    else:
        from src.video_source import VideoSource
        cap = VideoSource().open().cap

    if not cap or not cap.isOpened():
        log.error("Could not open source: %s", args.source)
        return 1

    writer = None
    if args.save:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_path = out_dir / f"detect_{int(time.time())}.mp4"
        writer = cv2.VideoWriter(str(out_path),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        log.info("Recording to %s", out_path)

    log.info("Running detection - press q to quit")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for det in detector.track(frame):
            x1, y1, x2, y2 = det["box"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 200, 80), 2)
            cv2.putText(frame, f"{det['label']}#{det['track_id']} {det['conf']:.2f}",
                        (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (80, 200, 80), 1)
        if writer:
            writer.write(frame)
        cv2.imshow("detect.py - press q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
