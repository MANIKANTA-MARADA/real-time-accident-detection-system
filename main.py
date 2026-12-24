"""
main.py - Real-Time Accident Detection System (single-command entry point).

    python main.py

Pipeline per frame:
  video input -> YOLO detect+track -> motion analysis -> accident decision
  -> evidence capture (image + clip) -> database record -> email/SMS alert

Keys in the display window:
  q = quit          s = manual screenshot
"""
from __future__ import annotations

import sys
import time

import cv2

from config import CONFIG
from src.logger import get_logger

log = get_logger("main")

BANNER = r"""
=========================================================
   REAL-TIME ACCIDENT DETECTION SYSTEM  (YOLO + OpenCV)
=========================================================
"""

GREEN, RED, YELLOW, WHITE = (80, 200, 80), (0, 0, 255), (0, 220, 255), (255, 255, 255)


def annotate(frame, detections, tracks, accident_active):
    """Draw boxes, IDs, speeds and status banner on the frame."""
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        tid = det["track_id"]
        color = GREEN if det["label"] != "person" else YELLOW
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        speed = tracks[tid].speed if tid in tracks else 0.0
        label = f"{det['label']}#{tid if tid is not None else '?'} {speed:.0f}px/f"
        cv2.putText(frame, label, (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    status = "!!! ACCIDENT DETECTED !!!" if accident_active else "MONITORING"
    color = RED if accident_active else GREEN
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 32), (30, 30, 30), -1)
    cv2.putText(frame, status, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                color, 2, cv2.LINE_AA)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(frame, stamp, (frame.shape[1] - 210, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
    return frame


def run() -> int:
    print(BANNER)
    CONFIG.ensure_folders()

    # Imports done here so folder/config errors surface first with clear text
    from src.accident import AccidentDetector
    from src.alerts import AlertManager
    from src.database import Database, now_str
    from src.detector import ModelError, VehicleDetector
    from src.evidence import EvidenceRecorder
    from src.location import get_location
    from src.tracker import MotionTracker
    from src.video_source import VideoSource, VideoSourceError

    try:
        detector = VehicleDetector()
    except ModelError as exc:
        log.error("%s", exc)
        return 1

    try:
        database = Database()
    except Exception as exc:
        log.error("Database unavailable: %s", exc)
        return 1

    alert_manager = AlertManager()
    motion = MotionTracker()
    accident_detector = AccidentDetector()
    location = get_location()

    display = bool(CONFIG.output.get("display_window", True))
    accident_flash_until = 0.0
    frame_count, t0 = 0, time.time()

    try:
        with VideoSource() as source:
            evidence = EvidenceRecorder(fps=source.fps)
            log.info("System running. Press 'q' in the window to quit.")
            for frame in source.frames():
                frame_count += 1
                try:
                    detections = detector.track(frame)
                except Exception as exc:
                    log.error("Detection error on frame %d: %s", frame_count, exc)
                    continue

                tracks = motion.update(detections)
                model_conf = detector.detect_accident_direct(frame)
                event = accident_detector.check(tracks, model_conf)

                annotated = annotate(frame, detections, tracks,
                                     time.time() < accident_flash_until)
                evidence.push(annotated)

                if event is not None:
                    accident_flash_until = time.time() + 5.0
                    annotated = annotate(frame.copy(), detections, tracks, True)
                    image_path, video_path = evidence.capture(annotated)
                    when = now_str()
                    accident_id = database.insert_accident({
                        "timestamp": when,
                        "camera_name": location.camera_name,
                        "source": CONFIG.input.source_type,
                        "latitude": location.latitude,
                        "longitude": location.longitude,
                        "address": location.address,
                        "confidence": event.confidence,
                        "score": event.score,
                        "reasons": event.summary,
                        "vehicles": ",".join(map(str, event.vehicles)),
                        "image_path": image_path,
                        "video_path": video_path,
                    })
                    status = alert_manager.send(location, when,
                                                event.confidence,
                                                event.summary, image_path)
                    database.update_alert_status(accident_id,
                                                 status["email"],
                                                 status["sms"],
                                                 status["mode"])

                if display:
                    cv2.imshow("Accident Detection - press q to quit", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        log.info("Quit requested by user.")
                        break
                    if key == ord("s"):
                        path = CONFIG.resolve("screenshots") / f"manual_{int(time.time())}.jpg"
                        cv2.imwrite(str(path), annotated)
                        log.info("Manual screenshot: %s", path)

                if frame_count % 300 == 0:
                    fps = frame_count / max(1e-6, time.time() - t0)
                    log.info("Processed %d frames (%.1f FPS), tracks=%d, "
                             "accidents=%d", frame_count, fps, len(tracks),
                             database.count())
            evidence.close()
    except VideoSourceError as exc:
        log.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        log.info("Interrupted by user (Ctrl+C).")
    finally:
        cv2.destroyAllWindows()

    log.info("Session ended. Total accidents recorded: %d", database.count())
    print("\nView records:  python dashboard.py   "
          "(or: streamlit run dashboard.py)")
    return 0


if __name__ == "__main__":
    sys.exit(run())
