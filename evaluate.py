"""
evaluate.py - Evaluate a trained model on the validation split.

Examples:
    python evaluate.py                                   # accident_best.pt
    python evaluate.py --weights models/accident_yolo/weights/best.pt

Prints mAP50, mAP50-95, precision and recall, and writes a text report
to reports/evaluation_<timestamp>.txt.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from config import CONFIG
from src.logger import get_logger

log = get_logger("evaluate")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate YOLO model")
    parser.add_argument("--weights", default="weights/accident_best.pt")
    parser.add_argument("--data",
                        default=str(CONFIG.resolve(CONFIG.training.data_yaml)))
    args = parser.parse_args()

    CONFIG.ensure_folders()
    weights = CONFIG.resolve(args.weights)
    if not Path(weights).exists():
        log.error("Weights not found: %s\nTrain first:  python train.py", weights)
        return 1
    if not Path(args.data).exists():
        log.error("Dataset config not found: %s", args.data)
        return 1

    from ultralytics import YOLO
    model = YOLO(str(weights))
    metrics = model.val(data=args.data, device=CONFIG.device)

    lines = [
        "MODEL EVALUATION REPORT",
        f"Weights   : {weights}",
        f"Dataset   : {args.data}",
        f"mAP50     : {metrics.box.map50:.4f}",
        f"mAP50-95  : {metrics.box.map:.4f}",
        f"Precision : {metrics.box.mp:.4f}",
        f"Recall    : {metrics.box.mr:.4f}",
    ]
    report = "\n".join(lines)
    print("\n" + report)

    out = CONFIG.resolve("reports") / f"evaluation_{int(time.time())}.txt"
    out.write_text(report, encoding="utf-8")
    log.info("Report saved: %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
