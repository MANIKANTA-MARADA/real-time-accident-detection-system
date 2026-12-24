"""
train.py - Train a custom YOLO accident-detection model.

Dataset layout expected (see dataset/README.md):
    dataset/images/train, dataset/images/val
    dataset/labels/train, dataset/labels/val
    dataset/data.yaml

Examples:
    python train.py
    python train.py --epochs 100 --batch 16 --model yolov8s.pt

After training, the best weights are copied to weights/accident_best.pt.
Point config.yaml -> model.accident_weights at that file to enable the
custom model inside main.py.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from config import CONFIG
from src.logger import get_logger

log = get_logger("train")


def main() -> int:
    cfg = CONFIG.training
    parser = argparse.ArgumentParser(description="Train YOLO accident model")
    parser.add_argument("--data", default=str(CONFIG.resolve(cfg.data_yaml)))
    parser.add_argument("--epochs", type=int, default=int(cfg.epochs))
    parser.add_argument("--batch", type=int, default=int(cfg.batch))
    parser.add_argument("--imgsz", type=int, default=int(cfg.image_size))
    parser.add_argument("--model", default=cfg.base_model)
    parser.add_argument("--name", default=cfg.run_name)
    args = parser.parse_args()

    CONFIG.ensure_folders()

    data_yaml = Path(args.data)
    if not data_yaml.exists():
        log.error("Dataset config not found: %s\n"
                  "Create dataset/data.yaml and place images/labels as "
                  "described in dataset/README.md", data_yaml)
        return 1

    try:
        from ultralytics import YOLO
    except ImportError:
        log.error("ultralytics not installed - run: pip install -r requirements.txt")
        return 1

    device = CONFIG.device
    log.info("Training %s on %s (device=%s, epochs=%d, batch=%d)",
             args.model, data_yaml, device, args.epochs, args.batch)

    model = YOLO(args.model)
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=device,
        project=str(CONFIG.resolve(cfg.project_dir)),
        name=args.name,
        exist_ok=True,
        patience=15,
    )

    best = Path(results.save_dir) / "weights" / "best.pt"
    if best.exists():
        target = CONFIG.resolve("weights/accident_best.pt")
        shutil.copy2(best, target)
        log.info("Best weights copied to %s", target)
        print("\nDone. To use the model, edit config.yaml:\n"
              '  model:\n    accident_weights: "weights/accident_best.pt"')
    else:
        log.warning("Training finished but best.pt not found at %s", best)
    return 0


if __name__ == "__main__":
    sys.exit(main())
