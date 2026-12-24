# Dataset — where to place your data

The system works **without any dataset** (pretrained YOLOv8 + collision
heuristics). A dataset is only needed if you want to **train your own
accident model** with `python train.py`.

## Folder layout (YOLO format)

```
dataset/
├── data.yaml                 <- class names + split paths (already provided)
├── images/
│   ├── train/                <- training images (.jpg/.png)
│   └── val/                  <- validation images (~20% of total)
└── labels/
    ├── train/                <- one .txt per training image
    └── val/                  <- one .txt per validation image
```

Each label file has one line per object:

```
<class_id> <x_center> <y_center> <width> <height>      (all normalized 0–1)
```

Example `images/train/crash_001.jpg` → `labels/train/crash_001.txt`:

```
0 0.512 0.634 0.310 0.220
1 0.201 0.550 0.120 0.098
```

Class ids come from `data.yaml`: `0 = accident`, `1 = vehicle`.

## Where to get accident datasets

- Roboflow Universe — search "accident detection" (exports directly in
  YOLOv8 format; download and copy the `images/` and `labels/` folders here)
- Kaggle — "Road Accident Detection", "Car Crash Dataset (CCD)"
- Your own CCTV footage — extract frames with OpenCV, annotate with
  Roboflow, LabelImg, or CVAT, export as YOLO format

Aim for at least 500 accident images (2000+ recommended) with a 80/20
train/val split.

## Train

```
python train.py --epochs 50 --batch 8
```

Best weights are auto-copied to `weights/accident_best.pt`. Enable them in
`config.yaml`:

```yaml
model:
  accident_weights: "weights/accident_best.pt"
```
