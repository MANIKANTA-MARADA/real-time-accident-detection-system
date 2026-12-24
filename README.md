# Real-Time Accident Detection Using YOLO and OpenCV

Deep learning–based real-time road accident detection and emergency alert
system. Processes live CCTV/webcam/video streams with YOLOv8, tracks
vehicles, detects collisions, captures evidence (image + video clip),
stores records in SQLite, shows a Streamlit dashboard, and dispatches
email/SMS alerts (with full offline mock mode).

**Mentor:** Dr. Surya Kiran Chebrolu (Emp ID: 8135)

---

## Table of Contents

1. [How the system works](#1-how-the-system-works)
2. [Required software](#2-required-software)
3. [Python installation](#3-python-installation)
4. [NVIDIA driver check & CUDA (optional)](#4-nvidia-driver-check--cuda-optional)
5. [Git installation](#5-git-installation)
6. [VS Code & extensions](#6-vs-code--extensions)
7. [FFmpeg installation (optional)](#7-ffmpeg-installation-optional)
8. [Project setup (venv + dependencies)](#8-project-setup)
9. [Environment variables (.env)](#9-environment-variables-env)
10. [Configuration (config.yaml)](#10-configuration-configyaml)
11. [Folder structure](#11-folder-structure)
12. [Running the system](#12-running-the-system)
13. [Training / evaluation / inference commands](#13-training--evaluation--inference-commands)
14. [Dashboard](#14-dashboard)
15. [What you should see on screen](#15-what-you-should-see-on-screen)
16. [Common errors and fixes](#16-common-errors-and-fixes)
17. [Module reference](#17-module-reference)

---

## 1. How the system works

```
Video source (webcam / USB / IP / RTSP / MP4)
        │
        ▼
YOLOv8 detection + ByteTrack tracking      (src/detector.py)
        │
        ▼
Per-vehicle motion history                 (src/tracker.py)
        │
        ▼
Hybrid accident decision engine            (src/accident.py)
  • box-overlap collision  • sudden stop  • jerk  • post-impact stop
  • optional custom-trained accident model
        │ accident?
        ▼
Evidence capture: JPG + pre/post MP4 clip  (src/evidence.py)
SQLite record                              (src/database.py)
Email + SMS alert (real or mock)           (src/alerts.py)
Location + Google Maps link                (src/location.py)
        │
        ▼
Streamlit dashboard                        (dashboard.py)
```

Why hybrid? The collision heuristics work **immediately** with pretrained
YOLOv8 (no dataset needed). When you later train a custom accident model
(`train.py`), it plugs in on top and adds a strong direct signal.

---

## 2. Required software

| Software | Version | Required? | Purpose |
|---|---|---|---|
| Windows 11 | — | Yes | OS |
| Python | 3.11+ | Yes | Runtime |
| Git | latest | Recommended | Version control |
| VS Code | latest | Recommended | IDE |
| NVIDIA driver + CUDA | 12.x | Optional | GPU acceleration |
| FFmpeg | latest | Optional | Extra video codec support |
| Webcam or any traffic .mp4 | — | Yes (one of them) | Input |

---

## 3. Python installation

1. Download Python 3.11+ from <https://www.python.org/downloads/windows/>
2. Run the installer — **tick "Add python.exe to PATH"** — Install Now.
3. Verify (CMD or PowerShell):

```bat
python --version
pip --version
```

Expected: `Python 3.11.x` (or newer) and a pip version.

Alternative via winget (PowerShell):

```powershell
winget install Python.Python.3.12
```

---

## 4. NVIDIA driver check & CUDA (optional)

The system **auto-detects** GPU. No GPU → it runs on CPU automatically.

**Step 1 — check driver:**

```bat
nvidia-smi
```

- Table appears → you have an NVIDIA GPU + driver. Note the "CUDA Version"
  in the top-right (e.g. 12.4).
- `'nvidia-smi' is not recognized` → no NVIDIA GPU/driver. **Skip this
  section** — everything works on CPU.

**Step 2 — (GPU only) install CUDA-enabled PyTorch.** Do this **inside the
venv, before** `pip install -r requirements.txt` (section 8):

```bat
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

**Step 3 — verify after full install:**

```bat
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU mode')"
```

Update GPU drivers if needed: <https://www.nvidia.com/Download/index.aspx>

---

## 5. Git installation

```powershell
winget install Git.Git
```

or download from <https://git-scm.com/download/win>. Verify:

```bat
git --version
```

Optional — put the project under version control:

```bat
cd accident-detection-system
git init
git add .
git commit -m "Initial commit - accident detection system"
```

---

## 6. VS Code & extensions

```powershell
winget install Microsoft.VisualStudioCode
```

Install extensions (run in CMD/PowerShell):

```bat
code --install-extension ms-python.python
code --install-extension ms-python.vscode-pylance
code --install-extension ms-python.debugpy
code --install-extension ms-toolsai.jupyter
code --install-extension redhat.vscode-yaml
```

Open the project: `code accident-detection-system`

The included `.vscode/settings.json` auto-selects the venv interpreter, and
`.vscode/launch.json` gives Run/Debug configs (F5) for every module:
main, detect, train, evaluate, alert test, dashboard, environment check.

---

## 7. FFmpeg installation (optional)

Improves codec support for some mp4/RTSP streams (OpenCV bundles its own
FFmpeg, so this is usually optional).

```powershell
winget install Gyan.FFmpeg
```

Close and reopen the terminal, then verify:

```bat
ffmpeg -version
```

Manual alternative: download from <https://www.gyan.dev/ffmpeg/builds/>,
extract to `C:\ffmpeg`, then add `C:\ffmpeg\bin` to PATH:
Settings → System → About → Advanced system settings → Environment
Variables → Path → New → `C:\ffmpeg\bin`.

---

## 8. Project setup

Open a terminal in the project folder (`accident-detection-system`).

**CMD:**

```bat
cd accident-detection-system
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip

REM (GPU only - see section 4)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
python setup_check.py
```

**PowerShell:**

```powershell
cd accident-detection-system
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # GPU only
pip install -r requirements.txt
python setup_check.py
```

> PowerShell blocks script activation? Run once:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

`setup_check.py` verifies Python, packages, GPU, FFmpeg, camera, config,
folders and the database, and tells you exactly what to fix.

All required folders (`weights/ dataset/ logs/ reports/ output/
screenshots/ videos/ alerts/ database/ models/`) and the SQLite tables are
**auto-created on first run** — no manual creation needed.

**Optional — download an offline demo video:**

```bat
python scripts\download_sample_video.py
```

---

## 9. Environment variables (.env)

Secrets live in `.env` (never in config.yaml, never committed to git).

**CMD:** `copy .env.example .env` **PowerShell:** `Copy-Item .env.example .env`

Edit `.env` and fill what you have:

- **Email:** SMTP_HOST / SMTP_PORT / SMTP_USER / SMTP_PASSWORD. For Gmail
  create an App Password: <https://myaccount.google.com/apppasswords>
- **SMS:** Twilio SID / auth token / from-number from
  <https://console.twilio.com>
- **Google Maps key:** optional, for live reverse geocoding.

**Everything is optional.** With an empty `.env` the system runs in **mock
mode**: alerts are printed to the console and written to `logs/alerts.log`,
and the static location from `config.yaml` is used — every feature is
demonstrable fully offline.

---

## 10. Configuration (config.yaml)

One file controls everything — no code changes needed:

| Section | What you change there |
|---|---|
| `model` | YOLO weights, confidence threshold, device (auto/cpu/cuda), classes |
| `input` | source type (webcam/usb/ip/rtsp/file), camera index/URL, video path |
| `accident` | collision sensitivity, cooldown, evidence clip length |
| `location` | camera name, latitude/longitude, address |
| `alerts` | on/off, mode (auto/mock/off), recipients, rate limit |
| `database` | SQLite path |
| `output` | output folders, display window on/off |
| `logging` | level, rotation size |
| `training` | epochs, batch, base model |

**Switching input source** — edit `input.source_type`:

```yaml
input:
  source_type: "webcam"   # laptop camera (index 0)
  # source_type: "usb"    # + camera_index: 1
  # source_type: "file"   # + video_path: "videos/sample_traffic.mp4"
  # source_type: "rtsp"   # + camera_url: "rtsp://user:pass@192.168.1.10:554/stream1"
  # source_type: "ip"     # + camera_url: "http://192.168.1.20:8080/video"
```

Validate any change with: `python config.py`

---

## 11. Folder structure

```
accident-detection-system/
├── main.py               # FULL system - single command entry point
├── detect.py             # detection-only inference
├── train.py              # train custom accident model
├── evaluate.py           # model evaluation (mAP/precision/recall)
├── dashboard.py          # Streamlit dashboard
├── alert.py              # standalone alert test
├── setup_check.py        # environment verification
├── config.py             # config loader (run to validate config)
├── config.yaml           # ALL settings
├── requirements.txt
├── .env.example          # copy to .env, fill secrets
├── .vscode/              # launch.json + settings.json
├── scripts/
│   └── download_sample_video.py
├── src/                  # core package
│   ├── detector.py       # YOLO + ByteTrack wrapper, GPU auto-detect
│   ├── tracker.py        # per-vehicle motion history (speed/accel)
│   ├── accident.py       # hybrid accident decision engine
│   ├── evidence.py       # JPG + pre/post-event MP4 capture
│   ├── database.py       # SQLite store (auto-creates tables)
│   ├── alerts.py         # email/SMS with mock fallback
│   ├── location.py       # Google Maps or offline mock location
│   ├── video_source.py   # all input types + auto-reconnect
│   └── logger.py         # rotating logs
├── dataset/              # your training data (see dataset/README.md)
├── weights/              # model weights (.pt)
├── models/               # training runs output
├── videos/               # input/recorded videos
├── alerts/               # accident evidence (jpg + mp4 per event)
├── screenshots/          # accident + manual screenshots
├── output/               # detect.py outputs
├── logs/                 # application.log, error.log, alerts.log
├── reports/              # evaluation reports
└── database/             # accidents.db (SQLite)
```

Auto-created folders are not shipped in the zip — the first run of any
module creates them.

---

## 12. Running the system

**One command runs everything:**

```bat
venv\Scripts\activate
python main.py
```

This loads the YOLO model (auto-downloads `yolov8n.pt` on first run,
~6 MB), opens the configured source, detects and tracks vehicles, detects
accidents, captures evidence, writes the database and logs, and sends
alerts. Window keys: `q` quit, `s` manual screenshot.

Then view results:

```bat
python dashboard.py
```

Every module also runs independently:

```bat
python setup_check.py
python config.py
python detect.py
python alert.py
python train.py
python evaluate.py
python dashboard.py
python main.py
```

---

## 13. Training / evaluation / inference commands

```bat
REM ---- Training (needs dataset/ - see dataset/README.md) ----
python train.py
python train.py --epochs 100 --batch 16 --model yolov8s.pt

REM ---- Evaluation ----
python evaluate.py
python evaluate.py --weights models\accident_yolo\weights\best.pt

REM ---- Inference / testing ----
python detect.py
python detect.py --source 0
python detect.py --source videos\sample_traffic.mp4 --save
python detect.py --source path\to\image.jpg --save

REM ---- Full deployment (local) ----
python main.py
python dashboard.py
```

After training, enable the custom model in `config.yaml`:

```yaml
model:
  accident_weights: "weights/accident_best.pt"
```

---

## 14. Dashboard

```bat
python dashboard.py
```

(equivalently `streamlit run dashboard.py`) — opens
<http://localhost:8501> with: KPI cards (total / today / alerts sent / avg
confidence), accidents-per-day chart, full records table, evidence image
gallery, and tail views of all three log files.

---

## 15. What you should see on screen

**`python setup_check.py`** — a checklist of `[ OK ] / [WARN] / [FAIL]`
lines for Python, each package, GPU, FFmpeg, config, database, camera,
ending with "RESULT: environment is ready."

**`python main.py`** — console shows the banner, model load, device
(cuda/cpu), "System running". A window titled *Accident Detection* shows
the live feed with: green boxes labelled `car#3 12px/f` around vehicles, a
dark status bar on top reading **MONITORING** (green) with a timestamp.
When a collision is detected the status flashes **!!! ACCIDENT DETECTED
!!!** in red, the console prints the mock alert block, and new files
appear in `alerts/` (jpg + mp4), plus a row in the database.

**`python alert.py`** — a boxed `[MOCK EMAIL ALERT]` / `[MOCK SMS ALERT]`
message printed with camera name, time, address, maps link, confidence —
or real delivery confirmation if `.env` is configured.

**`python dashboard.py`** — browser opens with the dark Streamlit page,
four metric cards on top, a bar chart, a sortable table, and thumbnail
evidence images.

**`python train.py`** — ultralytics epoch progress bars with box/cls loss
and mAP per epoch; results saved under `models/accident_yolo/`.

*(Take your own screenshots for the report with the `s` key in the main
window — they are saved to `screenshots/`.)*

---

## 16. Common errors and fixes

| Error | Cause | Fix |
|---|---|---|
| `'python' is not recognized` | Python not on PATH | Reinstall Python, tick "Add to PATH", reopen terminal |
| `Activate.ps1 cannot be loaded` | PowerShell policy | `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` |
| `ModuleNotFoundError: ultralytics` | venv not active / deps missing | `venv\Scripts\activate` then `pip install -r requirements.txt` |
| Could not open webcam | camera busy / privacy blocked | Close other apps using the camera; Settings → Privacy → Camera → allow desktop apps; try `camera_index: 1` |
| `Video file not found` | wrong `input.video_path` | Put the mp4 in `videos/` and fix the path in config.yaml, or run `python scripts\download_sample_video.py` |
| Camera disconnected mid-run | network/USB drop | Auto-reconnect tries 5× (configurable); check cable/URL |
| `Model weights not found` / corrupted weights | bad .pt file | Official names auto-download; else delete the file and re-download/re-train |
| Torch installs CPU-only on GPU machine | wrong install order | Inside venv: `pip uninstall torch torchvision` then the cu121 command from section 4 |
| CUDA out of memory during training | batch too large | `python train.py --batch 4` or use `yolov8n.pt` |
| Alerts not delivered | missing/wrong .env creds | System auto-falls back to mock; check `logs/error.log`; Gmail needs an App Password |
| `database is locked` | dashboard + main writing simultaneously | Close one, or refresh the dashboard after runs finish |
| Very low FPS on CPU | heavy model / big frames | keep `yolov8n.pt`, set `process_width: 640`, `frame_skip: 1` |
| Evidence mp4 won't play | missing codec in player | Play with VLC, or install FFmpeg (section 7) |
| Streamlit port in use | old session | `streamlit run dashboard.py --server.port 8502` |
| Missing folders | first run interrupted | Any module recreates them; or `python config.py` |

All errors are also written to `logs/error.log` with timestamps.

---

## 17. Module reference

| File | Why it exists | Creates | Test with |
|---|---|---|---|
| `config.py` | single source of truth for settings; validates config | required folders | `python config.py` |
| `src/logger.py` | audit-grade rotating logs | `logs/*.log` | any run, then open `logs/` |
| `src/video_source.py` | one interface for 5 input types + reconnection | — | `python detect.py --source 0` |
| `src/detector.py` | YOLO load w/ GPU auto-detect + friendly errors | downloads weights | `python detect.py` |
| `src/tracker.py` | speed/acceleration per vehicle (needed for collision logic) | — | speeds shown on boxes |
| `src/accident.py` | scores collision evidence, prevents duplicate alerts | — | drive two objects together in a test video |
| `src/evidence.py` | proof for authorities: image + before/after clip | `alerts/*.jpg`, `alerts/*.mp4` | trigger an accident |
| `src/database.py` | permanent accident records | `database/accidents.db` | `python dashboard.py` |
| `src/alerts.py` | emergency notification with offline mock | `logs/alerts.log` | `python alert.py` |
| `src/location.py` | location + maps link (offline-safe) | — | `python alert.py` |
| `main.py` | wires everything into one command | all of the above | `python main.py` |
| `dashboard.py` | monitoring UI for stored accidents | — | `python dashboard.py` |
| `train.py` / `evaluate.py` | custom model lifecycle | `models/`, `reports/` | see section 13 |
| `setup_check.py` | catches setup problems before runtime | — | `python setup_check.py` |

---

*Built for local Windows 11 development — no cloud services required.
Every external API has an offline mock so the full pipeline can be
demonstrated on a laptop with just a webcam or an mp4 file.*
