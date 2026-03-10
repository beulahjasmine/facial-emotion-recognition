# Visual Recognition & Scene Understanding System
## Setup Guide

---

## Step 1 — Install Dependencies

Open PyCharm Terminal and run:

```
pip install ultralytics opencv-python opencv-contrib-python numpy pandas Flask Pillow matplotlib
```

For better emotion accuracy (optional but recommended):
```
pip install deepface tensorflow
```
> DeepFace will download its CNN model (~50MB) automatically on first run.

---

## Step 2 — Run the Project

### Option A — Live Webcam Window:
```
python main.py
```

### Option B — Web Dashboard:
```
python dashboard/app.py
```
Then open → **http://127.0.0.1:5000**

---

## Controls (webcam window)
| Key | Action |
|-----|--------|
| Q   | Quit & save report |
| S   | Save snapshot |
| R   | Print report to console |

---

## Project Structure
```
visual_recognition/
├── main.py                  ← Run for live webcam detection
├── detector.py              ← YOLOv8 object + face detection
├── emotion_analyser.py      ← CNN emotion analysis (DeepFace / fallback)
├── scene_classifier.py      ← Scene understanding (Classroom / Office / etc.)
├── analytics.py             ← Session logging + report generator
├── dashboard/
│   ├── app.py               ← Flask dashboard server
│   └── templates/index.html ← Dashboard UI
├── utils/helpers.py         ← Config, colours, drawing utilities
├── data/
│   ├── snapshots/           ← Saved snapshot images
│   ├── logs/                ← CSV session logs (auto-created)
│   └── reports/             ← Text reports (auto-created)
└── models/                  ← YOLO model (auto-downloaded)
```

---

## What It Detects

| Module | What it does |
|--------|-------------|
| YOLOv8 | Detects persons, laptops, phones, books, chairs, tables, TV... |
| CNN (DeepFace) | Analyses facial emotion: Happy / Sad / Angry / Fear / Surprise / Disgust / Neutral |
| Haar Cascade | Locates faces inside detected person bounding boxes |
| Scene Classifier | Classifies environment: Classroom, Office, Living Room, Meeting Room, Lecture Hall |
| Analytics | Logs all data to CSV, generates session text report |

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Camera not found | Change `camera_index` to 1 in `utils/helpers.py` |
| `cv2.face` error | Run: `pip install opencv-contrib-python` |
| DeepFace slow first run | It's downloading the CNN model (~50MB), wait once |
| Low FPS | Increase `skip_frames` or `emotion_interval` in `utils/helpers.py` |
| TensorFlow install fails | Skip deepface — fallback emotion estimator works automatically |
