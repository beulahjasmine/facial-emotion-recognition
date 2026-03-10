# utils/helpers.py
# Shared config, drawing utilities, and helper functions

import cv2
import numpy as np
import os
from datetime import datetime

# ─────────────────────────────────────────────────────────────
# CONFIGURATION  — edit these before running
# ─────────────────────────────────────────────────────────────
CONFIG = {
    "camera_index":    0,        # 0 = default webcam
    "frame_width":     1280,
    "frame_height":    720,
    "yolo_model":      "yolov8n.pt",   # n=fast, s=balanced, m=accurate
    "detection_conf":  0.45,
    "skip_frames":     2,              # process every Nth frame
    "emotion_interval":5,              # run CNN emotion every N frames
    "scene_interval":  15,             # run scene classification every N frames
    "snapshot_dir":    "data/snapshots",
    "logs_dir":        "data/logs",
    "reports_dir":     "data/reports",
}

# Emotions the CNN can detect (FER / DeepFace standard)
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

# Emotion → colour (BGR) for bounding box
EMOTION_COLORS = {
    "Happy":    (0,   210,  80),
    "Sad":      (200,  80,   0),
    "Angry":    (0,    40, 230),
    "Fear":     (0,   180, 200),
    "Surprise": (0,   200, 255),
    "Disgust":  (60,   0,  180),
    "Neutral":  (160, 160, 160),
    "Unknown":  (120, 120, 120),
}

# Emoji per emotion (for dashboard)
EMOTION_EMOJI = {
    "Happy":    "😊",
    "Sad":      "😢",
    "Angry":    "😠",
    "Fear":     "😨",
    "Surprise": "😮",
    "Disgust":  "🤢",
    "Neutral":  "😐",
    "Unknown":  "❓",
}

# YOLO COCO classes relevant to scene understanding
SCENE_OBJECTS = {
    0:  "person",
    56: "chair",
    60: "table",
    62: "tv",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "phone",
    73: "book",
    74: "clock",
    75: "vase",
    39: "bottle",
    41: "cup",
}

OBJECT_COLORS = {
    "person":   (0,  200,  80),
    "phone":    (0,   50, 230),
    "laptop":   (200,140,   0),
    "book":     (0,  160, 220),
    "chair":    (160,160, 160),
    "table":    (130,130, 130),
    "default":  (100,180, 255),
}


def get_obj_color(label: str) -> tuple:
    return OBJECT_COLORS.get(label.lower(), OBJECT_COLORS["default"])


def draw_detection_box(frame, x1, y1, x2, y2, label: str,
                       conf: float, emotion: str = None):
    """Draw a styled bounding box with optional emotion tag."""
    color = EMOTION_COLORS.get(emotion, get_obj_color(label)) if emotion else get_obj_color(label)

    # Main rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Build text
    if emotion and emotion != "Unknown":
        emoji = EMOTION_EMOJI.get(emotion, "")
        text  = f"{label}  {emoji}{emotion} {conf:.0%}"
    else:
        text = f"{label} {conf:.0%}"

    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 8, y1), color, -1)
    cv2.putText(frame, text, (x1 + 4, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def draw_hud(frame, stats: dict):
    """Draw a translucent HUD overlay at the top of the frame."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 72), (15, 15, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    # Title
    cv2.putText(frame, "VISUAL RECOGNITION SYSTEM", (12, 24),
                cv2.FONT_HERSHEY_DUPLEX, 0.68, (80, 200, 255), 1, cv2.LINE_AA)

    # Stats row
    ts    = datetime.now().strftime("%H:%M:%S")
    scene = stats.get("scene", "Analysing…")
    text  = (f"Faces:{stats.get('faces',0)}  "
             f"Emotion:{stats.get('dominant_emotion','—')}  "
             f"Scene:{scene}  "
             f"Objects:{stats.get('objects',0)}  "
             f"{ts}")
    cv2.putText(frame, text, (12, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (210, 210, 210), 1, cv2.LINE_AA)

    # Scene label bottom-right
    scene_text = f"Scene: {scene}"
    (sw, _), _ = cv2.getTextSize(scene_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.putText(frame, scene_text, (w - sw - 14, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 220, 255), 1, cv2.LINE_AA)
    return frame


def ensure_dirs():
    for key in ["snapshot_dir", "logs_dir", "reports_dir"]:
        os.makedirs(CONFIG[key], exist_ok=True)


def save_snapshot(frame, tag: str = "snap"):
    ensure_dirs()
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(CONFIG["snapshot_dir"], f"{tag}_{ts}.jpg")
    cv2.imwrite(path, frame)
    print(f"[INFO] Snapshot saved → {path}")
    return path
