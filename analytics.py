# analytics.py
# Session Analytics — logs detections, generates CSV + text report

import csv
import os
import json
from datetime import datetime, date
from collections import defaultdict, Counter
from utils.helpers import CONFIG, EMOTIONS


class Analytics:
    """
    Records per-frame detection data and generates session reports.
    """

    def __init__(self):
        self.session_start = datetime.now()
        self.today_str     = date.today().strftime("%Y-%m-%d")
        self.ts_str        = self.session_start.strftime("%Y%m%d_%H%M%S")

        os.makedirs(CONFIG["logs_dir"],    exist_ok=True)
        os.makedirs(CONFIG["reports_dir"], exist_ok=True)

        self.log_path    = os.path.join(CONFIG["logs_dir"],    f"session_{self.ts_str}.csv")
        self.report_path = os.path.join(CONFIG["reports_dir"], f"report_{self.ts_str}.txt")

        self._init_log()
        self.records     = []   # in-memory list of logged rows

    # ── Log setup ────────────────────────────────────────────────────────

    def _init_log(self):
        with open(self.log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Timestamp", "Frame", "Faces", "Dominant_Emotion",
                "Happy", "Sad", "Angry", "Neutral",
                "Fear", "Surprise", "Disgust",
                "Objects", "Scene", "Scene_Confidence"
            ])

    # ── Record a frame ───────────────────────────────────────────────────

    def record(self, frame_idx: int, detection_stats: dict,
               emotion_dist: dict, scene: str, scene_conf: float):
        """Log one frame of data. Call every N frames."""
        ts   = datetime.now().strftime("%H:%M:%S")
        row  = {
            "Timestamp":       ts,
            "Frame":           frame_idx,
            "Faces":           detection_stats.get("faces", 0),
            "Dominant_Emotion":detection_stats.get("dominant_emotion", "Neutral"),
            "Happy":           emotion_dist.get("Happy",    0),
            "Sad":             emotion_dist.get("Sad",      0),
            "Angry":           emotion_dist.get("Angry",    0),
            "Neutral":         emotion_dist.get("Neutral",  0),
            "Fear":            emotion_dist.get("Fear",     0),
            "Surprise":        emotion_dist.get("Surprise", 0),
            "Disgust":         emotion_dist.get("Disgust",  0),
            "Objects":         detection_stats.get("objects", 0),
            "Scene":           scene,
            "Scene_Confidence":scene_conf,
        }
        self.records.append(row)

        with open(self.log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            writer.writerow(row)

    # ── Session summary ──────────────────────────────────────────────────

    def get_summary(self) -> dict:
        if not self.records:
            return {}

        duration = (datetime.now() - self.session_start).total_seconds()
        faces_vals = [r["Faces"] for r in self.records]

        # Dominant scene across session
        scenes = [r["Scene"] for r in self.records]
        top_scene = Counter(scenes).most_common(1)[0][0] if scenes else "Unknown"

        # Average emotion scores
        avg_emotions = {}
        for e in EMOTIONS:
            vals = [r.get(e, 0) for r in self.records]
            avg_emotions[e] = round(sum(vals) / len(vals), 1) if vals else 0

        # Dominant emotion
        dom_emotions = [r["Dominant_Emotion"] for r in self.records]
        top_emotion  = Counter(dom_emotions).most_common(1)[0][0] if dom_emotions else "Neutral"

        return {
            "date":              self.today_str,
            "start_time":        self.session_start.strftime("%H:%M:%S"),
            "duration_seconds":  int(duration),
            "duration_minutes":  round(duration / 60, 1),
            "total_frames":      len(self.records),
            "avg_faces":         round(sum(faces_vals) / len(faces_vals), 1),
            "max_faces":         max(faces_vals),
            "dominant_scene":    top_scene,
            "dominant_emotion":  top_emotion,
            "avg_emotions":      avg_emotions,
            "log_path":          self.log_path,
            "report_path":       self.report_path,
        }

    # ── Chart data ───────────────────────────────────────────────────────

    def get_chart_data(self) -> dict:
        """Bucket data by minute for timeline charts."""
        buckets = defaultdict(lambda: defaultdict(list))
        for r in self.records:
            minute = r["Timestamp"][:5]
            buckets[minute]["faces"].append(r["Faces"])
            for e in EMOTIONS:
                buckets[minute][e].append(r.get(e, 0))

        labels = sorted(buckets.keys())

        def avg(lst):
            return round(sum(lst) / len(lst), 1) if lst else 0

        return {
            "labels": labels,
            "faces":  [avg(buckets[m]["faces"]) for m in labels],
            "emotions": {
                e: [avg(buckets[m][e]) for m in labels]
                for e in EMOTIONS
            }
        }

    # ── Text report ──────────────────────────────────────────────────────

    def save_report(self) -> str:
        """Generate and save a plain-text session report."""
        s = self.get_summary()
        if not s:
            return ""

        lines = [
            "=" * 60,
            "  VISUAL RECOGNITION & SCENE UNDERSTANDING",
            "  SESSION REPORT",
            "=" * 60,
            f"  Date              : {s['date']}",
            f"  Start Time        : {s['start_time']}",
            f"  Duration          : {s['duration_minutes']} minutes",
            f"  Frames Analysed   : {s['total_frames']}",
            "",
            "  DETECTION SUMMARY",
            "  " + "-" * 40,
            f"  Average Faces     : {s['avg_faces']}",
            f"  Max Faces         : {s['max_faces']}",
            f"  Dominant Scene    : {s['dominant_scene']}",
            f"  Dominant Emotion  : {s['dominant_emotion']}",
            "",
            "  EMOTION DISTRIBUTION (%)",
            "  " + "-" * 40,
        ]

        for emotion, val in s["avg_emotions"].items():
            bar = "█" * int(val / 5)
            lines.append(f"  {emotion:<12}: {bar} {val}%")

        lines += [
            "",
            "  FILES",
            "  " + "-" * 40,
            f"  CSV Log    : {s['log_path']}",
            f"  This Report: {s['report_path']}",
            "=" * 60,
        ]

        report_text = "\n".join(lines)
        with open(self.report_path, "w") as f:
            f.write(report_text)

        print(report_text)
        return self.report_path
