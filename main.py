# main.py
# ─────────────────────────────────────────────────────────────
# Visual Recognition & Scene Understanding System
# Run this file for live webcam detection window
#
# Controls:
#   Q  →  Quit and save report
#   S  →  Save snapshot
#   R  →  Print session report to console
# ─────────────────────────────────────────────────────────────

import cv2
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from detector         import ObjectDetector
from emotion_analyser import EmotionAnalyser
from scene_classifier import SceneClassifier
from analytics        import Analytics
from utils.helpers    import CONFIG, ensure_dirs, save_snapshot, draw_hud, EMOTION_COLORS

LOG_INTERVAL    = 20   # log stats every N frames
EMOTION_EVERY   = CONFIG["emotion_interval"]
SCENE_EVERY     = CONFIG["scene_interval"]


def main():
    print("=" * 58)
    print("  VISUAL RECOGNITION & SCENE UNDERSTANDING SYSTEM")
    print("  Q=Quit   S=Snapshot   R=Report")
    print("=" * 58)

    ensure_dirs()

    detector  = ObjectDetector()
    emotion   = EmotionAnalyser()
    scene_clf = SceneClassifier()
    analytics = Analytics()

    cap = cv2.VideoCapture(CONFIG["camera_index"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CONFIG["frame_width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG["frame_height"])

    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {CONFIG['camera_index']}")
        print("[TIP]   Change camera_index in utils/helpers.py")
        return

    print(f"[INFO] Camera ready. Running…")

    frame_idx   = 0
    last_scene  = "Analysing…"
    last_stats  = {"faces": 0, "objects": 0, "dominant_emotion": "Neutral"}
    last_dist   = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Camera read failed.")
            break

        frame_idx += 1

        if frame_idx % CONFIG["skip_frames"] != 0:
            cv2.imshow("Visual Recognition System  [Q / S / R]", frame)
        else:
            # ── 1. Object Detection (YOLO) ─────────────────
            frame, detections, face_rois, counts = detector.detect(frame)

            # ── 2. Emotion Analysis (CNN) ──────────────────
            if face_rois and frame_idx % EMOTION_EVERY == 0:
                # Analyse each detected face
                dominant_result = {"emotion": "Neutral", "confidence": 0}
                for (ax, ay, fw, fh, face_gray, face_bgr) in face_rois:
                    result = emotion.analyse(face_bgr)
                    em     = result.get("emotion", "Neutral")
                    conf   = result.get("confidence", 0)

                    # Draw face emotion box
                    color = EMOTION_COLORS.get(em, (150,150,150))
                    cv2.rectangle(frame, (ax, ay), (ax+fw, ay+fh), color, 2)
                    cv2.putText(frame, f"{em} {conf:.0%}",
                                (ax, ay - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                color, 1, cv2.LINE_AA)

                    if conf > dominant_result["confidence"]:
                        dominant_result = result

                last_stats["dominant_emotion"] = dominant_result.get("emotion", "Neutral")
                last_dist = emotion.get_emotion_distribution()

            # Annotate object boxes
            frame = detector.annotate(frame, detections)

            # ── 3. Scene Classification ────────────────────
            if frame_idx % SCENE_EVERY == 0:
                last_scene = scene_clf.classify(counts)

            # ── 4. Build stats ─────────────────────────────
            last_stats["faces"]   = len(face_rois)
            last_stats["objects"] = len(detections)
            last_stats["scene"]   = last_scene

            # ── 5. HUD overlay ─────────────────────────────
            frame = draw_hud(frame, last_stats)

            # ── 6. Log analytics ───────────────────────────
            if frame_idx % LOG_INTERVAL == 0:
                analytics.record(
                    frame_idx, last_stats, last_dist,
                    last_scene, scene_clf.get_scene_confidence()
                )

            cv2.imshow("Visual Recognition System  [Q / S / R]", frame)

        # ── Key controls ──────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if   key == ord('q'):
            print("\n[INFO] Quitting…")
            break
        elif key == ord('s'):
            save_snapshot(frame)
        elif key == ord('r'):
            analytics.save_report()

    cap.release()
    cv2.destroyAllWindows()
    print("\n[INFO] Session ended. Saving report…")
    analytics.save_report()


if __name__ == "__main__":
    main()
