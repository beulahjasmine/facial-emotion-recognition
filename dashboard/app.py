# dashboard/app.py
# Flask Web Dashboard — open http://127.0.0.1:5000 after running this

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flask import Flask, render_template, jsonify, Response
import cv2, threading, time

from detector         import ObjectDetector
from emotion_analyser import EmotionAnalyser
from scene_classifier import SceneClassifier
from analytics        import Analytics
from utils.helpers    import CONFIG, ensure_dirs, EMOTION_EMOJI

app = Flask(__name__)

# ── Shared state ─────────────────────────────────────────────
detector  = None
emotion   = None
scene_clf = None
analytics = None
camera    = None

shared = {
    "faces": 0, "objects": 0, "dominant_emotion": "Neutral",
    "emotion_dist": {}, "scene": "Analysing…", "scene_conf": 0,
    "scene_breakdown": {}, "scene_desc": "",
    "counts": {},
}
frame_lock   = threading.Lock()
output_frame = None


def init():
    global detector, emotion, scene_clf, analytics, camera
    ensure_dirs()
    detector  = ObjectDetector()
    emotion   = EmotionAnalyser()
    scene_clf = SceneClassifier()
    analytics = Analytics()

    camera = cv2.VideoCapture(CONFIG["camera_index"])
    camera.set(cv2.CAP_PROP_FRAME_WIDTH,  CONFIG["frame_width"])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG["frame_height"])
    if not camera.isOpened():
        print(f"[ERROR] Camera {CONFIG['camera_index']} not found.")


def process_frames():
    global output_frame
    idx = 0
    while True:
        if not camera or not camera.isOpened():
            time.sleep(0.1); continue

        ret, frame = camera.read()
        if not ret:
            time.sleep(0.05); continue

        idx += 1

        frame, detections, face_rois, counts = detector.detect(frame)

        if face_rois and idx % CONFIG["emotion_interval"] == 0:
            dominant = {"emotion": "Neutral", "confidence": 0}
            for (ax, ay, fw, fh, face_gray, face_bgr) in face_rois:
                r  = emotion.analyse(face_bgr)
                em = r.get("emotion", "Neutral")
                cf = r.get("confidence", 0)
                from utils.helpers import EMOTION_COLORS
                color = EMOTION_COLORS.get(em, (150,150,150))
                cv2.rectangle(frame, (ax,ay),(ax+fw,ay+fh), color, 2)
                cv2.putText(frame, f"{em} {cf:.0%}", (ax, ay-6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                if cf > dominant["confidence"]:
                    dominant = r
            shared["dominant_emotion"] = dominant.get("emotion","Neutral")
            shared["emotion_dist"]     = emotion.get_emotion_distribution()

        frame = detector.annotate(frame, detections)

        if idx % CONFIG["scene_interval"] == 0:
            sc = scene_clf.classify(counts)
            shared["scene"]           = sc
            shared["scene_conf"]      = scene_clf.get_scene_confidence()
            shared["scene_breakdown"] = scene_clf.get_scene_breakdown()
            shared["scene_desc"]      = scene_clf.describe_scene()

        shared["faces"]   = len(face_rois)
        shared["objects"] = len(detections)
        shared["counts"]  = counts

        if idx % 30 == 0:
            analytics.record(idx, shared, shared["emotion_dist"],
                             shared["scene"], shared["scene_conf"])

        from utils.helpers import draw_hud
        frame = draw_hud(frame, shared)

        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
        with frame_lock:
            output_frame = buf.tobytes()

        time.sleep(0.03)


def stream():
    while True:
        with frame_lock:
            if output_frame is None:
                time.sleep(0.05); continue
            fb = output_frame
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + fb + b"\r\n"
        time.sleep(0.03)


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/stats")
def api_stats():
    data = dict(shared)
    data["emotion_emoji"] = EMOTION_EMOJI.get(shared.get("dominant_emotion","Neutral"), "😐")
    if analytics:
        data["chart"] = analytics.get_chart_data()
    return jsonify(data)

@app.route("/api/report")
def api_report():
    path = analytics.save_report() if analytics else ""
    return jsonify({"saved": bool(path), "path": path,
                    "summary": analytics.get_summary() if analytics else {}})


if __name__ == "__main__":
    print("=" * 50)
    print("  VISUAL RECOGNITION DASHBOARD")
    print("  → http://127.0.0.1:5000")
    print("=" * 50)
    init()
    threading.Thread(target=process_frames, daemon=True).start()
    app.run(host="0.0.0.0", port=5000, debug=False)
