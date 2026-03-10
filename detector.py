# detector.py
# YOLOv8 Object Detection — detects persons, phones, laptops, books, etc.
# Also crops face regions for the CNN emotion analyser

from ultralytics import YOLO
import cv2
import numpy as np
from utils.helpers import CONFIG, SCENE_OBJECTS, draw_detection_box


class ObjectDetector:
    """
    YOLOv8-based detector.
    - Detects all scene-relevant objects (persons, laptops, phones, books …)
    - Returns cropped face/person ROIs for downstream CNN emotion analysis
    """

    def __init__(self):
        print("[INFO] Loading YOLOv8 model…")
        self.model = YOLO(CONFIG["yolo_model"])
        self.conf  = CONFIG["detection_conf"]
        print(f"[INFO] YOLOv8 ready: {CONFIG['yolo_model']}")

        # OpenCV Haar cascade for tighter face crops inside person boxes
        cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade)

    # ── Main detect ──────────────────────────────────────────────────────

    def detect(self, frame):
        """
        Run YOLO on frame.
        Returns:
            frame       – annotated frame (boxes drawn)
            detections  – list of dicts per detection
            face_rois   – list of (x,y,w,h, face_img_gray) tuples for CNN
            counts      – dict of label → count
        """
        results    = self.model(frame, conf=self.conf, verbose=False)
        detections = []
        face_rois  = []
        counts     = {}

        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id = int(box.cls[0])
                if cls_id not in SCENE_OBJECTS:
                    continue

                label = SCENE_OBJECTS[cls_id]
                conf  = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                counts[label] = counts.get(label, 0) + 1

                detections.append({
                    "label": label,
                    "conf":  conf,
                    "box":   (x1, y1, x2, y2),
                    "emotion": None,   # filled in by EmotionAnalyser later
                })

                # For persons: find face inside ROI
                if label == "person":
                    person_roi = frame[max(0,y1):y2, max(0,x1):x2]
                    faces = self._find_faces(person_roi)
                    for (fx, fy, fw, fh) in faces:
                        # Absolute coords in full frame
                        ax = x1 + fx
                        ay = y1 + fy
                        face_gray = cv2.cvtColor(
                            person_roi[fy:fy+fh, fx:fx+fw], cv2.COLOR_BGR2GRAY
                        )
                        face_rois.append((ax, ay, fw, fh, face_gray,
                                          person_roi[fy:fy+fh, fx:fx+fw]))

        return frame, detections, face_rois, counts

    def _find_faces(self, roi):
        """Run Haar cascade inside a person ROI to find face sub-regions."""
        if roi.size == 0:
            return []
        gray  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.2, minNeighbors=4, minSize=(30, 30)
        )
        return faces if len(faces) > 0 else []

    def annotate(self, frame, detections: list):
        """Draw all detection boxes on frame (call after emotion is filled in)."""
        for d in detections:
            x1, y1, x2, y2 = d["box"]
            draw_detection_box(
                frame, x1, y1, x2, y2,
                d["label"], d["conf"], d.get("emotion")
            )
        return frame
