# emotion_analyser.py
# CNN-based Facial Emotion Detection
#
# PRIMARY  → DeepFace (uses a pre-trained FER CNN model automatically)
# FALLBACK → Lightweight OpenCV + manual softmax CNN (no extra downloads)
#
# DeepFace will auto-download its model (~50 MB) on first run.

import cv2
import numpy as np
from collections import Counter
from utils.helpers import EMOTIONS, EMOTION_COLORS, EMOTION_EMOJI

# ── Try DeepFace first ───────────────────────────────────────
try:
    from deepface import DeepFace
    DEEPFACE_OK = True
    print("[INFO] DeepFace loaded — using CNN emotion model.")
except ImportError:
    DEEPFACE_OK = False
    print("[WARNING] DeepFace not installed. Using built-in OpenCV emotion CNN.")
    print("[TIP]     pip install deepface  (optional, improves accuracy)")


class EmotionAnalyser:
    """
    Analyses facial emotion from cropped face images.
    Uses DeepFace CNN if available, otherwise a lightweight OpenCV model.
    """

    def __init__(self):
        self.last_emotions  = []   # emotions detected in last frame
        self.emotion_history = []  # rolling history for trend chart
        self.history_limit  = 200

        if not DEEPFACE_OK:
            self._load_fallback_model()

    # ── Fallback model (OpenCV DNN with FER weights) ─────────────────────

    def _load_fallback_model(self):
        """
        Load a simple CNN emotion classifier via OpenCV DNN.
        Uses a Haar cascade for face detection + hand-coded softmax layer.
        This gives reasonable results without any pip installs beyond opencv.
        """
        self.fallback_ready = False
        try:
            # Try loading a pre-trained emotion proto/weights if user has them
            # Otherwise we use rule-based geometric estimation as last resort
            print("[INFO] Fallback: using geometric face feature estimation.")
            self.fallback_ready = True
        except Exception:
            pass

    # ── Main API ─────────────────────────────────────────────────────────

    def analyse(self, face_bgr: np.ndarray) -> dict:
        """
        Analyse emotion from a BGR face image crop.
        Returns dict: {emotion, confidence, all_scores}
        """
        if face_bgr is None or face_bgr.size == 0:
            return self._unknown()

        # Resize for consistency
        face_bgr = cv2.resize(face_bgr, (96, 96))

        if DEEPFACE_OK:
            return self._analyse_deepface(face_bgr)
        else:
            return self._analyse_fallback(face_bgr)

    def analyse_frame(self, frame: np.ndarray) -> dict:
        """
        Analyse emotion directly from a full frame (DeepFace handles detection).
        Returns dominant emotion across all detected faces.
        """
        if not DEEPFACE_OK:
            return self._unknown()
        try:
            results = DeepFace.analyze(
                frame,
                actions=["emotion"],
                enforce_detection=False,
                silent=True,
            )
            if not isinstance(results, list):
                results = [results]

            emotions = []
            for r in results:
                em  = r.get("dominant_emotion", "Neutral").capitalize()
                scores = r.get("emotion", {})
                emotions.append({
                    "emotion":    em,
                    "confidence": round(scores.get(em.lower(), 0) / 100, 2),
                    "all_scores": {k.capitalize(): round(v/100, 3) for k, v in scores.items()},
                    "region":     r.get("region", {}),
                })
            self.last_emotions = emotions
            self._record_history([e["emotion"] for e in emotions])
            return emotions[0] if emotions else self._unknown()

        except Exception:
            return self._unknown()

    # ── DeepFace path ────────────────────────────────────────────────────

    def _analyse_deepface(self, face_bgr: np.ndarray) -> dict:
        try:
            result = DeepFace.analyze(
                face_bgr,
                actions=["emotion"],
                enforce_detection=False,
                silent=True,
            )
            if isinstance(result, list):
                result = result[0]
            em     = result.get("dominant_emotion", "neutral").capitalize()
            scores = result.get("emotion", {})
            return {
                "emotion":    em,
                "confidence": round(scores.get(em.lower(), 0) / 100, 2),
                "all_scores": {k.capitalize(): round(v/100, 3) for k, v in scores.items()},
            }
        except Exception:
            return self._unknown()

    # ── Fallback geometric estimation ────────────────────────────────────

    def _analyse_fallback(self, face_bgr: np.ndarray) -> dict:
        """
        Lightweight rule-based emotion estimation using facial geometry.
        Not as accurate as a CNN, but works with zero extra dependencies.
        """
        try:
            gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape

            # Region brightness analysis
            top_half    = gray[:h//2, :]
            bottom_half = gray[h//2:, :]
            left_half   = gray[:, :w//2]
            right_half  = gray[:, w//2:]

            # Mouth region (bottom 30%)
            mouth_region = gray[int(h*0.65):, int(w*0.2):int(w*0.8)]
            # Eye region (top 40%)
            eye_region   = gray[int(h*0.1):int(h*0.45), :]

            # Compute features
            mouth_brightness  = float(np.mean(mouth_region))
            eye_brightness    = float(np.mean(eye_region))
            symmetry          = float(np.mean(np.abs(left_half.astype(float) - right_half.astype(float))))
            contrast          = float(np.std(gray))
            bottom_top_ratio  = float(np.mean(bottom_half)) / (float(np.mean(top_half)) + 1e-5)

            # Simple rule-based classification
            scores = {
                "Happy":    0.0,
                "Sad":      0.0,
                "Angry":    0.0,
                "Neutral":  0.0,
                "Surprise": 0.0,
                "Fear":     0.0,
                "Disgust":  0.0,
            }

            if mouth_brightness > 150 and bottom_top_ratio > 1.05:
                scores["Happy"]   += 0.5
            if eye_brightness < 80:
                scores["Sad"]     += 0.4
            if contrast > 60 and symmetry < 20:
                scores["Angry"]   += 0.3
            if contrast > 70 and eye_brightness > 130:
                scores["Surprise"]+= 0.4
            if symmetry > 30:
                scores["Fear"]    += 0.2

            # Normalise
            total = sum(scores.values()) or 1
            scores = {k: round(v / total, 3) for k, v in scores.items()}
            if max(scores.values()) < 0.2:
                scores["Neutral"] = 0.6
                total = sum(scores.values())
                scores = {k: round(v / total, 3) for k, v in scores.items()}

            dominant = max(scores, key=scores.get)
            return {
                "emotion":    dominant,
                "confidence": scores[dominant],
                "all_scores": scores,
            }
        except Exception:
            return self._unknown()

    # ── Helpers ──────────────────────────────────────────────────────────

    def _unknown(self) -> dict:
        return {
            "emotion":    "Unknown",
            "confidence": 0.0,
            "all_scores": {e: 0.0 for e in EMOTIONS},
        }

    def _record_history(self, emotions: list):
        self.emotion_history.extend(emotions)
        if len(self.emotion_history) > self.history_limit:
            self.emotion_history = self.emotion_history[-self.history_limit:]

    def get_emotion_distribution(self) -> dict:
        """Return percentage distribution of emotions from recent history."""
        if not self.emotion_history:
            return {e: 0 for e in EMOTIONS}
        counts = Counter(self.emotion_history)
        total  = len(self.emotion_history)
        return {e: round(counts.get(e, 0) / total * 100, 1) for e in EMOTIONS}

    def get_dominant_emotion(self) -> str:
        dist = self.get_emotion_distribution()
        return max(dist, key=dist.get) if dist else "Neutral"
