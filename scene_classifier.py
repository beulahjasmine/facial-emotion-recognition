# scene_classifier.py
# Scene Understanding using detected objects + rule-based classification
#
# Classifies the current scene into:
#   Classroom / Office / Living Room / Outdoor / Meeting Room / Unknown
#
# Method: analyses the set of YOLO-detected objects and their counts,
# then applies a weighted scoring system per scene type.
# No extra model download needed — works with YOLOv8 detections alone.

from collections import Counter
from utils.helpers import SCENE_OBJECTS


# Scene definitions: label → weight contribution per scene
SCENE_RULES = {
    "Classroom": {
        "person": 3, "book": 4, "chair": 3, "table": 2,
        "laptop": 1, "clock": 2,
    },
    "Office": {
        "person": 2, "laptop": 4, "keyboard": 4, "mouse": 4,
        "chair": 2, "table": 2, "clock": 1, "bottle": 1,
    },
    "Living Room": {
        "tv": 5, "remote": 4, "cup": 3, "bottle": 2,
        "person": 2, "chair": 2, "vase": 2,
    },
    "Meeting Room": {
        "person": 3, "laptop": 3, "table": 4, "chair": 3,
        "bottle": 1, "clock": 1,
    },
    "Lecture Hall": {
        "person": 4, "book": 3, "chair": 4, "table": 1,
        "clock": 1,
    },
    "Outdoor": {
        # Outdoor scenes have very few of these objects
        # Low score → classified outdoor when nothing else matches
    },
}

# Minimum score to classify (below this → Unknown)
MIN_SCORE = 3


class SceneClassifier:
    """
    Classifies the scene based on detected YOLO objects.
    No model download required.
    """

    def __init__(self):
        self.current_scene = "Analysing…"
        self.scene_scores  = {}
        self.scene_history = []
        self.history_limit = 30   # smooth over last 30 classifications

    def classify(self, object_counts: dict) -> str:
        """
        Given a dict of {label: count}, return the most likely scene name.
        """
        scores = {}
        for scene, rules in SCENE_RULES.items():
            score = 0
            for label, weight in rules.items():
                count = object_counts.get(label, 0)
                score += min(count, 3) * weight   # cap contribution at 3 instances
            scores[scene] = score

        self.scene_scores = scores
        best_scene = max(scores, key=scores.get)
        best_score  = scores[best_scene]

        if best_score < MIN_SCORE:
            scene = "Outdoor / Unknown"
        else:
            scene = best_scene

        # Smooth using rolling majority vote
        self.scene_history.append(scene)
        if len(self.scene_history) > self.history_limit:
            self.scene_history.pop(0)

        smoothed = Counter(self.scene_history).most_common(1)[0][0]
        self.current_scene = smoothed
        return smoothed

    def get_scene_confidence(self) -> float:
        """Return a rough confidence (0–1) for the current scene."""
        if not self.scene_scores:
            return 0.0
        vals  = list(self.scene_scores.values())
        total = sum(vals) or 1
        best  = max(vals)
        return round(best / total, 2)

    def get_scene_breakdown(self) -> dict:
        """Return all scene scores as percentages for dashboard display."""
        total = sum(self.scene_scores.values()) or 1
        return {
            scene: round(score / total * 100, 1)
            for scene, score in self.scene_scores.items()
        }

    def describe_scene(self) -> str:
        """Return a short human-readable sentence describing the scene."""
        scene = self.current_scene
        descriptions = {
            "Classroom":      "A classroom environment with students and learning materials.",
            "Office":         "An office workspace with computers and desk equipment.",
            "Living Room":    "A living room with TV and comfortable furniture.",
            "Meeting Room":   "A meeting room with people gathered around a table.",
            "Lecture Hall":   "A large lecture hall with rows of seated students.",
            "Outdoor / Unknown": "Outdoor scene or environment could not be determined.",
        }
        return descriptions.get(scene, "Scene is being analysed…")
