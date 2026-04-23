from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import yaml

try:
    import mediapipe as mp
except ImportError:  # pragma: no cover
    mp = None


@dataclass
class GestureConfig:
    enabled: bool = True
    min_zoom: float = 1.0
    max_zoom: float = 2.5
    pinch_start_threshold: float = 0.06
    pinch_sensitivity: float = 1.1
    smoothing: float = 0.15


class HandGestureZoom:
    """
    Detects simple pinch gestures using MediaPipe Hands and converts them into
    a digital zoom factor that can be applied to frames before rendering.
    """

    def __init__(self, config_path: str = "config/gesture_config.yaml"):
        self.config = self._load_config(config_path)
        has_hands_solution = bool(mp is not None and hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"))
        self.enabled = bool(self.config.enabled and has_hands_solution)
        if self.enabled:
            self.hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        else:
            self.hands = None
            if mp is None:
                print("⚠️ mediapipe not installed; hand zoom disabled.")
            elif not has_hands_solution:
                print("⚠️ mediapipe Hands solution unavailable; hand zoom disabled.")

        self.zoom_factor = 1.0
        self._pinch_active = False
        self._base_distance = None
        self._base_zoom = 1.0
        self._last_landmarks = None

    def _load_config(self, path: str) -> GestureConfig:
        config_file = Path(path)
        if not config_file.exists():
            return GestureConfig()
        with config_file.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return GestureConfig(**{**GestureConfig().__dict__, **data})

    def process_frame(self, frame) -> Tuple[float, Optional[object]]:
        if not self.enabled or self.hands is None:
            self.zoom_factor = max(1.0, min(self.zoom_factor, self.config.max_zoom))
            return self.zoom_factor, None

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)
        self._last_landmarks = None

        if not results.multi_hand_landmarks:
            self._pinch_active = False
            return self.zoom_factor, None

        hand_landmarks = results.multi_hand_landmarks[0]
        self._last_landmarks = hand_landmarks

        thumb = hand_landmarks.landmark[4]
        index_finger = hand_landmarks.landmark[8]
        distance = np.sqrt((thumb.x - index_finger.x) ** 2 + (thumb.y - index_finger.y) ** 2)

        threshold = self.config.pinch_start_threshold

        if distance < threshold:
            if not self._pinch_active:
                self._pinch_active = True
                self._base_distance = distance
                self._base_zoom = self.zoom_factor
            else:
                ratio = self._base_distance / max(distance, 1e-3)
                target_zoom = self._base_zoom * (ratio ** self.config.pinch_sensitivity)
                target_zoom = max(self.config.min_zoom, min(self.config.max_zoom, target_zoom))
                smoothing = self.config.smoothing
                self.zoom_factor = (1 - smoothing) * self.zoom_factor + smoothing * target_zoom
        else:
            self._pinch_active = False

        return self.zoom_factor, hand_landmarks

    def apply_zoom(self, frame, zoom_factor: Optional[float] = None):
        zoom = zoom_factor if zoom_factor is not None else self.zoom_factor
        if zoom <= 1.01:
            return frame

        h, w = frame.shape[:2]
        new_w = int(w / zoom)
        new_h = int(h / zoom)
        if new_w < 1 or new_h < 1:
            return frame
        x1 = (w - new_w) // 2
        y1 = (h - new_h) // 2
        cropped = frame[y1 : y1 + new_h, x1 : x1 + new_w]
        return cv2.resize(cropped, (w, h))

    def draw_overlay(self, frame):
        if not self.enabled or self._last_landmarks is None:
            return frame
        h, w = frame.shape[:2]
        for landmark in self._last_landmarks.landmark:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            cv2.circle(frame, (x, y), 2, (255, 165, 0), -1)
        cv2.putText(
            frame,
            f"Zoom: {self.zoom_factor:.2f}x",
            (w - 220, h - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 165, 0),
            2,
        )
        return frame

