import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml


class HazardDetector:
    """
    Color-based hazard detector with multiple color space filters, brightness
    gating, and motion-aware persistence to suppress static red objects.
    """

    def __init__(
        self,
        fire_min_area_ratio: float = 0.02,
        fire_high_area_ratio: float = 0.1,
        fire_min_contour_area: int = 3000,
        persistence_frames: int = 3,
        min_saturation: int = 175,
        min_value: int = 190,
        motion_ratio_threshold: float = 0.02,
        config_path: Optional[str] = None,
    ):
        self.fire_min_area_ratio = fire_min_area_ratio
        self.fire_high_area_ratio = fire_high_area_ratio
        self.fire_min_contour_area = fire_min_contour_area
        self.persistence_frames = persistence_frames
        self.min_saturation = min_saturation
        self.min_value = min_value
        self.motion_ratio_threshold = motion_ratio_threshold
        self.config_path = config_path

        self.prev_masks: List[np.ndarray] = []
        self.last_mask: Optional[np.ndarray] = None

    @classmethod
    def from_config(cls, config_path: str):
        config_file = Path(config_path)
        params: Dict = {}
        if config_file.exists():
            with config_file.open("r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            params = cfg.get("fire_filter", {}) or {}

        return cls(
            fire_min_area_ratio=float(params.get("min_area_ratio", 0.02)),
            fire_high_area_ratio=float(params.get("high_area_ratio", 0.1)),
            fire_min_contour_area=int(params.get("min_contour_area", 3000)),
            persistence_frames=int(params.get("persistence_frames", 3)),
            min_saturation=int(params.get("min_saturation", 175)),
            min_value=int(params.get("min_value", 190)),
            motion_ratio_threshold=float(params.get("motion_ratio_threshold", 0.02)),
            config_path=config_path,
        )

    def _fire_mask(self, frame) -> np.ndarray:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_orange = np.array([0, 110, 140])
        upper_orange = np.array([60, 255, 255])
        mask_hsv = cv2.inRange(hsv, lower_orange, upper_orange)

        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        lower_ycrcb = np.array([0, 150, 90])
        upper_ycrcb = np.array([235, 255, 150])
        mask_ycrcb = cv2.inRange(ycrcb, lower_ycrcb, upper_ycrcb)

        mask = cv2.bitwise_and(mask_hsv, mask_ycrcb)

        saturation_mask = cv2.inRange(hsv[:, :, 1], self.min_saturation, 255)
        value_mask = cv2.inRange(hsv[:, :, 2], self.min_value, 255)
        mask = cv2.bitwise_and(mask, saturation_mask)
        mask = cv2.bitwise_and(mask, value_mask)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=2)
        return mask

    def _stabilize_mask(self, mask: np.ndarray) -> np.ndarray:
        self.prev_masks.append(mask)
        if len(self.prev_masks) > self.persistence_frames:
            self.prev_masks.pop(0)
        stabilized = mask.copy()
        for prev in self.prev_masks[:-1]:
            stabilized = cv2.bitwise_and(stabilized, prev)
        return stabilized

    def _motion_ratio(self, mask: np.ndarray, total_pixels: int) -> float:
        if self.last_mask is None:
            self.last_mask = mask.copy()
            return 0.0

        diff = cv2.absdiff(mask, self.last_mask)
        moving_pixels = cv2.countNonZero(diff)
        self.last_mask = mask.copy()
        return moving_pixels / float(total_pixels or 1)

    def analyze(self, frame) -> Dict:
        raw_mask = self._fire_mask(frame)
        mask = self._stabilize_mask(raw_mask)
        total_pixels = frame.shape[0] * frame.shape[1]
        fire_pixels = cv2.countNonZero(mask)
        fire_area_ratio = fire_pixels / float(total_pixels or 1)
        motion_ratio = self._motion_ratio(mask, total_pixels)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: List[Tuple[int, int, int, int]] = []
        for contour in contours:
            if cv2.contourArea(contour) < self.fire_min_contour_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            boxes.append((x, y, x + w, y + h))

        meets_motion = motion_ratio >= self.motion_ratio_threshold
        large_fire = fire_area_ratio >= self.fire_high_area_ratio
        fire_present = (fire_area_ratio >= self.fire_min_area_ratio and meets_motion) or large_fire

        return {
            "fire_present": fire_present,
            "fire_boxes": boxes,
            "fire_mask": mask,
            "fire_area_ratio": fire_area_ratio,
            "fire_motion_ratio": motion_ratio,
        }

    def draw_fire_overlay(self, frame, fire_boxes):
        """Highlight the detected fire regions on top of the frame."""
        overlay = frame.copy()
        for x1, y1, x2, y2 in fire_boxes:
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 165, 255), 2)
            cv2.rectangle(overlay, (x1, y1 - 20), (x1 + 140, y1),
                          (0, 165, 255), -1)
            cv2.putText(overlay, "FIRE", (x1 + 5, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
        return frame

