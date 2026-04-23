import math
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import yaml


class AnomalyAnalyzer:
    """
    Lightweight rule-based anomaly detector that keeps track of the objects
    being seen and surfaces simple alerts without requiring a heavy model.
    """

    def __init__(self, config_path: str = "config/detection_config.yaml"):
        self.config_path = Path(config_path)
        self._load_config()
        self._last_callout_at: Dict[str, float] = {}
        self._last_anomaly_at: Dict[str, float] = {}
        self._last_positions_by_track: Dict[int, Dict] = {}
        self._last_positions_fallback: List[Dict] = []
        self.posture_thresholds = self._load_pose_thresholds()

    def _load_config(self) -> None:
        config: Dict = {}
        if self.config_path.exists():
            with self.config_path.open("r", encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}

        self.allowed_classes: Optional[set] = None
        allowed = config.get("allowed_classes", [])
        if allowed:
            self.allowed_classes = set(allowed)

        self.max_counts: Dict[str, int] = config.get("max_counts", {}) or {}
        self.alert_cooldown = float(config.get("alert_cooldown_seconds", 1.5))
        self.anomaly_cooldown = float(config.get("anomaly_cooldown_seconds", self.alert_cooldown))
        self.unknown_policy = config.get("unknown_object_policy", "flag")
        critical_list = config.get("critical_classes", []) or []
        self.critical_tokens = {str(item).lower() for item in critical_list}
        fall_cfg = config.get("fall_detection", {}) or {}
        self.fall_aspect_ratio = float(fall_cfg.get("aspect_ratio_threshold", 1.5))
        self.fall_min_area = int(fall_cfg.get("min_area_pixels", 12000))
        self.fall_cooldown = float(fall_cfg.get("cooldown_seconds", 3.0))
        self._last_fall_alert_at = 0.0
        self.max_nearby_items = 5

    def _should_emit_anomaly(self, key: str, ts: float) -> bool:
        last = self._last_anomaly_at.get(key, 0.0)
        if ts - last < self.anomaly_cooldown:
            return False
        self._last_anomaly_at[key] = ts
        return True

    def _load_pose_thresholds(self) -> Dict:
        pose_cfg = Path("config/pose_config.yaml")
        defaults = {
            "fall_angle_deg": 35,
            "torso_height_ratio": 0.35,
            "crouch_knee_ratio": 0.45,
            "run_velocity_px": 120,
            "smoothing_frames": 5,
        }
        if not pose_cfg.exists():
            return defaults
        with pose_cfg.open("r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        posture_cfg = config.get("posture_thresholds", {})
        return {**defaults, **posture_cfg}

    def is_critical_class(self, class_name: str) -> bool:
        """Check if a class should be treated as a high-priority alert."""
        if not self.critical_tokens:
            return False
        name = class_name.lower()
        return any(token in name for token in self.critical_tokens)

    def _bbox_center(self, bbox: List[float]) -> Tuple[float, float]:
        x1, y1, x2, y2 = bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    def _bbox_iou(self, box_a: List[float], box_b: List[float]) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        if inter_area == 0:
            return 0.0
        area_a = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
        area_b = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
        union = max(area_a + area_b - inter_area, 1e-6)
        return inter_area / union

    def _estimate_motion(self, detections: List[Dict], timestamp: float) -> List[float]:
        velocities: List[float] = []
        updated_by_track: Dict[int, Dict] = {}
        updated_fallback: List[Dict] = []

        for det in detections:
            bbox = det.get("bbox")
            if not bbox:
                velocities.append(0.0)
                continue
            center = self._bbox_center(bbox)
            track_id = det.get("track_id")

            velocity = 0.0
            if isinstance(track_id, int):
                prev = self._last_positions_by_track.get(track_id)
                if prev:
                    dt = max(timestamp - prev["timestamp"], 1e-3)
                    dist = math.dist(center, prev["center"])
                    velocity = dist / dt
                updated_by_track[track_id] = {"bbox": bbox, "center": center, "timestamp": timestamp}
            else:
                best_idx = -1
                best_iou = 0.0
                for idx, track in enumerate(self._last_positions_fallback):
                    iou = self._bbox_iou(bbox, track["bbox"])
                    if iou > 0.3 and iou > best_iou:
                        best_iou = iou
                        best_idx = idx
                if best_idx >= 0:
                    track = self._last_positions_fallback[best_idx]
                    dt = max(timestamp - track["timestamp"], 1e-3)
                    dist = math.dist(center, track["center"])
                    velocity = dist / dt
                updated_fallback.append({"bbox": bbox, "center": center, "timestamp": timestamp})
            velocities.append(velocity)

        self._last_positions_by_track = updated_by_track
        self._last_positions_fallback = updated_fallback
        return velocities

    def _avg_point(
        self, keypoints: List[List[float]], scores: Optional[List[float]], indices: List[int]
    ) -> Optional[np.ndarray]:
        pts = []
        for idx in indices:
            if idx >= len(keypoints):
                continue
            if scores and idx < len(scores) and scores[idx] is not None:
                if scores[idx] < 0.3:
                    continue
            pts.append(keypoints[idx])
        if not pts:
            return None
        return np.mean(np.array(pts), axis=0)

    def _classify_posture(self, det: Dict, velocity: float) -> Optional[Dict]:
        pose = det.get("pose")
        if not pose:
            return None

        keypoints = pose.get("keypoints")
        scores = pose.get("keypoint_scores")
        if not keypoints or len(keypoints) < 15:
            return None

        shoulders = self._avg_point(keypoints, scores, [5, 6])
        hips = self._avg_point(keypoints, scores, [11, 12])
        knees = self._avg_point(keypoints, scores, [13, 14])
        ankles = self._avg_point(keypoints, scores, [15, 16])

        if shoulders is None or hips is None:
            return None

        bbox = det.get("bbox", [0, 0, 0, 0])
        bbox_height = max(1.0, bbox[3] - bbox[1])

        torso_height = abs(hips[1] - shoulders[1])
        torso_ratio = torso_height / bbox_height
        hip_shoulder_dx = abs(hips[0] - shoulders[0])
        hip_shoulder_dy = abs(hips[1] - shoulders[1])
        angle = math.degrees(math.atan2(hip_shoulder_dy, hip_shoulder_dx + 1e-6))

        thresholds = self.posture_thresholds
        fall_angle = thresholds["fall_angle_deg"]
        torso_threshold = thresholds["torso_height_ratio"]
        crouch_ratio = thresholds["crouch_knee_ratio"]
        run_velocity = thresholds["run_velocity_px"]

        label = "standing"
        confidence = 0.5

        if torso_ratio < torso_threshold and angle < fall_angle:
            label = "fall"
            confidence = min(1.0, 0.6 + 0.5 * (torso_threshold - torso_ratio) / max(torso_threshold, 1e-3))
        elif velocity > run_velocity:
            label = "running"
            confidence = min(1.0, velocity / (run_velocity * 1.5))
        elif knees is not None:
            knee_drop = abs(knees[1] - hips[1]) / bbox_height
            if knee_drop < crouch_ratio:
                label = "crouching"
                confidence = min(1.0, 0.5 + (crouch_ratio - knee_drop))

        metrics = {
            "torso_ratio": torso_ratio,
            "hip_shoulder_angle": angle,
            "velocity": velocity,
        }
        return {"label": label, "confidence": confidence, "metrics": metrics}

    def process(
        self,
        detections: List[Dict],
        timestamp: Optional[float] = None,
        hazards: Optional[Dict] = None,
    ) -> Dict:
        """
        Analyze detections and report fresh object names and anomaly events.

        Returns a dict containing:
            - callouts: list of class names worth announcing right now
            - anomalies: list of anomaly dicts with a 'message'
            - counts: Counter with per-class counts for visualization
            - critical_hits: weapon-related classes spotted recently
            - fall_events: list of detections that look like a fall
            - hazards: passthrough of the hazard detector observations
        """
        ts = timestamp if timestamp is not None else time.time()
        counts = Counter(det["class_name"] for det in detections)
        anomalies: List[Dict[str, str]] = []
        critical_hits: List[str] = []
        weapon_seen: Set[str] = set()
        fall_events: List[Dict] = []
        posture_events: List[Dict] = []

        velocities = self._estimate_motion(detections, ts)

        for cls, count in counts.items():
            if self.allowed_classes and cls not in self.allowed_classes:
                if self.unknown_policy == "flag" and self._should_emit_anomaly(f"unknown:{cls}", ts):
                    anomalies.append(
                        {
                            "type": "unknown-object",
                            "object": cls,
                            "message": f"Unapproved object detected: {cls}",
                        }
                    )
            max_allowed = self.max_counts.get(cls)
            if max_allowed and count > max_allowed and self._should_emit_anomaly(f"crowd:{cls}", ts):
                anomalies.append(
                    {
                        "type": "crowd",
                        "object": cls,
                        "message": f"{cls} count {count} exceeds limit {max_allowed}",
                    }
                )

        for det, velocity in zip(detections, velocities):
            cls = det["class_name"]
            if self.is_critical_class(cls) and cls not in weapon_seen:
                weapon_seen.add(cls)
                critical_hits.append(cls)
                anomalies.append(
                    {
                        "type": "weapon",
                        "object": cls,
                        "message": f"Weapon detected: {cls}",
                    }
                )
            if cls == "person":
                posture_info = self._classify_posture(det, velocity)
                if posture_info:
                    det["posture"] = posture_info
                    posture_events.append({"detection": det, "posture": posture_info})
                    if (
                        posture_info["label"] == "fall"
                        and posture_info["confidence"] >= 0.6
                        and det not in fall_events
                    ):
                        fall_events.append(det)

        if fall_events and ts - self._last_fall_alert_at >= self.fall_cooldown:
            self._last_fall_alert_at = ts
            anomalies.append(
                {
                    "type": "fall",
                    "object": "person",
                    "message": "Possible fall detected. Check the scene.",
                }
            )

        hazards = hazards or {}
        if hazards.get("fire_present"):
            anomalies.append(
                {
                    "type": "fire",
                    "object": "fire",
                    "message": "Fire detected in frame!",
                }
            )

        if fall_events and hazards.get("fire_present"):
            anomalies.append(
                {
                    "type": "critical",
                    "object": "fall+fire",
                    "message": "FALL + FIRE detected! Immediate response required.",
                }
            )
        callouts: List[str] = []
        for cls in counts:
            last = self._last_callout_at.get(cls, 0.0)
            if ts - last >= self.alert_cooldown:
                callouts.append(cls)
                self._last_callout_at[cls] = ts

        nearby_objects = self._rank_nearby_objects(detections)

        return {
            "callouts": callouts,
            "anomalies": anomalies,
            "counts": counts,
            "critical_hits": critical_hits,
            "fall_events": fall_events,
            "hazards": hazards,
            "nearby_objects": nearby_objects,
            "posture_events": posture_events,
        }

    def _rank_nearby_objects(self, detections: List[Dict]) -> List[Dict]:
        """Approximate proximity by sorting detections by bounding-box area."""
        scored = []
        for det in detections:
            bbox = det.get("bbox")
            if not bbox or len(bbox) < 4:
                continue
            x1, y1, x2, y2 = bbox
            width = max(1.0, x2 - x1)
            height = max(1.0, y2 - y1)
            area = width * height
            if area <= 0:
                continue
            scored.append((area, det["class_name"]))

        scored.sort(reverse=True, key=lambda item: item[0])

        nearby = []
        seen: Set[str] = set()
        for area, class_name in scored:
            if class_name in seen:
                continue
            nearby.append({"class_name": class_name, "score": area})
            seen.add(class_name)
            if len(nearby) >= self.max_nearby_items:
                break

        return nearby


