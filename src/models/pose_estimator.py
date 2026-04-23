import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import yaml
from ultralytics import YOLO


class PoseEstimator:
    """
    Thin wrapper around YOLOv8 Pose that returns per-person skeletons and
    helps merge them with the existing detector outputs.
    """

    def __init__(self, config_path: str = "config/pose_config.yaml"):
        self.config_path = Path(config_path)
        self.config = self._load_config()

        model_path = self.config.get("model_path", "yolov8n-pose.pt")
        self.model = YOLO(model_path)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

        self.conf = float(self.config.get("confidence", 0.5))
        self.iou = float(self.config.get("iou", 0.45))
        self.max_det = int(self.config.get("max_detections", 100))
        self.smoothing_frames = int(
            self.config.get("posture_thresholds", {}).get("smoothing_frames", 5)
        )

    def _load_config(self) -> Dict:
        if not self.config_path.exists():
            return {}
        with self.config_path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def estimate(self, frame) -> List[Dict]:
        results = self.model(
            frame,
            conf=self.conf,
            iou=self.iou,
            max_det=self.max_det,
            verbose=False,
        )

        poses: List[Dict] = []
        for result in results:
            if result.boxes is None or result.keypoints is None:
                continue
            boxes = result.boxes.xyxy.cpu().numpy()
            kp_xy = result.keypoints.xy.cpu().numpy()
            kp_conf = None
            if result.keypoints.conf is not None:
                kp_conf = result.keypoints.conf.cpu().numpy()

            for idx in range(len(boxes)):
                poses.append(
                    {
                        "bbox": boxes[idx].tolist(),
                        "keypoints": kp_xy[idx].tolist(),
                        "keypoint_scores": kp_conf[idx].tolist()
                        if kp_conf is not None
                        else None,
                        "score": float(result.boxes.conf[idx].cpu().item()),
                        "class_id": int(result.boxes.cls[idx].cpu().item()),
                        "class_name": result.names.get(
                            int(result.boxes.cls[idx].cpu().item()), "person"
                        ),
                    }
                )
        return poses

    @staticmethod
    def _iou(box_a: List[float], box_b: List[float]) -> float:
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
        union = area_a + area_b - inter_area
        if union <= 0:
            return 0.0
        return inter_area / union

    def attach_to_detections(
        self,
        detections: List[Dict],
        poses: List[Dict],
        iou_threshold: float = 0.4,
    ) -> List[Dict]:
        """
        Merge pose outputs into the existing detection dictionaries by IoU.
        """
        merged = []
        for det in detections:
            best_pose = None
            best_iou = 0.0
            for pose in poses:
                if pose["class_name"] != det["class_name"]:
                    continue
                iou = self._iou(det["bbox"], pose["bbox"])
                if iou > iou_threshold and iou > best_iou:
                    best_pose = pose
                    best_iou = iou
            if best_pose:
                det = {**det, "pose": best_pose}
            merged.append(det)
        return merged

