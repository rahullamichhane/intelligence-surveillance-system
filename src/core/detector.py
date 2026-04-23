import cv2
import torch
from ultralytics import YOLO
import numpy as np
from collections import defaultdict, deque
import os
from pathlib import Path
from typing import Dict, List
import yaml

class ObjectDetector:
    def __init__(self, config_path="config/detection_config.yaml"):
        """Initialize YOLO detector"""
        print("Initializing Object Detector...")

        self.config_path = Path(config_path)
        self._load_config()

        # Load YOLO model (config/env override)
        model_path = os.getenv("YOLO_MODEL_PATH", str(self.model_path))
        self.model = YOLO(model_path)  # downloads automatically if it's a known model name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self._history = defaultdict(lambda: deque(maxlen=self.temporal_window))
        self._stable_cache = {}
        
        print(f"✅ Detector ready on {self.device}")

    def _load_config(self) -> None:
        config = {}
        if self.config_path.exists():
            with self.config_path.open("r", encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}

        detector_cfg = config.get("detector", {}) or {}
        self.model_path = detector_cfg.get("model_path", "yolov8n.pt")
        self.base_conf_threshold = float(detector_cfg.get("confidence_threshold", 0.35))
        self.nms_iou = float(detector_cfg.get("nms_iou_threshold", 0.50))
        self.max_detections = int(detector_cfg.get("max_detections", 120))
        self.imgsz = int(detector_cfg.get("imgsz", 640))
        self.temporal_window = int(detector_cfg.get("temporal_window", 5))
        self.temporal_min_hits = int(detector_cfg.get("temporal_min_hits", 3))
        self.spatial_match_iou = float(detector_cfg.get("spatial_match_iou", 0.35))
        self.per_class_thresholds = detector_cfg.get("class_thresholds", {}) or {}

    @staticmethod
    def _bbox_iou(box_a: List[float], box_b: List[float]) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        if inter_area <= 0.0:
            return 0.0
        area_a = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
        area_b = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
        union = max(area_a + area_b - inter_area, 1e-6)
        return inter_area / union

    def _get_class_threshold(self, class_name: str) -> float:
        return float(self.per_class_thresholds.get(class_name, self.base_conf_threshold))

    def _smooth_bbox(self, class_name: str, bbox: List[float]) -> List[float]:
        previous = self._stable_cache.get(class_name)
        if not previous:
            return bbox
        alpha = 0.65
        return [
            alpha * bbox[0] + (1.0 - alpha) * previous[0],
            alpha * bbox[1] + (1.0 - alpha) * previous[1],
            alpha * bbox[2] + (1.0 - alpha) * previous[2],
            alpha * bbox[3] + (1.0 - alpha) * previous[3],
        ]

    def _temporal_filter(self, detections: List[Dict]) -> List[Dict]:
        accepted = []
        for det in detections:
            class_name = det["class_name"]
            bbox = det["bbox"]
            matched = False
            for seen in self._history[class_name]:
                if self._bbox_iou(bbox, seen) >= self.spatial_match_iou:
                    matched = True
                    break
            self._history[class_name].append(bbox)
            hit_count = len(self._history[class_name])

            if matched or hit_count >= self.temporal_min_hits:
                det["bbox"] = self._smooth_bbox(class_name, bbox)
                self._stable_cache[class_name] = det["bbox"]
                det["stability"] = min(1.0, hit_count / max(1, self.temporal_window))
                accepted.append(det)
        return accepted

    def detect(self, frame):
        """Detect objects in a single frame"""
        results = self.model(
            frame,
            verbose=False,
            conf=self.base_conf_threshold,
            iou=self.nms_iou,
            max_det=self.max_detections,
            imgsz=self.imgsz,
        )
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    class_name = self.model.names[class_id]
                    class_threshold = self._get_class_threshold(class_name)
                    if float(confidence) < class_threshold:
                        continue
                    
                    detections.append({
                        'bbox': [x1, y1, x2, y2],
                        'confidence': float(confidence),
                        'class_id': class_id,
                        'class_name': class_name
                    })

        filtered_detections = self._temporal_filter(detections)
        return filtered_detections, results