from pathlib import Path
from typing import Dict, List, Optional

import torch
import yaml
from ultralytics import YOLO


class SpecializedDetector:
    """
    Optional secondary YOLO detectors for niche domains such as weapon or fire.
    Models are loaded only if paths are configured in detection_config.yaml.
    """

    def __init__(self, config_path: str = "config/detection_config.yaml"):
        self.config_path = Path(config_path)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.weapon_model = None
        self.weapon_labels: Optional[set] = None
        self.weapon_conf = 0.35

        self.fire_model = None
        self.fire_labels: Optional[set] = None
        self.fire_conf = 0.30

        self._load_from_config()

    def _load_from_config(self):
        if not self.config_path.exists():
            return

        with self.config_path.open("r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}

        section = config.get("specialized_models", {}) or {}
        weapon_cfg = section.get("weapon", {}) or {}
        fire_cfg = section.get("fire", {}) or {}

        self.weapon_model = self._maybe_load_model(weapon_cfg.get("path"))
        self.weapon_labels = self._normalize_label_list(weapon_cfg.get("labels"))
        self.weapon_conf = float(weapon_cfg.get("confidence", self.weapon_conf))

        self.fire_model = self._maybe_load_model(fire_cfg.get("path"))
        self.fire_labels = self._normalize_label_list(fire_cfg.get("labels"))
        self.fire_conf = float(fire_cfg.get("confidence", self.fire_conf))

    def _normalize_label_list(self, labels) -> Optional[set]:
        if not labels:
            return None
        return {str(label).lower() for label in labels}

    def _maybe_load_model(self, path: Optional[str]):
        if not path:
            return None
        model_path = Path(path)
        if not model_path.exists():
            print(f"[SpecializedDetector] Skipping missing model: {model_path}")
            return None
        model = YOLO(str(model_path))
        model.to(self.device)
        return model

    def _run_model(self, model, frame, conf_threshold: float, label_filter: Optional[set], override_name: Optional[str] = None) -> List[Dict]:
        if model is None:
            return []

        outputs = model(frame, verbose=False)
        detections: List[Dict] = []
        for result in outputs:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                confidence = float(box.conf[0].cpu().item())
                if confidence < conf_threshold:
                    continue
                class_id = int(box.cls[0].cpu().item())
                class_name = result.names.get(class_id, f"class_{class_id}")
                if label_filter and class_name.lower() not in label_filter:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
                detections.append(
                    {
                        "bbox": [x1, y1, x2, y2],
                        "confidence": confidence,
                        "class_id": class_id,
                        "class_name": override_name or class_name,
                    }
                )
        return detections

    def detect_weapons(self, frame) -> List[Dict]:
        """
        Detect weapons using the optional specialized model. If no model is
        configured, returns an empty list.
        """
        return self._run_model(
            self.weapon_model,
            frame,
            self.weapon_conf,
            self.weapon_labels,
            override_name="weapon",
        )

    def detect_fire(self, frame) -> List[Dict]:
        """
        Detect fire/flames using the optional specialized model. If no model is
        configured, returns an empty list.
        """
        return self._run_model(
            self.fire_model,
            frame,
            self.fire_conf,
            self.fire_labels,
            override_name="fire",
        )

    def detect(self, frame) -> Dict[str, List[Dict]]:
        """
        Run all configured specialized detectors. Keys:
            - weapon: list of weapon detections
            - fire: list of fire detections
        """
        return {
            "weapon": self.detect_weapons(frame),
            "fire": self.detect_fire(frame),
        }

