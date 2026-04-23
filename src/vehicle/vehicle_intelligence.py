"""
Vehicle Intelligence
Multi-view LPR, Vehicle Re-ID, Classification
"""
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from collections import deque, defaultdict
import time
import logging

logger = logging.getLogger(__name__)


@dataclass
class VehicleConfig:
    """Configuration for vehicle intelligence"""
    enable_lpr: bool = True
    enable_classification: bool = True
    enable_reid: bool = True
    enable_damage: bool = True
    enable_cargo: bool = True
    lpr_confidence: float = 0.6
    reid_history: int = 30
    multi_view_angle_tolerance: float = 30.0  # degrees
    
    # Vehicle classes
    vehicle_types: List[str] = field(default_factory=lambda: [
        'car', 'truck', 'van', 'bus', 'motorcycle', 'bicycle'
    ])
    
    # Colors
    vehicle_colors: List[str] = field(default_factory=lambda: [
        'white', 'black', 'silver', 'red', 'blue', 'green', 'yellow', 'brown', 'other'
    ])
    
    @classmethod
    def from_config(cls, config_path: str = "config/vehicle_config.yaml"):
        try:
            import yaml
            with open(config_path, 'r') as f:
                data = yaml.safe_load(f)
            if data:
                return cls(**data)
        except Exception:
            pass
        return cls()


class LicensePlateResult:
    """License plate detection result"""
    plate_number: str
    confidence: float
    bbox: List[int]
    angle: float  # viewing angle
    view: str  # front, rear, side
    
    def to_dict(self) -> dict:
        return {
            'plate': self.plate_number,
            'confidence': self.confidence,
            'bbox': self.bbox,
            'angle': self.angle,
            'view': self.view
        }


class VehicleReID:
    """Vehicle Re-identification"""
    
    def __init__(self):
        self.features: Dict[int, np.ndarray] = {}
        self.history: Dict[int, List] = defaultdict(list)
        self.feature_dim = 256
        
    def extract_feature(self, image: np.ndarray, bbox: List[int]) -> np.ndarray:
        """Extract vehicle feature"""
        x1, y1, x2, y2 = map(int, bbox)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
        
        roi = image[y1:y2, x1:x2]
        if roi.size == 0:
            return np.zeros(self.feature_dim)
            
        # Resize to standard
        roi = cv2.resize(roi, (64, 64))
        
        # Simple feature extraction
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
        features = gray.flatten() / 255.0
        
        # Add color histogram
        if len(roi.shape) == 3:
            color_hist = []
            for i in range(3):
                hist = cv2.calcHist([roi], [i], None, [16], [0, 256])
                color_hist.extend(hist.flatten() / (roi.shape[0] * roi.shape[1]))
            features = np.concatenate([features, np.array(color_hist)])
        
        # Pad or trim to feature dim
        if len(features) < self.feature_dim:
            features = np.pad(features, (0, self.feature_dim - len(features)))
        elif len(features) > self.feature_dim:
            features = features[:self.feature_dim]
            
        return features
        
    def update(self, track_id: int, feature: np.ndarray):
        """Update vehicle feature"""
        self.features[track_id] = feature
        self.history[track_id].append(feature)
        
    def match(self, feature: np.ndarray, track_id: int = None) -> List[Tuple[int, float]]:
        """Match to existing vehicles"""
        scores = []
        
        for tid, existing in self.features.items():
            if track_id and tid == track_id:
                continue
            sim = self._cosine_sim(feature, existing)
            scores.append((tid, sim))
            
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:5]
        
    def _cosine_sim(self, a: np.ndarray, b: np.ndarray) -> float:
        if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
            return 0.0
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


class MultiViewLPR:
    """Multi-view License Plate Recognition"""
    
    def __init__(self, config: VehicleConfig):
        self.config = config
        self.plate_history: deque = deque(maxlen=100)
        self.view_angles: Dict[str, float] = {}
        
    def process(self, detections: List[Dict], frame: np.ndarray) -> List[LicensePlateResult]:
        """Process detections for plates"""
        plates = []
        
        for det in detections:
            if det.get('class_name', '').lower() not in ['car', 'truck', 'van', 'bus']:
                continue
                
            bbox = det.get('bbox', [])
            if len(bbox) != 4:
                continue
                
            # Extract plate region (front or rear)
            x1, y1, x2, y2 = map(int, bbox)
            plate_region = frame[y1:y2, x1:x2]
            
            if plate_region.size == 0:
                continue
                
            # Detect angle based on aspect ratio
            h, w = plate_region.shape[:2]
            aspect = w / max(1, h)
            
            if aspect > 2.5:
                view = 'rear'  # Typical rear plate
            elif aspect > 1.5:
                view = 'side'
            else:
                view = 'front'
                
            # Try to read plate (simplified - use OCR if available)
            plate_result = self._read_plate(plate_region, view)
            if plate_result:
                plates.append(plate_result)
                
        return plates
        
    def _read_plate(self, region: np.ndarray, view: str) -> Optional[LicensePlateResult]:
        """Read license plate - simplified version"""
        # In production, integrate EasyOCR/PPOCR here
        # For now, return placeholder
        try:
            h, w = region.shape[:2]
            return LicensePlateResult(
                plate_number="DETECTING",
                confidence=0.5,
                bbox=[0, 0, w, h],
                angle=0.0,
                view=view
            )
        except:
            return None


class VehicleIntelligence:
    """
    Vehicle Intelligence System
    Multi-view LPR, Classification, Re-ID, Damage, Cargo
    """
    
    def __init__(self, config: VehicleConfig = None):
        self.config = config or VehicleConfig()
        self.enabled = True
        
        # Components
        self.lpr = MultiViewLPR(self.config)
        self.reid = VehicleReID()
        self.classifier = None
        self.damage_detector = None
        self.cargo_detector = None
        
        # State
        self.vehicle_count = 0
        self.plate_count = 0
        self.reid_count = 0
        
        logger.info("Vehicle Intelligence initialized")
        
    def process(self, detections: List[Dict], frame: np.ndarray, 
              timestamp: float = None) -> Dict:
        """Process frame for vehicle intelligence"""
        timestamp = timestamp or time.time()
        
        results = {
            'vehicles': [],
            'plates': [],
            'classifications': [],
            'reid_matches': [],
            'damage': [],
            'cargo': [],
            'status': 'normal'
        }
        
        # Filter vehicle detections
        vehicles = [d for d in detections 
                    if d.get('class_name', '').lower() 
                    in self.config.vehicle_types]
        
        results['vehicles'] = vehicles
        self.vehicle_count = len(vehicles)
        
        # Multi-view LPR
        if self.config.enable_lpr:
            plates = self.lpr.process(vehicles, frame)
            results['plates'] = [p.to_dict() for p in plates]
            self.plate_count = len(plates)
            
        # Vehicle Re-ID
        if self.config.enable_reid:
            for vehicle in vehicles:
                track_id = vehicle.get('track_id')
                if track_id is None:
                    continue
                    
                bbox = vehicle.get('bbox', [])
                if len(bbox) != 4:
                    continue
                    
                feature = self.reid.extract_feature(frame, bbox)
                self.reid.update(track_id, feature)
                
                # Check for matches
                matches = self.reid.match(feature, track_id)
                if matches and matches[0][1] > 0.7:
                    results['reid_matches'].append({
                        'track_id': track_id,
                        'matched_id': matches[0][0],
                        'confidence': matches[0][1]
                    })
                    self.reid_count += 1
                    
        return results
        
    def get_status(self) -> str:
        """Get status"""
        if self.vehicle_count > 10:
            return 'high_traffic'
        elif self.vehicle_count > 0:
            return 'active'
        return 'idle'
        
    def get_health_report(self) -> dict:
        """Get report"""
        return {
            'status': self.get_status(),
            'vehicle_count': self.vehicle_count,
            'plate_count': self.plate_count,
            'reid_matches': self.reid_count,
            'config': {
                'enable_lpr': self.config.enable_lpr,
                'enable_reid': self.config.enable_reid,
                'enable_classification': self.config.enable_classification,
                'enable_damage': self.config.enable_damage,
                'enable_cargo': self.config.enable_cargo
            }
        }
        
    def get_recommendations(self) -> List[str]:
        """Get recommendations"""
        recommendations = []
        
        if self.plate_count > 5:
            recommendations.append("High vehicle traffic detected")
            
        if self.reid_count > 0:
            recommendations.append(f"Re-identified {self.reid_count} vehicles")
            
        if not recommendations:
            recommendations.append("Vehicle intelligence active")
            
        return recommendations


def create_vehicle_intelligence(config: VehicleConfig = None) -> VehicleIntelligence:
    """Factory function"""
    return VehicleIntelligence(config)