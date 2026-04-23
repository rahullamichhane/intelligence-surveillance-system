"""
Vehicle Classifier
Make/Model/Color Classification
"""
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


# Common vehicle makes and models
VEHICLE_MAKES = [
    'toyota', 'honda', 'ford', 'chevrolet', 'bmw', 'mercedes', 'audi',
    'volkswagen', 'nissan', 'hyundai', 'kia', 'tesla', 'jeep', 'subaru',
    'mazda', 'lexus', 'porsche', 'jaguar', 'land_rover', 'volvo'
]

VEHICLE_MODELS = [
    'camry', 'civic', 'corolla', 'Accord', 'f150', 'silverado',
    'mustang', 'civic', 'prius', 'rav4', 'highlander', 'pilot',
    'explorer', 'expedition', 'tahoe', 'escalade', 'x5', 'x3',
    'gle', 'gla', 'c-class', 'a4', 'a6', '3series', '5series'
]

VEHICLE_COLORS = [
    ('white', (240, 240, 240)),
    ('black', (30, 30, 30)),
    ('silver', (192, 192, 192)),
    ('gray', (128, 128, 128)),
    ('red', (200, 50, 50)),
    ('blue', (50, 100, 200)),
    ('green', (50, 150, 50)),
    ('yellow', (220, 220, 50)),
    ('brown', (100, 60, 40)),
    ('orange', (200, 120, 50)),
    ('gold', (200, 180, 50)),
    ('beige', (220, 200, 170)),
    ('purple', (120, 50, 150)),
    ('pink', (200, 150, 170)),
]


class ColorClassifier:
    """Classify vehicle color"""
    
    def __init__(self):
        self.colors = VEHICLE_COLORS
        
    def classify(self, image: np.ndarray) -> Tuple[str, float]:
        """Classify color from vehicle image"""
        if image.size == 0:
            return 'unknown', 0.0
            
        # Get dominant color
        h, w = image.shape[:2]
        
        # Sample center region (ignore edges)
        margin = int(min(w, h) * 0.2)
        center = image[margin:h-margin, margin:w-margin]
        
        if center.size == 0:
            return 'unknown', 0.0
            
        # Calculate average color
        avg_color = np.mean(center, axis=(0, 1))
        
        # Find closest color
        best_match = 'unknown'
        best_distance = float('inf')
        
        for name, rgb in self.colors:
            dist = np.sqrt(
                (avg_color[0] - rgb[0])**2 +
                (avg_color[1] - rgb[1])**2 +
                (avg_color[2] - rgb[2])**2
            )
            if dist < best_distance:
                best_distance = dist
                best_match = name
                
        # Confidence based on distance
        max_dist = 255 * np.sqrt(3)
        confidence = 1.0 - (best_distance / max_dist)
        
        return best_match, max(0.5, min(0.95, confidence))


class MakeModelClassifier:
    """Classify vehicle make and model"""
    
    def __init__(self):
        self.makes = VEHICLE_MAKES
        self.models = VEHICLE_MODELS
        
        # Simple template features (in production, use CNN)
        self.templates = self._load_templates()
        
    def _load_templates(self) -> Dict:
        """Load vehicle templates"""
        # Simplified - in production load pre-trained model
        return {
            'sedan': {'aspect_ratio': (1.8, 2.5), 'shape': 'rectangle'},
            'suv': {'aspect_ratio': (1.6, 2.2), 'shape': 'boxy'},
            'truck': {'aspect_ratio': (1.4, 2.0), 'shape': 'boxy'},
            'van': {'aspect_ratio': (1.5, 2.5), 'shape': 'boxy'},
            'sports': {'aspect_ratio': (1.9, 2.8), 'shape': 'aerodynamic'},
        }
        
    def classify(self, image: np.ndarray, bbox: List[int] = None) -> Dict:
        """Classify make and model"""
        result = {
            'type': 'unknown',
            'make': 'unknown',
            'model': 'unknown',
            'confidence': 0.0
        }
        
        if image.size == 0:
            return result
            
        h, w = image.shape[:2]
        aspect = w / max(1, h)
        
        # Classify body type
        for vtype, props in self.templates.items():
            ar_min, ar_max = props['aspect_ratio']
            if ar_min <= aspect <= ar_max:
                result['type'] = vtype
                result['confidence'] = 0.6
                break
                
        # Try to identify make (simplified - uses color + size heuristics)
        # In production, use trained model
        result['make'] = self._infer_make(image)
        result['model'] = 'unknown'  # Would need CNN
            
        return result
        
    def _infer_make(self, image: np.ndarray) -> str:
        """Infer make from image (simplified)"""
        # Use average color and size as heuristics
        # In production: use trained classifier
        h, w = image.shape[:2]
        area = h * w
        
        if area > 250000:  # Large vehicle
            return 'ford'  # Example
        elif area > 150000:  # Medium
            return 'toyota'
        else:
            return 'honda'


class VehicleClassifier:
    """
    Vehicle Classification System
    Make/Model/Color
    """
    
    def __init__(self):
        self.color_classifier = ColorClassifier()
        self.make_model_classifier = MakeModelClassifier()
        
    def classify(self, image: np.ndarray, bbox: List[int] = None) -> Dict:
        """Classify vehicle"""
        result = {
            'color': {'name': 'unknown', 'confidence': 0.0},
            'type': 'unknown',
            'make': 'unknown',
            'model': 'unknown',
            'confidence': 0.0
        }
        
        if image.size == 0:
            return result
            
        # Color classification
        color_name, color_conf = self.color_classifier.classify(image)
        result['color'] = {
            'name': color_name,
            'confidence': color_conf
        }
        
        # Make/model classification
        mm_result = self.make_model_classifier.classify(image, bbox)
        result.update(mm_result)
        
        # Overall confidence
        result['confidence'] = (color_conf + mm_result['confidence']) / 2
        
        return result
        
    def classify_batch(self, images: List[np.ndarray]) -> List[Dict]:
        """Classify multiple vehicles"""
        return [self.classify(img) for img in images]
        
    def get_color_list(self) -> List[str]:
        """Get available colors"""
        return [c[0] for c in VEHICLE_COLORS]
        
    def get_make_list(self) -> List[str]:
        """Get available makes"""
        return self.make_model_classifier.makes


def create_vehicle_classifier() -> VehicleClassifier:
    """Factory function"""
    return VehicleClassifier()