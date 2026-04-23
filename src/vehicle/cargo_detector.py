"""
Cargo Detector
Load/cargo detection for vehicles
"""
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import deque
import logging

logger = logging.getLogger(__name__)


@dataclass
class CargoLoad:
    """Detected cargo load"""
    cargo_type: str  # empty, covered, open, container, bulk
    confidence: float
    fill_level: float  # 0.0 - 1.0
    bbox: List[int]


class CargoAnalyzer:
    """Analyze vehicle for cargo"""
    
    def __init__(self):
        self.cargo_types = {
            'empty': {'color_range': None, 'edge_density': 0.1},
            'covered': {'color_range': [(200, 200, 200), (255, 255, 255)], 'texture': 'smooth'},
            'open': {'color_range': [(100, 80, 50), (180, 160, 120)], 'texture': 'rough'},
            'container': {'aspect': (1.5, 3.0), 'shape': 'rectangle'},
            'bulk': {'color_range': [(160, 140, 100), (200, 180, 140)], 'texture': 'granular'}
        }
        
    def analyze(self, image: np.ndarray, vehicle_bbox: List[int] = None) -> List[CargoLoad]:
        """Analyze cargo"""
        if image is None or image.size == 0:
            return []
            
        if vehicle_bbox:
            x1, y1, x2, y2 = map(int, vehicle_bbox)
            roi = image[y1:y2, x1:x2]
        else:
            roi = image
            
        if roi.size == 0:
            return []
            
        cargo_detections = []
        
        # Analyze ROI for cargo
        h, w = roi.shape[:2]
        
        # Focus on bed/trailer area (typically lower half)
        bed_y1 = int(h * 0.4)
        bed = roi[bed_y1:, :] if bed_y1 < h else roi
        
        if bed.size == 0:
            return []
            
        # Detect cargo type
        cargo = self._classify_cargo(bed)
        if cargo:
            cargo_detections.append(cargo)
            
        return cargo_detections
        
    def _classify_cargo(self, image: np.ndarray) -> Optional[CargoLoad]:
        """Classify cargo type"""
        if image.size == 0:
            return None
            
        h, w = image.shape[:2]
        aspect = w / max(1, h)
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # Calculate edge density (more edges = more texture = loaded)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        # Calculate color statistics
        if len(image.shape) == 3:
            avg_color = np.mean(image, axis=(0, 1))
        else:
            avg_color = np.mean(image)
            
        # Classify based on features
        if edge_density < self.cargo_types['empty']['edge_density']:
            return CargoLoad(
                cargo_type='empty',
                confidence=0.8,
                fill_level=0.0,
                bbox=[0, 0, w, h]
            )
            
        # Check for container-like shape
        if 1.5 < aspect < 3.0 and edge_density < 0.15:
            return CargoLoad(
                cargo_type='container',
                confidence=0.7,
                fill_level=0.9,
                bbox=[0, 0, w, h]
            )
            
        # Check for covered cargo
        if np.mean(avg_color) > 200:
            return CargoLoad(
                cargo_type='covered',
                confidence=0.6,
                fill_level=0.8,
                bbox=[0, 0, w, h]
            )
            
        # Default to open/bulk
        return CargoLoad(
            cargo_type='bulk' if edge_density > 0.2 else 'open',
            confidence=0.5,
            fill_level=0.6,
            bbox=[0, 0, w, h]
        )


class LoadTypeDetector:
    """Detect specific load types"""
    
    def __init__(self):
        self.load_templates = {
            'construction': {
                'colors': [(150, 140, 130), (180, 170, 150)],
                'shapes': ['heap', 'pile']
            },
            'furniture': {
                'colors': [(139, 119, 101), (160, 140, 120)],
                'shapes': ['rectangle', 'box']
            },
            'containers': {
                'colors': [(100, 100, 140), (140, 140, 180)],
                'shapes': ['rectangle']
            },
            'vehicles': {
                'colors': None,
                'shapes': ['car_shape']
            },
            'livestock': {
                'colors': None,
                'shapes': ['irregular']
            }
        }
        
    def detect(self, image: np.ndarray) -> List[Dict]:
        """Detect specific load types"""
        detected = []
        
        if image is None or image.size == 0:
            return detected
            
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # Edge detection for shape analysis
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Analyze contours
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 500:  # Minimum size
                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
                
                # Simple shape classification
                if len(approx) == 4:
                    detected.append({
                        'type': 'container_or_box',
                        'area': area,
                        'shape': 'rectangle'
                    })
                elif len(approx) > 6:
                    detected.append({
                        'type': 'bulk',
                        'area': area,
                        'shape': 'irregular'
                    })
                    
        return detected


class CargoDetector:
    """
    Cargo/Load Detection
    Detects cargo in vehicles (trucks, vans)
    """
    
    def __init__(self):
        self.cargo_analyzer = CargoAnalyzer()
        self.load_detector = LoadTypeDetector()
        self.load_history: deque = deque(maxlen=100)
        
    def detect(self, image: np.ndarray, vehicle_bbox: List[int] = None) -> Dict:
        """Detect cargo"""
        cargo_list = self.cargo_analyzer.analyze(image, vehicle_bbox)
        specific = self.load_detector.detect(image)
        
        result = {
            'has_cargo': len(cargo_list) > 0,
            'cargo_type': 'unknown',
            'fill_level': 0.0,
            'confidence': 0.0,
            'load_types': specific
        }
        
        if cargo_list:
            cargo = cargo_list[0]
            result['cargo_type'] = cargo.cargo_type
            result['fill_level'] = cargo.fill_level
            result['confidence'] = cargo.confidence
            
        # Store history
        self.load_history.append(result)
        
        return result
        
    def get_load_stats(self) -> Dict:
        """Get load statistics"""
        if not self.load_history:
            return {'total_scans': 0, 'loaded_rate': 0.0}
            
        total = len(self.load_history)
        loaded = sum(1 for l in self.load_history if l['has_cargo'])
        
        return {
            'total_scans': total,
            'loaded_vehicles': loaded,
            'loaded_rate': loaded / total if total > 0 else 0.0,
            'empty_rate': (total - loaded) / total if total > 0 else 0.0
        }
        
    def get_recommendations(self) -> List[str]:
        """Get recommendations"""
        stats = self.get_load_stats()
        
        if stats['loaded_rate'] > 0.8:
            return ["High cargo activity detected"]
        elif stats['loaded_rate'] < 0.2:
            return ["Low cargo activity - monitor for anomalies"]
            
        return []


def create_cargo_detector() -> CargoDetector:
    """Factory function"""
    return CargoDetector()