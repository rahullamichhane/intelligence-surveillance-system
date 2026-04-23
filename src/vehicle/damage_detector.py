"""
Damage Detector
Visual vehicle damage assessment
"""
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class DamageRegion:
    """Region of damage"""
    bbox: List[int]
    damage_type: str  # scratch, dent, crack, missing
    severity: str  # minor, moderate, severe
    confidence: float


class DamageAnalyzer:
    """Analyze image for damage indicators"""
    
    def __init__(self):
        self.thresholds = {
            'scratch': {'length': 50, 'width': 3},
            'dent': {'size': 500, 'contrast': 30},
            'crack': {'length': 30, 'width': 2},
            'missing': {'size': 1000}
        }
        
    def analyze(self, image: np.ndarray, bbox: List[int] = None) -> List[DamageRegion]:
        """Analyze for damage"""
        if image is None or image.size == 0:
            return []
            
        # Use full image or ROI
        if bbox:
            x1, y1, x2, y2 = map(int, bbox)
            roi = image[y1:y2, x1:x2]
        else:
            roi = image
            
        if roi.size == 0:
            return []
            
        damages = []
        
        # Check for scratches (linear features)
        scratches = self._detect_scratches(roi)
        damages.extend(scratches)
        
        # Check for dents (surface irregularities)
        dents = self._detect_dents(roi)
        damages.extend(dents)
        
        # Check for cracks
        cracks = self._detect_cracks(roi)
        damages.extend(cracks)
        
        return damages
        
    def _detect_scratches(self, image: np.ndarray) -> List[DamageRegion]:
        """Detect scratches"""
        damages = []
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # Edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Find lines
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 50, minLineLength=30, maxLineGap=5)
        
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                
                if length > self.thresholds['scratch']['length']:
                    damages.append(DamageRegion(
                        bbox=[x1, y1, x2, y2],
                        damage_type='scratch',
                        severity='minor' if length < 100 else 'moderate',
                        confidence=0.7
                    ))
                    
        return damages
        
    def _detect_dents(self, image: np.ndarray) -> List[DamageRegion]:
        """Detect dents"""
        damages = []
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # Blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Find contours
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            
            if area > self.thresholds['dent']['size']:
                x, y, w, h = cv2.boundingRect(cnt)
                
                # Check if it's somewhat circular (dent-like)
                perimeter = cv2.arcLength(cnt, True)
                circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
                
                if 0.2 < circularity < 0.8:
                    damages.append(DamageRegion(
                        bbox=[x, y, x+w, y+h],
                        damage_type='dent',
                        severity='moderate',
                        confidence=0.6
                    ))
                    
        return damages
        
    def _detect_cracks(self, image: np.ndarray) -> List[DamageRegion]:
        """Detect cracks"""
        damages = []
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        enhanced = clahe.apply(gray)
        
        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        morphed = cv2.morphologyEx(enhanced, cv2.MORPH_TOPHAT, kernel)
        
        # Edge detection
        edges = cv2.Canny(morphed, 30, 100)
        
        # Find lines
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 30, minLineLength=20, maxLineGap=3)
        
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                
                if length > self.thresholds['crack']['length']:
                    damages.append(DamageRegion(
                        bbox=[x1, y1, x2, y2],
                        damage_type='crack',
                        severity='severe',
                        confidence=0.65
                    ))
                    
        return damages


class DamageDetector:
    """
    Vehicle Damage Detection
    Detects scratches, dents, cracks in vehicle images
    """
    
    def __init__(self):
        self.analyzer = DamageAnalyzer()
        self.damage_history: List[Dict] = []
        
    def detect(self, image: np.ndarray, bbox: List[int] = None) -> Dict:
        """Detect damage in vehicle image"""
        damages = self.analyzer.analyze(image, bbox)
        
        result = {
            'has_damage': len(damages) > 0,
            'damage_count': len(damages),
            'damages': [],
            'severity': 'none',
            'overall_confidence': 0.0
        }
        
        for d in damages:
            result['damages'].append({
                'type': d.damage_type,
                'severity': d.severity,
                'bbox': d.bbox,
                'confidence': d.confidence
            })
            
        # Determine overall severity
        if damages:
            severities = [d.severity for d in damages]
            if 'severe' in severities:
                result['severity'] = 'severe'
            elif 'moderate' in severities:
                result['severity'] = 'moderate'
            else:
                result['severity'] = 'minor'
                
            result['overall_confidence'] = np.mean([d.confidence for d in damages])
            
        # Store history
        if result['has_damage']:
            self.damage_history.append(result)
            
        return result
        
    def get_damage_stats(self) -> Dict:
        """Get damage statistics"""
        if not self.damage_history:
            return {'total_inspections': 0, 'damage_rate': 0.0}
            
        total = len(self.damage_history)
        with_damage = sum(1 for d in self.damage_history if d['has_damage'])
        
        return {
            'total_inspections': total,
            'with_damage': with_damage,
            'damage_rate': with_damage / total if total > 0 else 0.0,
            'damage_types': self._count_types()
        }
        
    def _count_types(self) -> Dict:
        """Count damage types"""
        counts = {'scratch': 0, 'dent': 0, 'crack': 0, 'missing': 0}
        
        for record in self.damage_history:
            for dmg in record.get('damages', []):
                dmg_type = dmg.get('type', '')
                if dmg_type in counts:
                    counts[dmg_type] += 1
                    
        return counts


def create_damage_detector() -> DamageDetector:
    """Factory function"""
    return DamageDetector()