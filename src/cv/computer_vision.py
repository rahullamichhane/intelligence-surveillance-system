"""
Computer Vision Module
Enhanced CV features: image enhancement, feature extraction, ReID
"""
import cv2
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class CVConfig:
    """Configuration for CV processing"""
    enable_denoising: bool = True
    enable_enhancement: bool = True
    enable_reid: bool = True
    enable_super_resolution: bool = False
    denoise_strength: int = 10
    enhancement_strength: float = 1.2
    
    @classmethod
    def from_config(cls, config_path: str = "config/cv_config.yaml"):
        try:
            import yaml
            with open(config_path, 'r') as f:
                config_data = yaml.safe_load(f)
            if config_data:
                return cls(**config_data)
        except Exception:
            pass
        return cls()


class FeatureExtractor:
    """Extract visual features from detections"""
    
    def __init__(self):
        self.feature_dim = 512
        
    def extract(self, image: np.ndarray, bbox: List[int]) -> np.ndarray:
        """Extract features from region"""
        x1, y1, x2, y2 = map(int, bbox)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
        
        roi = image[y1:y2, x1:x2]
        if roi.size == 0:
            return np.zeros(self.feature_dim)
            
        # Resize to standard size
        roi = cv2.resize(roi, (64, 64))
        
        # Simple feature: flatten + HOG-like
        features = self._extract_simple(roi)
        return features
        
    def _extract_simple(self, roi: np.ndarray) -> np.ndarray:
        """Simple feature extraction"""
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
        
        # Resize to feature vector
        resized = cv2.resize(gray, (8, 8))
        features = resized.flatten() / 255.0
        
        # Add simple statistics
        stats = [
            np.mean(gray), np.std(gray), np.min(gray), np.max(gray),
            gray.shape[0] / roi.shape[0] if roi.shape[0] else 0,
            gray.shape[1] / roi.shape[1] if roi.shape[1] else 0,
        ]
        
        return np.concatenate([features, np.array(stats)])


class ReID:
    """Re-identification for tracking across cameras"""
    
    def __init__(self):
        self.features: Dict[int, np.ndarray] = {}
        self.history: Dict[int, List] = {}
        self.feature_extractor = FeatureExtractor()
        self.cosine_threshold = 0.7
        
    def update(self, track_id: int, image: np.ndarray, bbox: List[int]):
        """Update feature for track"""
        feature = self.feature_extractor.extract(image, bbox)
        self.features[track_id] = feature
        
        if track_id not in self.history:
            self.history[track_id] = []
        self.history[track_id].append(feature)
        
    def match(self, feature: np.ndarray, top_k: int = 3) -> List[Tuple[int, float]]:
        """Match feature to existing tracks"""
        scores = []
        
        for track_id, existing_feature in self.features.items():
            sim = self._cosine_similarity(feature, existing_feature)
            scores.append((track_id, sim))
            
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
        
    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity"""
        if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
            return 0.0
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


class ImageEnhancer:
    """Image enhancement for better detection"""
    
    def __init__(self, config: CVConfig = None):
        self.config = config or CVConfig()
        
    def enhance(self, frame: np.ndarray) -> np.ndarray:
        """Enhance frame quality"""
        if not self.config.enable_enhancement:
            return frame
            
        result = frame.copy()
        
        # Adaptive histogram equalization
        for i in range(3):
            if result.shape[2 if len(result.shape) > 2 else 1] >= 3:
                lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                l = cv2.equalizeHist(l)
                result = cv2.merge([l, a, b])
                result = cv2.cvtColor(result, cv2.COLOR_LAB2BGR)
                
        # Increase contrast
        result = cv2.convertScaleAbs(result, alpha=self.config.enhancement_strength, beta=0)
        
        # Denoise
        if self.config.enable_denoising:
            result = cv2.fastNlMeansDenoisingColored(
                result, None, self.config.denoise_strength, 
                self.config.denoise_strength, 7, 21
            )
            
        return result
        
    def sharpen(self, frame: np.ndarray) -> np.ndarray:
        """Sharpen frame"""
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        return cv2.filter2D(frame, -1, kernel)


class ComputerVision:
    """
    Enhanced computer vision processing
    """
    
    def __init__(self, config: CVConfig = None):
        self.config = config or CVConfig()
        self.enabled = True
        
        self.denoiser = None
        self.enhancer = ImageEnhancer(config)
        self.reid = ReID()
        self.feature_extractor = FeatureExtractor()
        
    def process_frame(self, frame: np.ndarray, detections: List[Dict]) -> Dict:
        """Process frame with CV enhancements"""
        results = {
            'enhanced': frame,
            'features': [],
            'reid_matches': []
        }
        
        # Enhance frame
        if self.config.enable_enhancement:
            results['enhanced'] = self.enhancer.enhance(frame)
            
        # Extract features
        if self.config.enable_reid:
            for det in detections:
                bbox = det.get('bbox', [])
                if len(bbox) == 4:
                    feature = self.feature_extractor.extract(frame, list(map(int, bbox)))
                    results['features'].append({
                        'track_id': det.get('track_id'),
                        'feature': feature
                    })
                    
                    # Update ReID
                    track_id = det.get('track_id')
                    if track_id is not None:
                        self.reid.update(track_id, frame, list(map(int, bbox)))
                        
        return results
        
    def match_track(self, feature: np.ndarray) -> List[Tuple[int, float]]:
        """Match detection to existing track"""
        return self.reid.match(feature)
        
    def get_status(self) -> str:
        """Get CV status"""
        return 'active' if self.enabled else 'disabled'


def create_computer_vision(config: CVConfig = None) -> ComputerVision:
    """Factory function"""
    return ComputerVision(config)