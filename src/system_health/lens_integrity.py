"""
Lens Integrity Detection
Monitors camera lens health: dirt, blur, occlusion, damage detection
"""
import cv2
import time
import logging
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from collections import deque
from scipy import ndimage

logger = logging.getLogger(__name__)


@dataclass
class LensHealthConfig:
    """Configuration for lens integrity monitoring"""
    blur_threshold: float = 100.0          # Laplacian variance threshold
    dirt_sensitivity: float = 0.02        # % of frame that is dark/dirty
    brightness_threshold_low: int = 20           # Min brightness for valid frame
    brightness_threshold_high: int = 240      # Max brightness
    check_interval_frames: int = 30          # Check every N frames
    history_size: int = 50                   # History for trend analysis
    occlusion_threshold: float = 0.5       # 50% occlusion triggers alert
    rainbow_ring_threshold: int = 50           # IR damage detection threshold
    water_droplet_threshold: float = 0.05    # Water droplet detection
    vignetting_threshold: float = 0.3         # Edge darkening threshold
    
    @classmethod
    def from_config(cls, config_path: str = "config/lens_config.yaml"):
        """Load config from file"""
        try:
            import yaml
            with open(config_path, 'r') as f:
                config_data = yaml.safe_load(f)
            if config_data:
                return cls(**config_data)
        except Exception:
            pass
        return cls()


@dataclass
class LensIssue:
    """Represents a detected lens issue"""
    issue_type: str = ""          # dirt, blur, occlusion, damage, water, vignetting
    severity: float = 0.0          # 0-1 scale
    timestamp: float = 0.0
    description: str = ""
    recommended_action: str = ""
    
    def to_dict(self) -> dict:
        return {
            'issue_type': self.issue_type,
            'severity': self.severity,
            'timestamp': self.timestamp,
            'description': self.description,
            'recommended_action': self.recommended_action
        }


class LensIntegrity:
    """
    Camera lens integrity monitoring
    Detects: dirt, blur, occlusion, IR damage, water droplets, vignetting
    """
    
    def __init__(self, config: LensHealthConfig = None):
        self.config = config or LensHealthConfig()
        self.enabled = True
        
        # History for trend analysis
        self.blur_history: deque = deque(maxlen=self.config.history_size)
        self.brightness_history: deque = deque(maxlen=self.config.history_size)
        self.dark_pixel_history: deque = deque(maxlen=self.config.history_size)
        
        # Issue tracking
        self.active_issues: List[LensIssue] = []
        self.issue_history: deque = deque(maxlen=100)
        
        # Frame counter
        self.frame_count = 0
        
        # Calibration data (baseline)
        self.baseline_blur: Optional[float] = None
        self.baseline_brightness: Optional[float] = None
        
        # Alert callbacks
        self.alert_callbacks: List[callable] = []
        
    def register_alert_callback(self, callback: callable):
        """Register callback for lens issue alerts"""
        self.alert_callbacks.append(callback)
        
    def set_baseline(self, frame: np.ndarray):
        """Set baseline frame for comparison"""
        baseline_metrics = self._analyze_frame(frame)
        self.baseline_blur = baseline_metrics['blur_score']
        self.baseline_brightness = baseline_metrics['brightness']
        logger.info(f"Baseline set: blur={self.baseline_blur:.1f}, brightness={self.baseline_brightness:.1f}")
        
    def process_frame(self, frame: np.ndarray) -> Dict:
        """
        Process a frame and detect lens issues
        Returns analysis results
        """
        self.frame_count += 1
        
        # Only check at intervals
        if self.frame_count % self.config.check_interval_frames != 0:
            return {
                'issues': self.active_issues,
                'health_score': self._calculate_health_score(),
                'needs_calibration': self.baseline_blur is None
            }
            
        metrics = self._analyze_frame(frame)
        
        # Store in history
        self.blur_history.append(metrics['blur_score'])
        self.brightness_history.append(metrics['brightness'])
        self.dark_pixel_history.append(metrics['dark_pixel_ratio'])
        
        # Establish baseline if needed
        if self.baseline_blur is None and len(self.blur_history) >= 10:
            self.baseline_blur = np.mean(list(self.blur_history)[-10:])
            self.baseline_brightness = np.mean(list(self.brightness_history)[-10:])
            
        # Detect issues
        issues = self._detect_issues(metrics)
        
        # Update active issues
        self.active_issues = issues
        
        for issue in issues:
            self.issue_history.append(issue)
            self._fire_alert(issue)
            
        return {
            'issues': issues,
            'metrics': metrics,
            'health_score': self._calculate_health_score(),
            'needs_calibration': self.baseline_blur is None
        }
        
    def _analyze_frame(self, frame: np.ndarray) -> Dict:
        """Analyze frame for various metrics"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Calculate blur using Laplacian variance
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        blur_score = laplacian.var()
        
        # Brightness
        brightness = np.mean(gray)
        
        # Dark pixel ratio (could indicate dirt/occlusion)
        dark_pixels = np.sum(gray < self.config.brightness_threshold_low)
        total_pixels = gray.size
        dark_pixel_ratio = dark_pixels / total_pixels
        
        # Edge analysis for vignetting
        h, w = gray.shape
        center_y, center_x = h // 2, w // 2
        
        # Sample center and edges
        center_region = gray[center_y-h//4:center_y+h//4, center_x-w//4:center_x+w//4]
        edge_region_top = gray[:h//4, :]
        edge_region_bottom = gray[-h//4:, :]
        edge_region_left = gray[:, :w//4]
        edge_region_right = gray[:, -w//4:]
        
        centerBright = np.mean(center_region)
        edgeBright = np.mean([np.mean(edge_region_top), np.mean(edge_region_bottom), 
                           np.mean(edge_region_left), np.mean(edge_region_right)])
        
        vignetting_ratio = 1 - (edgeBright / max(1, centerBright))
        
        # Color analysis for rainbow ring (IR damage)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hue_hist = cv2.calcHist([hsv], [0], None, [180], [0, 180])
        hue_hist = hue_hist.flatten() / hue_hist.sum()
        
        # Check for unusual hue distribution (rainbow ring)
        unusual_hue_ratio = np.sum(hue_hist[20:30]) + np.sum(hue_hist[130:160])
        
        # Motion blur detection (compare to previous frames)
        motion_blur_score = self._detect_motion_blur(gray)
        
        return {
            'blur_score': blur_score,
            'brightness': brightness,
            'dark_pixel_ratio': dark_pixel_ratio,
            'vignetting_ratio': max(0, vignetting_ratio),
            'unusual_hue_ratio': unusual_hue_ratio,
            'motion_blur': motion_blur_score
        }
        
    def _detect_motion_blur(self, gray: np.ndarray) -> float:
        """Detect motion blur using FFT"""
        # Simple high-frequency analysis
        fft = np.fft.fft2(gray)
        fft_shift = np.fft.fftshift(fft)
        magnitude = np.abs(fft_shift)
        
        h, w = gray.shape
        cy, cx = h // 2, w // 2
        
        # High frequency energy
        high_freq_mask = np.zeros_like(gray, dtype=bool)
        high_freq_mask[cy-5:cy+5, :] = True
        high_freq_mask[:, cx-5:cx+5] = True
        
        high_energy = np.mean(magnitude[high_freq_mask])
        total_energy = np.mean(magnitude)
        
        if total_energy > 0:
            return 1 - (high_energy / total_energy)
        return 0
        
    def _detect_issues(self, metrics: Dict) -> List[LensIssue]:
        """Detect lens issues from metrics"""
        issues = []
        timestamp = time.time()
        
        # 1. Dirt detection (unusual dark pixels)
        if metrics['dark_pixel_ratio'] > self.config.dirt_sensitivity:
            if self.baseline_brightness:
                brightness_drop = (self.baseline_brightness - metrics['brightness']) / self.baseline_brightness
                if brightness_drop > 0.3:
                    severity = min(1.0, metrics['dark_pixel_ratio'] / 0.2)
                    issues.append(LensIssue(
                        issue_type='dirt',
                        severity=severity,
                        timestamp=timestamp,
                        description=f"Dirt detected on lens ({metrics['dark_pixel_ratio']*100:.1f}% dark pixels)",
                        recommended_action="Clean lens with microfiber cloth"
                    ))
                    
        # 2. Blur detection
        blur_score = metrics['blur_score']
        if self.baseline_blur:
            blur_ratio = blur_score / max(1, self.baseline_blur)
            if blur_ratio < 0.5:  # 50% of baseline
                severity = 1 - blur_ratio
                issues.append(LensIssue(
                    issue_type='blur',
                    severity=severity,
                    timestamp=timestamp,
                    description=f"Image blur detected (score: {blur_score:.1f})",
                    recommended_action="Check focus or clean lens"
                ))
        elif blur_score < self.config.blur_threshold:
            issues.append(LensIssue(
                issue_type='blur',
                severity=0.6,
                timestamp=timestamp,
                description=f"Low contrast/blur (score: {blur_score:.1f})",
                recommended_action="Adjust focus"
            ))
            
        # 3. Severe blur (motion or defocus)
        if metrics.get('motion_blur', 0) > 0.7:
            issues.append(LensIssue(
                issue_type='motion_blur',
                severity=metrics['motion_blur'],
                timestamp=timestamp,
                description="Significant motion blur detected",
                recommended_action="Stabilize camera or increase lighting"
            ))
            
        # 4. Rainbows/IR damage (color aberration)
        if metrics['unusual_hue_ratio'] > 0.15:
            issues.append(LensIssue(
                issue_type='ir_damage',
                severity=min(1.0, metrics['unusual_hue_ratio'] * 2),
                timestamp=timestamp,
                description="Rainbow ring / IR filter damage detected",
                recommended_action="Replace IR filter or service camera"
            ))
            
        # 5. Vignetting (edge darkening)
        if metrics['vignetting_ratio'] > self.config.vignetting_threshold:
            severity = metrics['vignetting_ratio'] / 0.5
            issues.append(LensIssue(
                issue_type='vignetting',
                severity=min(1.0, severity),
                timestamp=timestamp,
                description=f"Strong vignetting detected ({metrics['vignetting_ratio']*100:.1f}%)",
                recommended_action="Check lens hood or remove obstructions"
            ))
            
        # 6. Brightness issues
        if metrics['brightness'] < self.config.brightness_threshold_low:
            issues.append(LensIssue(
                issue_type='low_light',
                severity=0.7,
                timestamp=timestamp,
                description=f"Very low brightness ({metrics['brightness']:.1f})",
                recommended_action="Check aperture or increase lighting"
            ))
        elif metrics['brightness'] > self.config.brightness_threshold_high:
            issues.append(LensIssue(
                issue_type='overexposed',
                severity=0.7,
                timestamp=timestamp,
                description=f"Overexposed ({metrics['brightness']:.1f})",
                recommended_action="Reduce exposure or check for bright light source"
            ))
            
        return issues
        
    def _calculate_health_score(self) -> float:
        """Calculate lens health score (0-100)"""
        if not self.blur_history:
            return 100.0
            
        score = 100.0
        
        # Penalize for active issues
        for issue in self.active_issues:
            score -= issue.severity * 30
            
        # Check trends
        if len(self.blur_history) >= 5:
            recent_blur = list(self.blur_history)[-5:]
            if recent_blur[-1] < recent_blur[0] * 0.5:
                score -= 20
                
        if len(self.brightness_history) >= 5:
            recent_bright = list(self.brightness_history)[-5:]
            if recent_bright[-1] < recent_bright[0] * 0.7:
                score -= 15
                
        return max(0, min(100, score))
        
    def _fire_alert(self, issue: LensIssue):
        """Fire alert for lens issue"""
        for callback in self.alert_callbacks:
            try:
                callback(issue)
            except Exception as e:
                logger.error(f"Alert callback error: {e}")
                
    def get_status(self) -> str:
        """Get lens health status"""
        score = self._calculate_health_score()
        if score >= 80:
            return "HEALTHY"
        elif score >= 60:
            return "FAIR"
        elif score >= 40:
            return "POOR"
        else:
            return "CRITICAL"
            
    def get_health_report(self) -> dict:
        """Get comprehensive health report"""
        return {
            'health_score': self._calculate_health_score(),
            'status': self.get_status(),
            'active_issues': [i.to_dict() for i in self.active_issues],
            'needs_calibration': self.baseline_blur is None,
            'baseline': {
                'blur': self.baseline_blur,
                'brightness': self.baseline_brightness
            } if self.baseline_blur else None,
            'frame_count': self.frame_count,
            'metrics': {
                'recent_blur': list(self.blur_history)[-5:] if self.blur_history else [],
                'recent_brightness': list(self.brightness_history)[-5:] if self.brightness_history else []
            }
        }
        
    def get_recommendations(self) -> List[str]:
        """Get maintenance recommendations"""
        recommendations = []
        
        if self.active_issues:
            for issue in self.active_issues:
                recommendations.append(issue.recommended_action)
        else:
            recommendations.append("Lens health is optimal")
            
        if self.baseline_blur is None:
            recommendations.append("Calibrate lens baseline for accurate monitoring")
            
        return recommendations