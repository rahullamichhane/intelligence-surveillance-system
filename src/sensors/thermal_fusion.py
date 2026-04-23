"""
Thermal + Optical Fusion Module
Combines thermal infrared imagery with visible light camera feeds.
"""

import time
import threading
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable
from enum import Enum
import numpy as np
import cv2


class FusionMode(Enum):
    """Thermal-optical fusion modes"""
    OVERLAY = "overlay"           # Blend both images
    THERMAL_ONLY = "thermal_only" # Show thermal only
    OPTICAL_ONLY = "optical_only" # Show optical only
    SIDE_BY_SIDE = "side_by_side" # Dual view
    THERMAL_COLOR_MAP = "thermal_color" # Colorized thermal
    ALERT_HIGHLIGHT = "alert"     # Highlight hot spots


class ThermalCalibration:
    """Thermal camera calibration parameters"""
    
    def __init__(self):
        # Temperature range
        self.min_temp_celsius = 20.0
        self.max_temp_celsius = 45.0
        
        # Calibration matrix (for alignment)
        self.offset_x = 0
        self.offset_y = 0
        self.scale_x = 1.0
        self.scale_y = 1.0
        self.rotation = 0.0
        
        # Temperature to color mapping
        self.color_map = cv2.COLORMAP_JET
        
    def apply(self, points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Apply calibration transformation to points"""
        calibrated = []
        for x, y in points:
            x = (x * self.scale_x) + self.offset_x
            y = (y * self.scale_y) + self.offset_y
            # Apply rotation
            if self.rotation != 0:
                rad = np.radians(self.rotation)
                cos_r, sin_r = np.cos(rad), np.sin(rad)
                x_new = x * cos_r - y * sin_r
                y_new = x * sin_r + y * cos_r
                x, y = x_new, y_new
            calibrated.append((x, y))
        return calibrated


@dataclass
class ThermalConfig:
    """Configuration for thermal-optical fusion"""
    # Source
    thermal_source: str = ""           # Path or URL for thermal camera
    optical_source: str = ""           # Path or URL for optical camera
    
    # Fusion settings
    fusion_mode: str = "overlay"
    thermal_opacity: float = 0.5       # 0-1, thermal blend ratio
    alert_threshold: float = 37.0      # Temperature threshold for alerts (°C)
    
    # Color mapping
    color_map: str = "jet"             # jet, inferno, plasma, viridis
    min_display_temp: float = 20.0
    max_display_temp: float = 45.0
    
    # Alignment
    enable_alignment: bool = True
    alignment_offset_x: int = 0
    alignment_offset_y: int = 0
    
    # Detection
    detect_hot_spots: bool = True
    min_hot_spot_area: int = 100
    
    # Performance
    thermal_fps: int = 30
    align_frames: bool = True
    
    @classmethod
    def from_config(cls, config_path: str = "config/sensor_config.yaml"):
        """Load from config file"""
        import yaml
        from pathlib import Path
        path = Path(config_path)
        if not path.exists():
            return cls()
        with path.open("r") as f:
            config = yaml.safe_load(f) or {}
        therm = config.get("thermal_fusion", {})
        return cls(
            thermal_source=therm.get("thermal_source", ""),
            optical_source=therm.get("optical_source", ""),
            fusion_mode=therm.get("fusion_mode", "overlay"),
            thermal_opacity=therm.get("thermal_opacity", 0.5),
            alert_threshold=therm.get("alert_threshold", 37.0),
            color_map=therm.get("color_map", "jet"),
            enable_alignment=therm.get("enable_alignment", True),
            alignment_offset_x=therm.get("alignment_offset_x", 0),
            alignment_offset_y=therm.get("alignment_offset_y", 0),
            detect_hot_spots=therm.get("detect_hot_spots", True)
        )


class ThermalFusion:
    """
    Fuses thermal infrared imagery with visible light video.
    Enables detection of heat signatures and people in low-light.
    """
    
    def __init__(self, config: Optional[ThermalConfig] = None):
        self.config = config or ThermalConfig()
        
        # Camera captures
        self.thermal_cap = None
        self.optical_cap = None
        
        # Calibration
        self.calibration = ThermalCalibration()
        
        # State
        self.is_running = False
        self.current_thermal_frame = None
        self.current_optical_frame = None
        self.fused_frame = None
        
        # Hot spot tracking
        self.hot_spots: List[dict] = []
        self.last_hot_spot_time = 0
        
        # Threading
        self.capture_thread: Optional[threading.Thread] = None
        self.lock = threading.Lock()
        
        # Callbacks
        self.on_hot_spot_detected: Optional[Callable] = None
        
        # Color maps
        self.color_maps = {
            "jet": cv2.COLORMAP_JET,
            "inferno": cv2.COLORMAP_INFERNO,
            "plasma": cv2.COLORMAP_PLASMA,
            "viridis": cv2.COLORMAP_VIRIDIS,
            "magma": cv2.COLORMAP_MAGMA
        }
        
    def start(self) -> bool:
        """Start thermal-optical capture"""
        self.is_running = True
        
        # Initialize thermal camera
        if self.config.thermal_source:
            self.thermal_cap = self._init_camera(self.config.thermal_source)
            
        # Initialize optical camera  
        if self.config.optical_source:
            self.optical_cap = self._init_camera(self.config.optical_source)
            
        # Start capture thread
        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()
        
        return True
        
    def _init_camera(self, source: str):
        """Initialize camera from source"""
        if source.isdigit():
            cap = cv2.VideoCapture(int(source), cv2.CAP_AVFOUNDATION)
        else:
            cap = cv2.VideoCapture(source)
            
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FPS, self.config.thermal_fps)
            return cap
        return None
        
    def _capture_loop(self):
        """Continuous capture loop"""
        while self.is_running:
            # Capture thermal
            if self.thermal_cap and self.thermal_cap.isOpened():
                ret, frame = self.thermal_cap.read()
                if ret:
                    with self.lock:
                        self.current_thermal_frame = frame
                        
            # Capture optical
            if self.optical_cap and self.optical_cap.isOpened():
                ret, frame = self.optical_cap.read()
                if ret:
                    with self.lock:
                        self.current_optical_frame = frame
                        
            time.sleep(1.0 / self.config.thermal_fps)
            
    def stop(self):
        """Stop capture"""
        self.is_running = False
        if self.thermal_cap:
            self.thermal_cap.release()
        if self.optical_cap:
            self.optical_cap.release()
            
    def get_thermal_frame(self) -> Optional[np.ndarray]:
        """Get current thermal frame"""
        with self.lock:
            return self.current_thermal_frame.copy() if self.current_thermal_frame is not None else None
            
    def get_optical_frame(self) -> Optional[np.ndarray]:
        """Get current optical frame"""
        with self.lock:
            return self.current_optical_frame.copy() if self.current_optical_frame is not None else None
            
    def process_fusion(self, optical_frame: np.ndarray = None) -> np.ndarray:
        """
        Process thermal-optical fusion.
        Returns fused frame based on configured mode.
        """
        with self.lock:
            thermal = self.current_thermal_frame
            optical = optical_frame or self.current_optical_frame
            
        if thermal is None and optical is None:
            return np.zeros((480, 640, 3), dtype=np.uint8)
            
        # Handle missing sources
        if thermal is None:
            return optical if optical is not None else np.zeros((480, 640, 3), dtype=np.uint8)
        if optical is None:
            return self._apply_thermal_color_map(thermal)
            
        # Ensure same size
        if thermal.shape != optical.shape:
            thermal = cv2.resize(thermal, (optical.shape[1], optical.shape[0]))
            
        # Apply alignment
        if self.config.enable_alignment:
            thermal = self._apply_alignment(thermal)
            
        # Process based on mode
        if self.config.fusion_mode == "overlay":
            return self._fusion_overlay(thermal, optical)
        elif self.config.fusion_mode == "thermal_color":
            return self._apply_thermal_color_map(thermal)
        elif self.config.fusion_mode == "side_by_side":
            return self._fusion_side_by_side(thermal, optical)
        elif self.config.fusion_mode == "alert":
            return self._fusion_alert_highlight(thermal, optical)
        else:
            return optical
            
    def _apply_alignment(self, frame: np.ndarray) -> np.ndarray:
        """Apply calibration alignment"""
        # Translation
        M = np.float32([[1, 0, self.config.alignment_offset_x],
                       [0, 1, self.config.alignment_offset_y]])
        return cv2.warpAffine(frame, M, (frame.shape[1], frame.shape[0]))
        
    def _apply_thermal_color_map(self, thermal: np.ndarray) -> np.ndarray:
        """Apply false-color thermal mapping"""
        # Convert to grayscale if needed
        if len(thermal.shape) == 3:
            gray = cv2.cvtColor(thermal, cv2.COLOR_BGR2GRAY)
        else:
            gray = thermal
            
        # Normalize temperature range
        normalized = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        normalized = normalized.astype(np.uint8)
        
        # Apply color map
        cmap = self.color_maps.get(self.config.color_map, cv2.COLORMAP_JET)
        colored = cv2.applyColorMap(normalized, cmap)
        
        return colored
        
    def _fusion_overlay(self, thermal: np.ndarray, optical: np.ndarray) -> np.ndarray:
        """Blend thermal on optical"""
        # Colorize thermal
        thermal_colored = self._apply_thermal_color_map(thermal)
        
        # Blend
        alpha = self.config.thermal_opacity
        fused = cv2.addWeighted(optical, 1 - alpha, thermal_colored, alpha, 0)
        
        return fused
        
    def _fusion_side_by_side(self, thermal: np.ndarray, optical: np.ndarray) -> np.ndarray:
        """Side by side view"""
        thermal_colored = self._apply_thermal_color_map(thermal)
        
        # Resize to same height
        h = min(thermal.shape[0], optical.shape[0])
        thermal_resized = cv2.resize(thermal_colored, (int(thermal.shape[1] * h / thermal.shape[0]), h))
        optical_resized = cv2.resize(optical, (int(optical.shape[1] * h / optical.shape[0]), h))
        
        # Concatenate
        return np.hstack([optical_resized, thermal_resized])
        
    def _fusion_alert_highlight(self, thermal: np.ndarray, optical: np.ndarray) -> np.ndarray:
        """Highlight hot spots on optical"""
        # Create copy of optical
        result = optical.copy()
        
        # Detect hot spots
        hot_spots = self.detect_hot_spots(thermal)
        
        # Draw hot spots
        for spot in hot_spots:
            x, y, w, h = spot['bbox']
            # Draw rectangle
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 0, 255), 2)
            # Draw temperature
            temp_text = f"{spot.get('temperature', 'N/A')}°C"
            cv2.putText(result, temp_text, (x, y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
        # Blend thermal in background
        thermal_colored = self._apply_thermal_color_map(thermal)
        thermal_small = cv2.resize(thermal_colored, (160, 120))
        
        # Overlay in corner
        result[10:130, 10:170] = thermal_small
        
        return result
        
    def detect_hot_spots(self, thermal: np.ndarray = None) -> List[dict]:
        """Detect hot spots in thermal image"""
        if thermal is None:
            with self.lock:
                thermal = self.current_thermal_frame
                
        if thermal is None:
            return []
            
        # Convert to grayscale
        if len(thermal.shape) == 3:
            gray = cv2.cvtColor(thermal, cv2.COLOR_BGR2GRAY)
        else:
            gray = thermal
            
        # Normalize
        normalized = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        
        # Threshold for hot spots
        threshold_value = int(255 * (self.config.alert_threshold - self.config.min_display_temp) / 
                            (self.config.max_display_temp - self.config.min_display_temp))
        _, thresh = cv2.threshold(normalized, threshold_value, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        hot_spots = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area >= self.config.min_hot_spot_area:
                x, y, w, h = cv2.boundingRect(cnt)
                # Estimate temperature (simplified)
                roi = gray[y:y+h, x:x+w]
                mean_temp = roi.mean()
                temp_celsius = self.config.min_display_temp + (mean_temp / 255) * (
                    self.config.max_display_temp - self.config.min_display_temp
                )
                
                hot_spots.append({
                    'bbox': (x, y, w, h),
                    'temperature': round(temp_celsius, 1),
                    'area': area,
                    'center': (x + w//2, y + h//2)
                })
                
                # Callback
                if temp_celsius >= self.config.alert_threshold:
                    if self.on_hot_spot_detected:
                        self.on_hot_spot_detected(hot_spots[-1])
                        
        self.hot_spots = hot_spots
        return hot_spots
        
    def get_fused_frame(self) -> np.ndarray:
        """Get processed fused frame"""
        return self.process_fusion()
        
    def set_fusion_mode(self, mode: str):
        """Change fusion mode"""
        if mode in [m.value for m in FusionMode]:
            self.config.fusion_mode = mode
            
    def get_stats(self) -> Dict:
        """Get fusion statistics"""
        return {
            "has_thermal": self.current_thermal_frame is not None,
            "has_optical": self.current_optical_frame is not None,
            "hot_spots_detected": len(self.hot_spots),
            "fusion_mode": self.config.fusion_mode
        }


class MultiSensorCalibrator:
    """Calibration tool for aligning thermal and optical cameras"""
    
    def __init__(self, thermal_fusion: ThermalFusion):
        self.fusion = thermal_fusion
        self.thermal_points = []
        self.optical_points = []
        
    def add_correspondence(self, thermal_pt: Tuple, optical_pt: Tuple):
        """Add point correspondence for calibration"""
        self.thermal_points.append(thermal_pt)
        self.optical_points.append(optical_pt)
        
    def calibrate(self) -> bool:
        """Compute calibration transformation"""
        if len(self.thermal_points) < 4:
            return False
            
        # Convert to numpy
        src_pts = np.float32(self.thermal_points)
        dst_pts = np.float32(self.optical_points)
        
        # Compute similarity transform
        M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts)
        
        if M is not None:
            self.fusion.calibration.offset_x = M[0, 2]
            self.fusion.calibration.offset_y = M[1, 2]
            self.fusion.calibration.scale_x = np.sqrt(M[0, 0]**2 + M[0, 1]**2)
            self.fusion.calibration.scale_y = np.sqrt(M[1, 0]**2 + M[1, 1]**2)
            self.fusion.calibration.rotation = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
            return True
            
        return False


# =============================================================================
# ENHANCED THERMAL FUSION - Additional Methods
# =============================================================================

    def detect_people_thermal(self, thermal: np.ndarray = None) -> List[dict]:
        """Detect people using thermal signatures (warm bodies)"""
        if thermal is None:
            with self.lock:
                thermal = self.current_thermal_frame
                
        if thermal is None:
            return []
            
        # Convert to grayscale
        if len(thermal.shape) == 3:
            gray = cv2.cvtColor(thermal, cv2.COLOR_BGR2GRAY)
        else:
            gray = thermal
            
        # Normalize
        normalized = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        
        # Adaptive threshold for warm regions (body temperature ~37°C)
        body_threshold = int(255 * (37.0 - self.config.min_display_temp) / 
                          (self.config.max_display_temp - self.config.min_display_temp))
        _, thresh = cv2.threshold(normalized, body_threshold, 255, cv2.THRESH_BINARY)
        
        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area >= self.config.min_hot_spot_area:
                x, y, w, h = cv2.boundingRect(cnt)
                # Aspect ratio check for human-like shape
                aspect = h / w if w > 0 else 0
                if 1.5 <= aspect <= 5.0:  # Human-like aspect ratio
                    detections.append({
                        'bbox': [x, y, x + w, y + h],
                        'confidence': min(area / 500, 1.0),
                        'type': 'person',
                        'source': 'thermal'
                    })
                    
        return detections
        
    def fuse_with_detections(self, optical_detections: List[dict], 
                         thermal_detections: List[dict]) -> List[dict]:
        """Fuse thermal detections with optical detections"""
        fused = []
        
        # Copy optical detections
        for det in optical_detections:
            det_fused = det.copy()
            det_fused['thermal_overlap'] = False
            det_fused['source'] = 'optical'
            fused.append(det_fused)
            
        # Match thermal detections to optical
        for therm_det in thermal_detections:
            therm_bbox = therm_det.get('bbox', [])
            if not therm_bbox:
                continue
                
            # Check for overlap with optical
            matched = False
            for opt_det in optical_detections:
                opt_bbox = opt_det.get('bbox', [])
                if not opt_bbox:
                    continue
                    
                # Calculate IoU
                iou = self._calculate_iou(therm_bbox, opt_bbox)
                if iou > 0.3:  # 30% overlap threshold
                    # Mark optical detection as having thermal overlap
                    for f in fused:
                        if f.get('bbox') == opt_bbox:
                            f['thermal_overlap'] = True
                            f['thermal_confidence'] = therm_det.get('confidence', 0)
                    matched = True
                    break
                    
            if not matched:
                # Add as separate thermal detection
                therm_det['source'] = 'thermal'
                fused.append(therm_det)
                
        return fused
        
    def _calculate_iou(self, bbox1: List, bbox2: List) -> float:
        """Calculate IoU between two bounding boxes"""
        # bbox format: [x1, y1, x2, y2]
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2
        
        # Intersection
        inter_xmin = max(x1_min, x2_min)
        inter_ymin = max(y1_min, y2_min)
        inter_xmax = min(x1_max, x2_max)
        inter_ymax = min(y1_max, y2_max)
        
        if inter_xmax <= inter_xmin or inter_ymax <= inter_ymin:
            return 0.0
            
        inter_area = (inter_xmax - inter_xmin) * (inter_ymax - inter_ymin)
        
        # Union
        area1 = (x1_max - x1_min) * (y1_max - y1_min)
        area2 = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = area1 + area2 - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
        
    def draw_thermal_overlay(self, frame: np.ndarray, 
                          detections: List[dict] = None) -> np.ndarray:
        """Draw thermal detection overlay on frame"""
        result = frame.copy()
        
        # Get thermal frame
        with self.lock:
            thermal = self.current_thermal_frame
            
        if thermal is None:
            return result
            
        # Apply color map
        thermal_colored = self._apply_thermal_color_map(thermal)
        
        # Small overlay in corner
        h, w = frame.shape[:2]
        thermal_resized = cv2.resize(thermal_colored, (w // 4, h // 4))
        
        # Overlay in bottom-right corner
        y1 = h - h // 4 - 10
        y2 = h - 10
        x1 = w - w // 4 - 10
        x2 = w - 10
        
        # Blend thermal overlay
        roi = result[y1:y2, x1:x2]
        blended = cv2.addWeighted(roi, 0.6, thermal_resized, 0.4, 0)
        result[y1:y2, x1:x2] = blended
        
        # Draw border
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(result, "THERMAL", (x1 + 5, y1 + 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        
        # Draw detections if provided
        if detections:
            for det in detections:
                bbox = det.get('bbox', [])
                if len(bbox) == 4:
                    # Color by source
                    color = (0, 255, 0) if det.get('source') == 'optical' else (0, 0, 255)
                    cv2.rectangle(result, (bbox[0], bbox[1]), 
                                 (bbox[2], bbox[3]), color, 2)
                    
        return result


def create_thermal_fusion(config: ThermalConfig = None) -> ThermalFusion:
    """Factory function to create ThermalFusion instance"""
    return ThermalFusion(config)


__all__ = [
    'FusionMode',
    'ThermalCalibration',
    'ThermalConfig',
    'ThermalFusion',
    'MultiSensorCalibrator',
    'create_thermal_fusion'
]