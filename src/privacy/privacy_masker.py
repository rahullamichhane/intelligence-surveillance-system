"""
Privacy-Preserving Surveillance Module
Dynamic privacy masking for faces and sensitive areas.
"""

import time
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable
from enum import Enum
import numpy as np
import cv2

from src.utils.headless import is_headless


class MaskType(Enum):
    """Types of privacy masks"""
    BLUR = "blur"                  # Gaussian blur
    PIXELATE = "pixelate"          # Pixelation
    SOLID = "solid"                # Solid color block
    MASK = "mask"                  # Black mask
    FILL = "fill"                  # Fill with pattern
    SMART = "smart"                # Smart detection-based


@dataclass
class PrivacyConfig:
    """Configuration for privacy features"""
    # Mask settings
    mask_faces: bool = True
    mask_type: str = "blur"        # blur, pixelate, solid, mask, smart
    blur_kernel_size: int = 31     # Kernel size for blur (odd number)
    pixelation_scale: int = 15     # Pixelation factor (higher = more pixelated)
    
    # Face-specific
    face_mask_enabled: bool = True
    face_blur_strength: int = 31
    
    # Body masking
    mask_full_body: bool = False   # Mask entire person
    mask_upper_body: bool = False  # Mask torso up
    
    # Selective masking
    mask_unknown_faces: bool = True
    mask_known_faces: bool = False
    mask_in_restricted_zones: bool = True
    
    # Dynamic masking
    enable_dynamic_masking: bool = True
    mask_after_seconds: int = 30   # Start masking after N seconds
    unmask_on_alert: bool = True   # Temporarily unmask for alerts
    
    # Sensitive areas
    protected_zones: List[List[Tuple[int, int]]] = field(default_factory=list)
    
    # Performance
    use_gpu: bool = False
    batch_process: bool = True
    
    @classmethod
    def from_config(cls, config_path: str = "config/privacy_config.yaml"):
        """Load from config file"""
        import yaml
        from pathlib import Path
        
        path = Path(config_path)
        if not path.exists():
            return cls()
        
        with path.open("r") as f:
            config = yaml.safe_load(f) or {}
        
        privacy = config.get("privacy_masking", {})
        return cls(
            mask_faces=privacy.get("mask_faces", True),
            mask_type=privacy.get("mask_type", "blur"),
            blur_kernel_size=privacy.get("blur_kernel_size", 31),
            pixelation_scale=privacy.get("pixelation_scale", 15),
            face_mask_enabled=privacy.get("face_mask_enabled", True),
            face_blur_strength=privacy.get("face_blur_strength", 31),
            mask_full_body=privacy.get("mask_full_body", False),
            mask_upper_body=privacy.get("mask_upper_body", False),
            mask_unknown_faces=privacy.get("mask_unknown_faces", True),
            mask_known_faces=privacy.get("mask_known_faces", False),
            mask_in_restricted_zones=privacy.get("mask_in_restricted_zones", True),
            enable_dynamic_masking=privacy.get("enable_dynamic_masking", True),
            mask_after_seconds=privacy.get("mask_after_seconds", 30),
            unmask_on_alert=privacy.get("unmask_on_alert", True)
        )


class PrivacyMasker:
    """
    Applies privacy masks to detected faces and sensitive areas.
    Supports multiple masking strategies.
    """
    
    def __init__(self, config: Optional[PrivacyConfig] = None):
        self.config = config or PrivacyConfig()
        
        # State
        self.face_track_times: Dict[int, float] = {}  # track_id -> first_seen_time
        self.unmasked_tracks: set = set()  # Tracks currently unmasked
        self.temporarily_unmask_until: float = 0
        
        # Callbacks
        self.on_mask_applied: Optional[Callable] = None
        
    def mask_frame(self, frame: np.ndarray, detections: List[dict],
                   face_detections: List[dict] = None) -> np.ndarray:
        """
        Apply privacy masks to frame.
        Returns masked frame.
        """
        masked_frame = frame.copy()
        current_time = time.time()
        
        # Check for temporary unmask (for alerts)
        is_unmasked = current_time < self.temporarily_unmask_until
        
        if is_unmasked:
            return masked_frame
        
        # Apply face masks
        if self.config.face_mask_enabled:
            masked_frame = self._mask_faces(
                masked_frame, detections, face_detections, current_time
            )
            
        # Apply body masks
        if self.config.mask_full_body or self.config.mask_upper_body:
            masked_frame = self._mask_bodies(masked_frame, detections)
            
        # Apply protected zone masks
        if self.config.protected_zones:
            masked_frame = self._mask_protected_zones(masked_frame)
            
        return masked_frame
    
    def _mask_faces(self, frame: np.ndarray, detections: List[dict],
                    face_detections: List[dict], current_time: float) -> np.ndarray:
        """Apply masks to faces"""
        
        # Use face detections if available
        all_faces = []
        
        if face_detections:
            for face in face_detections:
                bbox = face.get('bbox', [])
                if len(bbox) == 4:
                    track_id = face.get('track_id', -1)
                    is_known = face.get('is_known', False)
                    all_faces.append({
                        'bbox': bbox,
                        'track_id': track_id,
                        'is_known': is_known,
                        'type': 'face'
                    })
        
        # Also check person detections for face regions
        for det in detections:
            if det.get('class', '').lower() not in ['person', 'man', 'woman']:
                continue
                
            # Estimate face region from body bbox
            bbox = det.get('bbox', [])
            if len(bbox) == 4:
                x1, y1, x2, y2 = bbox
                face_h = (y2 - y1) * 0.25
                face_bbox = [x1, y1, x2, y1 + face_h]
                
                all_faces.append({
                    'bbox': face_bbox,
                    'track_id': det.get('track_id', -1),
                    'is_known': det.get('is_known', False),
                    'type': 'estimated'
                })
        
        # Apply mask to each face
        for face in all_faces:
            bbox = face['bbox']
            track_id = face['track_id']
            is_known = face['is_known']
            
            # Determine if should mask
            should_mask = self._should_mask(track_id, is_known, current_time)
            
            if should_mask:
                frame = self._apply_mask(frame, bbox, face['type'])
                
        return frame
    
    def _should_mask(self, track_id: int, is_known: bool, current_time: float) -> bool:
        """Determine if a track should be masked"""
        
        # Check known vs unknown
        if is_known and not self.config.mask_known_faces:
            return False
        if not is_known and not self.config.mask_unknown_faces:
            return False
            
        # Dynamic masking - track time
        if self.config.enable_dynamic_masking:
            if track_id not in self.face_track_times:
                self.face_track_times[track_id] = current_time
                return False  # Don't mask initially
                
            track_duration = current_time - self.face_track_times[track_id]
            
            if track_duration < self.config.mask_after_seconds:
                return False  # Not enough time passed
                
        return True
    
    def _mask_bodies(self, frame: np.ndarray, detections: List[dict]) -> np.ndarray:
        """Apply masks to bodies"""
        
        for det in detections:
            if det.get('class', '').lower() not in ['person', 'man', 'woman']:
                continue
                
            bbox = det.get('bbox', [])
            if len(bbox) != 4:
                continue
                
            x1, y1, x2, y2 = map(int, bbox)
            
            if self.config.mask_full_body:
                # Mask entire body
                frame = self._apply_mask(frame, bbox, 'body')
                
            elif self.config.mask_upper_body:
                # Mask upper body only (torso)
                h = y2 - y1
                upper_body = [x1, y1, x2, y1 + int(h * 0.6)]
                frame = self._apply_mask(frame, upper_body, 'body')
                
        return frame
    
    def _mask_protected_zones(self, frame: np.ndarray) -> np.ndarray:
        """Apply masks to protected zones"""
        
        for zone_points in self.config.protected_zones:
            if len(zone_points) >= 3:
                pts = np.array(zone_points, np.int32)
                pts = pts.reshape((-1, 1, 2))
                
                # Create mask
                mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                cv2.fillPoly(mask, [pts], 255)
                
                # Apply blur only to protected area
                roi = cv2.bitwise_and(frame, frame, mask=mask)
                blurred = cv2.GaussianBlur(roi, (31, 31), 0)
                frame = np.where(mask[:, :, np.newaxis] == 255, blurred, frame)
                
        return frame
    
    def _apply_mask(self, frame: np.ndarray, bbox: List[float], 
                   region_type: str = 'face') -> np.ndarray:
        """Apply the configured mask type"""
        
        x1, y1, x2, y2 = map(int, bbox)
        
        # Ensure valid coordinates
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        if x2 <= x1 or y2 <= y1:
            return frame
            
        roi = frame[y1:y2, x1:x2]
        
        mask_type = self.config.mask_type
        
        if mask_type == "blur":
            kernel = self.config.blur_kernel_size
            if kernel % 2 == 0:
                kernel += 1
            blurred = cv2.GaussianBlur(roi, (kernel, kernel), 0)
            frame[y1:y2, x1:x2] = blurred
            
        elif mask_type == "pixelate":
            scaled = cv2.resize(roi, (self.config.pixelation_scale, self.config.pixelation_scale))
            pixelated = cv2.resize(scaled, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
            frame[y1:y2, x1:x2] = pixelated
            
        elif mask_type == "solid":
            frame[y1:y2, x1:x2] = 0
            
        elif mask_type == "mask":
            frame[y1:y2, x1:x2] = (128, 128, 128)  # Gray mask
            
        elif mask_type == "smart":
            # Smart: use different mask based on region
            if region_type == 'face':
                kernel = self.config.face_blur_strength
                if kernel % 2 == 0:
                    kernel += 1
                blurred = cv2.GaussianBlur(roi, (kernel, kernel), 0)
                frame[y1:y2, x1:x2] = blurred
            else:
                scaled = cv2.resize(roi, (10, 10))
                pixelated = cv2.resize(scaled, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
                frame[y1:y2, x1:x2] = pixelated
                
        return frame
    
    def temporarily_unmask(self, duration_seconds: float = 5.0):
        """Temporarily unmask for alert visualization"""
        if self.config.unmask_on_alert:
            self.temporarily_unmask_until = time.time() + duration_seconds
            
    def add_protected_zone(self, points: List[Tuple[int, int]]):
        """Add a protected zone (polygon points)"""
        self.config.protected_zones.append(points)
        
    def clear_protected_zones(self):
        """Clear all protected zones"""
        self.config.protected_zones.clear()
        
    def reset_tracking(self):
        """Reset face tracking times"""
        self.face_track_times.clear()
        self.unmasked_tracks.clear()
        
    def get_stats(self) -> Dict:
        """Get privacy masking statistics"""
        return {
            "tracked_faces": len(self.face_track_times),
            "currently_masked": sum(1 for t, ts in self.face_track_times.items() 
                                   if time.time() - ts > self.config.mask_after_seconds),
            "protected_zones": len(self.config.protected_zones)
        }


class RegionSelector:
    """
    Interactive region selector for defining protected areas.
    """
    
    def __init__(self):
        self.points: List[Tuple[int, int]] = []
        self.selecting = False
        
    def mouse_callback(self, event, x, y, flags, param):
        """Mouse callback for region selection"""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.points.clear()
            
    def select_region(self, frame: np.ndarray, window_name: str = "Select Protected Zone") -> List[Tuple[int, int]]:
        """Interactive region selection"""
        self.points = []
        self.selecting = True
        
        cv2.namedWindow(window_name)
        cv2.setMouseCallback(window_name, self.mouse_callback)
        
        while self.selecting:
            display = frame.copy()
            
            # Draw points
            for i, (x, y) in enumerate(self.points):
                cv2.circle(display, (x, y), 5, (0, 255, 0), -1)
                cv2.putText(display, str(i+1), (x+5, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
            # Draw lines
            if len(self.points) > 1:
                cv2.polylines(display, [np.array(self.points)], False, (0, 255, 0), 2)
                
            # Draw polygon
            if len(self.points) >= 3:
                cv2.fillPoly(display, [np.array(self.points)], (0, 255, 0))
                
            cv2.putText(display, "Left-click: add point | Right-click: reset | ESC: done", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            if not is_headless():
                cv2.imshow(window_name, display)
                key = cv2.waitKey(10) & 0xFF
                if key == 27:  # ESC
                    self.selecting = False
                    
        if not is_headless():
            cv2.destroyWindow(window_name)
        return self.points