from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


@dataclass
class ZoomState:
    """Tracks the current zoom state for an object"""
    track_id: int
    class_name: str
    confidence: float
    center_x: float
    center_y: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2


@dataclass
class ZoomConfig:
    min_zoom: float = 1.0
    max_zoom: float = 4.0
    default_zoom: float = 2.5
    smooth_factor: float = 0.15
    click_padding: float = 0.3  # Add padding around clicked object


class InteractiveZoom:
    """
    Interactive zoom that allows user to click on detected objects to zoom in.
    Shows object name prominently when zoomed.
    """
    
    def __init__(self, config: Optional[ZoomConfig] = None):
        self.config = config or ZoomConfig()
        
        self.is_zoomed = False
        self.current_zoom = 1.0
        self.target_zoom = 1.0
        self.zoom_center: Tuple[int, int] = (0, 0)
        self.frame_center: Tuple[int, int] = (0, 0)
        
        self.zoomed_object: Optional[ZoomState] = None
        self.zoom_history: List[ZoomState] = []
        self.max_history = 10
        
        self._clicked_point: Optional[Tuple[int, int]] = None
        self._show_label = True
        self._label_opacity = 0.0
        self._label_fade_speed = 0.05
    
    def set_frame_size(self, width: int, height: int):
        """Set the frame dimensions"""
        self.frame_center = (width // 2, height // 2)
    
    def on_mouse_click(self, event: int, x: int, y: int, flags: int, param: dict):
        """Mouse callback handler - call this from cv2.setMouseCallback"""
        if event == cv2.EVENT_LBUTTONDOWN:
            self._clicked_point = (x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.reset_zoom()
    
    def handle_click(self, x: int, y: int, detections: List[Dict]) -> Optional[ZoomState]:
        """
        Handle a click at (x, y) and find if there's a detection there.
        Returns ZoomState if a detection was clicked.
        """
        h, w = self.frame_center[1], self.frame_center[0]
        click_x, click_y = x / w, y / h  # Normalize to 0-1
        
        best_match: Optional[ZoomState] = None
        best_dist = float('inf')
        
        for det in detections:
            bbox = det.get('bbox', [])
            if len(bbox) != 4:
                continue
            
            x1, y1, x2, y2 = bbox
            # Normalize bbox
            nx1, ny1, nx2, ny2 = x1 / w, y1 / h, x2 / w, y2 / h
            
            # Check if click is inside bbox (with some margin)
            margin = 0.05
            if (nx1 - margin <= click_x <= nx2 + margin and 
                ny1 - margin <= click_y <= ny2 + margin):
                
                # Calculate center distance from click
                cx = (nx1 + nx2) / 2
                cy = (ny1 + ny2) / 2
                dist = ((click_x - cx) ** 2 + (click_y - cy) ** 2) ** 0.5
                
                if dist < best_dist:
                    best_dist = dist
                    cx_px = int((nx1 + nx2) / 2 * w)
                    cy_px = int((ny1 + ny2) / 2 * h)
                    best_match = ZoomState(
                        track_id=det.get('track_id', 0),
                        class_name=det.get('class_name', 'Unknown'),
                        confidence=det.get('confidence', 0),
                        center_x=cx_px,
                        center_y=cy_px,
                        bbox=bbox
                    )
        
        if best_match:
            self.zoom_to_object(best_match)
        
        return best_match
    
    def zoom_to_object(self, state: ZoomState):
        """Zoom to focus on a specific object"""
        self.zoomed_object = state
        self.zoom_history.append(state)
        
        # Keep history limited
        if len(self.zoom_history) > self.max_history:
            self.zoom_history.pop(0)
        
        self.zoom_center = (int(state.center_x), int(state.center_y))
        self.target_zoom = self.config.default_zoom
        self.is_zoomed = True
        self._show_label = True
        self._label_opacity = 1.0
    
    def adjust_zoom(self, delta: float):
        """Adjust zoom level by delta amount"""
        self.target_zoom = max(
            self.config.min_zoom, 
            min(self.config.max_zoom, self.target_zoom + delta)
        )
        if self.target_zoom <= 1.0:
            self.is_zoomed = False
            self.zoomed_object = None
    
    def reset_zoom(self):
        """Reset zoom to default state"""
        self.is_zoomed = False
        self.target_zoom = 1.0
        self.zoomed_object = None
    
    def apply_zoom(self, frame: np.ndarray) -> np.ndarray:
        """Apply zoom transformation to frame"""
        h, w = frame.shape[:2]
        
        # Smooth zoom transition
        self.current_zoom += (self.target_zoom - self.current_zoom) * self.config.smooth_factor
        
        if self.current_zoom <= 1.01:
            return frame
        
        # Calculate zoomed region
        zoom_w = int(w / self.current_zoom)
        zoom_h = int(h / self.current_zoom)
        
        # Center zoom on clicked point or frame center
        cx, cy = self.zoom_center if self.is_zoomed else self.frame_center
        
        # Calculate crop bounds with bounds checking
        x1 = max(0, min(cx - zoom_w // 2, w - zoom_w))
        y1 = max(0, min(cy - zoom_h // 2, h - zoom_h))
        x2 = min(w, x1 + zoom_w)
        y2 = min(h, y1 + zoom_h)
        
        # Ensure we have valid dimensions
        if x2 <= x1 or y2 <= y1:
            return frame
        
        # Crop and resize
        cropped = frame[y1:y2, x1:x2]
        if cropped.size == 0:
            return frame
            
        zoomed = cv2.resize(cropped, (w, h))
        
        return zoomed
    
    def get_zoomed_detection_areas(self) -> List[Tuple[int, int, int, int]]:
        """Get detection bboxes adjusted for zoomed frame"""
        if not self.zoomed_object:
            return []
        
        zoom = self.current_zoom
        if zoom <= 1.01:
            return []
        
        # The detection area should be highlighted in zoomed view
        return [self.zoomed_object.bbox]
    
    def should_draw_zoomed_object(self) -> bool:
        """Check if we should draw the zoomed object highlight"""
        return self.is_zoomed and self.zoomed_object is not None and self.current_zoom > 1.1


class ZoomOverlay:
    """Draws zoom-related UI elements on frames"""
    
    def __init__(self):
        self.colors = {
            'zoom_box': (0, 255, 255),      # Cyan
            'object_label_bg': (0, 0, 0),
            'object_label_text': (255, 255, 255),
            'control_hints': (200, 200, 200),
            'nav_hint': (100, 255, 100)
        }
    
    def draw_object_label(
        self, 
        frame: np.ndarray, 
        class_name: str, 
        confidence: float,
        track_id: int,
        opacity: float = 0.8
    ) -> np.ndarray:
        """Draw large object name label in center of frame"""
        h, w = frame.shape[:2]
        
        # Create semi-transparent background for label
        overlay = frame.copy()
        
        # Label dimensions
        label_height = 80
        label_width = min(400, w - 40)
        label_x = (w - label_width) // 2
        label_y = h // 2 - label_height // 2
        
        # Background with rounded corners effect
        cv2.rectangle(overlay, 
                     (label_x, label_y), 
                     (label_x + label_width, label_y + label_height),
                     (0, 0, 0), -1)
        
        # Apply overlay
        frame = cv2.addWeighted(overlay, opacity, frame, 1 - opacity, 0)
        
        # Object name (large text)
        text_scale = min(2.5, w / 300)
        text_thickness = 3 if text_scale > 1.5 else 2
        
        # Color based on confidence
        if confidence >= 0.8:
            text_color = (0, 255, 0)  # Green for high confidence
        elif confidence >= 0.5:
            text_color = (0, 255, 255)  # Yellow for medium
        else:
            text_color = (0, 165, 255)  # Orange for low
        
        # Draw main label
        cv2.putText(frame, class_name.upper(), 
                   (label_x + 20, label_y + 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 
                   text_scale, 
                   text_color, 
                   text_thickness)
        
        # Draw confidence and track ID
        info_text = f"ID: {track_id} | Confidence: {confidence:.2f}"
        small_scale = 0.6
        cv2.putText(frame, info_text,
                   (label_x + 20, label_y + 70),
                   cv2.FONT_HERSHEY_SIMPLEX,
                   small_scale,
                   (200, 200, 200),
                   1)
        
        return frame
    
    def draw_zoom_controls(
        self, 
        frame: np.ndarray, 
        zoom_factor: float,
        is_zoomed: bool
    ) -> np.ndarray:
        """Draw zoom level indicator and control hints"""
        h, w = frame.shape[:2]
        
        # Zoom level indicator (top right)
        zoom_text = f"Zoom: {zoom_factor:.1f}x"
        bg_x = w - 140
        bg_y = 10
        bg_w = 130
        bg_h = 30
        
        # Background
        overlay = frame.copy()
        cv2.rectangle(overlay, (bg_x, bg_y), (bg_x + bg_w, bg_y + bg_h), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        # Zoom text
        color = (0, 255, 255) if is_zoomed else (200, 200, 200)
        cv2.putText(frame, zoom_text, (bg_x + 10, bg_y + 22),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Control hints (bottom)
        if is_zoomed:
            hints = [
                "Left-click: Select object",
                "Right-click: Reset zoom",
                "Scroll: Adjust zoom level"
            ]
            
            y_start = h - 100
            overlay = frame.copy()
            
            for i, hint in enumerate(hints):
                y = y_start + i * 22
                cv2.rectangle(overlay, (5, y - 18), (250, y + 4), (0, 0, 0), -1)
            
            frame = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)
            
            for i, hint in enumerate(hints):
                y = y_start + i * 22
                cv2.putText(frame, hint, (10, y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.colors['control_hints'], 1)
        
        return frame
    
    def draw_zoomed_region_box(
        self, 
        frame: np.ndarray, 
        original_w: int, 
        original_h: int
    ) -> np.ndarray:
        """Draw a border indicating the zoomed region in corner view"""
        h, w = frame.shape[:2]
        
        # Corner indicators showing zoom area
        corner_size = 30
        color = self.colors['zoom_box']
        
        # Top-left corner
        cv2.line(frame, (0, 0), (corner_size, 0), color, 2)
        cv2.line(frame, (0, 0), (0, corner_size), color, 2)
        
        # Top-right corner
        cv2.line(frame, (w - corner_size, 0), (w, 0), color, 2)
        cv2.line(frame, (w, 0), (w, corner_size), color, 2)
        
        # Bottom-left corner
        cv2.line(frame, (0, h - corner_size), (0, h), color, 2)
        cv2.line(frame, (0, h), (corner_size, h), color, 2)
        
        # Bottom-right corner
        cv2.line(frame, (w - corner_size, h), (w, h), color, 2)
        cv2.line(frame, (w, h - corner_size), (w, h), color, 2)
        
        return frame
    
    def draw_minimap(
        self, 
        frame: np.ndarray, 
        zoom_center: Tuple[int, int],
        zoom_factor: float,
        window_size: Tuple[int, int] = (150, 100)
    ) -> np.ndarray:
        """Draw a minimap showing zoom position in corner"""
        h, w = frame.shape[:2]
        map_w, map_h = window_size
        
        # Position minimap in bottom-right
        map_x = w - map_w - 10
        map_y = h - map_h - 50
        
        # Create minimap background
        overlay = frame.copy()
        cv2.rectangle(overlay, (map_x, map_y), (map_x + map_w, map_y + map_h), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # Draw frame outline
        cv2.rectangle(frame, (map_x, map_y), (map_x + map_w, map_y + map_h), (100, 100, 100), 1)
        
        # Draw zoom viewport box
        if zoom_factor > 1:
            view_w = int(map_w / zoom_factor)
            view_h = int(map_h / zoom_factor)
            view_x = int(map_x + (map_w - view_w) * (zoom_center[0] / w))
            view_y = int(map_y + (map_h - view_h) * (zoom_center[1] / h))
            
            view_x = max(map_x, min(view_x, map_x + map_w - view_w))
            view_y = max(map_y, min(view_y, map_y + map_h - view_h))
            
            cv2.rectangle(frame, (view_x, view_y), 
                         (view_x + view_w, view_y + view_h), 
                         (0, 255, 255), 2)
        
        # Label
        cv2.putText(frame, "View", (map_x + 5, map_y + 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        
        return frame