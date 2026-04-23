# src/utils/visualization.py
import cv2
import numpy as np
from typing import Dict, Iterable, List, Optional, Sequence, Set

class Visualizer:
    def __init__(self):
        self.colors = {
            'person': (0, 255, 0),     # Green
            'car': (255, 0, 0),        # Blue
            'bicycle': (0, 255, 255),  # Yellow
        }
        self.alert_bg_color = (0, 0, 0)
        self.alert_text_color = (0, 255, 255)
        self.health_colors = {
            'good': (0, 200, 0),
            'fair': (0, 200, 255),
            'poor': (0, 165, 255),
            'critical': (0, 0, 255)
        }
        # Import interactive zoom overlay
        try:
            from src.models.interactive_zoom import ZoomOverlay
            self.zoom_overlay = ZoomOverlay()
        except ImportError:
            self.zoom_overlay = None
    
    def draw_detections(self, frame, detections, critical_classes: Optional[Iterable[str]] = None):
        """Draw bounding boxes on frame"""
        critical_lookup: Set[str] = set()
        if critical_classes:
            critical_lookup = {str(cls).lower() for cls in critical_classes}

        for det in detections:
            x1, y1, x2, y2 = map(int, det['bbox'])
            label = f"{det['class_name']}: {det['confidence']:.2f}"
            posture = det.get("posture", {}).get("label")
            if posture and posture != "standing":
                label += f" [{posture[:4]}]"
            cls_lower = det['class_name'].lower()
            
            # Get color for class
            color = self.colors.get(det['class_name'], (255, 255, 255))
            thickness = 2
            if critical_lookup and cls_lower in critical_lookup:
                color = (0, 0, 255)  # Red for weapons
                thickness = 3
            
            # Draw rectangle
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Draw label background
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(frame, (x1, y1-text_size[1]-10), (x1+text_size[0], y1), color, -1)
            
            # Draw label
            cv2.putText(frame, label, (x1, y1-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        return frame
    
    def draw_fps(self, frame, fps):
        """Draw FPS counter"""
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        return frame

    def draw_detection_summary(self, frame, counts, callouts, critical_hits: Optional[Sequence[str]] = None, zoom_factor: Optional[float] = None):
        """Show a compact summary of what the system currently sees."""
        if not counts:
            return frame

        if hasattr(counts, "most_common"):
            top_counts = counts.most_common(4)
        else:
            items = list(counts.items())
            top_counts = items[:4]
        summary = ", ".join(f"{cls}:{cnt}" for cls, cnt in top_counts)
        cv2.putText(frame, f"Detected -> {summary}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if callouts:
            unique_callouts = []
            for name in callouts:
                if name not in unique_callouts:
                    unique_callouts.append(name)
            callout_text = f"New: {', '.join(unique_callouts)}"
            cv2.putText(frame, callout_text, (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

        if critical_hits:
            alert_text = f"WEAPON ALERT: {', '.join(sorted(set(critical_hits)))}"
            cv2.putText(frame, alert_text, (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)

        if zoom_factor and zoom_factor > 1.01:
            cv2.putText(frame, f"Zoom {zoom_factor:.2f}x", (10, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)

        return frame

    def draw_hazard_status(self, frame, hazards: Optional[Dict] = None):
        """Show special warnings such as fire detection."""
        if not hazards:
            return frame

        next_y = 150
        if hazards.get("fire_present"):
            ratio = hazards.get("fire_area_ratio", 0.0)
            cv2.putText(frame, f"FIRE DETECTED ({ratio:.1%})", (10, next_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
            next_y += 30

        return frame

    def draw_nearby_objects(self, frame, nearby_objects: Optional[List[Dict]] = None):
        """List the objects with the largest apparent area (closest to camera)."""
        if not nearby_objects:
            return frame

        h, w, _ = frame.shape
        x = max(10, w - 260)
        y = 60
        cv2.putText(frame, "Nearby:", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 255, 200), 2)
        y_offset = 30

        for entry in nearby_objects[:5]:
            label = entry.get("class_name", "object")
            score = entry.get("score", 0.0)
            proximity = int(max(1.0, score) ** 0.5)
            text = f"- {label} (size {proximity})"
            cv2.putText(frame, text, (x, y + y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y_offset += 25

        return frame

    def draw_anomalies(self, frame, anomalies):
        """Render anomaly banners near the bottom of the frame."""
        if not anomalies:
            return frame

        h, w, _ = frame.shape
        max_rows = 3
        overlay = frame.copy()
        for idx, anomaly in enumerate(anomalies[:max_rows]):
            text = f"ALERT: {anomaly['message']}"
            y = h - 20 * (max_rows - idx)
            cv2.rectangle(overlay, (0, y - 18), (w, y + 4), self.alert_bg_color, -1)
            cv2.putText(overlay, text, (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.alert_text_color, 2)

        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        return frame
    
    def draw_system_health(self, frame, health_data: Dict) -> np.ndarray:
        """Draw system health status overlay"""
        if not health_data:
            return frame
            
        h, w = frame.shape[:2]
        x = w - 180
        y = 60
        
        # Background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x - 10, 10), (w - 10, 130), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # Title
        cv2.putText(frame, "SYSTEM HEALTH", (x, y),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 25
        
        # Health score
        score = health_data.get('health_score', 0)
        status = health_data.get('status', 'UNKNOWN')
        
        if status == 'GOOD':
            color = self.health_colors['good']
        elif status == 'FAIR':
            color = self.health_colors['fair']
        elif status == 'POOR':
            color = self.health_colors['poor']
        else:
            color = self.health_colors['critical']
            
        cv2.putText(frame, f"Score: {score:.0f}/100", (x, y),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        y += 20
        
        # CPU/Memory
        metrics = health_data.get('current_metrics', {})
        if metrics:
            cpu = metrics.get('cpu_usage', 0)
            mem = metrics.get('memory_usage', 0)
            cv2.putText(frame, f"CPU: {cpu:.0f}%", (x, y),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            y += 18
            cv2.putText(frame, f"Mem: {mem:.0f}%", (x, y),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            y += 18
            
        # FPS
        fps = metrics.get('fps', 0)
        cv2.putText(frame, f"FPS: {fps:.1f}", (x, y),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        return frame
        
    def draw_lens_health(self, frame, lens_data: Dict) -> np.ndarray:
        """Draw lens integrity status overlay"""
        if not lens_data:
            return frame
            
        h, w = frame.shape[:2]
        x = 10
        y = h - 140
        
        # Background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + 160, h - 10), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # Title
        cv2.putText(frame, "LENS HEALTH", (x + 5, y + 20),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 30
        
        # Health score
        score = lens_data.get('health_score', 100)
        status = lens_data.get('status', 'HEALTHY')
        
        if status == 'HEALTHY':
            color = self.health_colors['good']
        elif status == 'FAIR':
            color = self.health_colors['fair']
        elif status == 'POOR':
            color = self.health_colors['poor']
        else:
            color = self.health_colors['critical']
            
        cv2.putText(frame, f"Score: {score:.0f}/100", (x + 5, y + 20),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        y += 25
        
        # Active issues
        issues = lens_data.get('issues', [])
        if issues:
            cv2.putText(frame, f"Issues: {len(issues)}", (x + 5, y + 20),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            y += 20
            for issue in issues[:2]:
                text = f"- {issue.issue_type[:8]}"
                cv2.putText(frame, text, (x + 5, y + 20),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
                y += 16
        else:
            cv2.putText(frame, "Optimal", (x + 5, y + 20),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
        return frame
        
    def draw_failure_prediction(self, frame, prediction_data: Dict) -> np.ndarray:
        """Draw failure prediction status"""
        if not prediction_data:
            return frame
            
        h, w = frame.shape[:2]
        x = w - 180
        y = 200
        
        # Background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x - 10, y - 10), (w - 10, y + 100), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # Title
        cv2.putText(frame, "RISK PREDICTION", (x, y),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 25
        
        # Risk score
        risk = prediction_data.get('risk_score', 0)
        status = prediction_data.get('status', 'NORMAL')
        
        if status == 'NORMAL':
            color = self.health_colors['good']
        elif status == 'ELEVATED':
            color = self.health_colors['fair']
        elif status == 'WARNING':
            color = self.health_colors['poor']
        else:
            color = self.health_colors['critical']
            
        cv2.putText(frame, f"Risk: {risk:.0f}/100", (x, y),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        y += 20
        
        # Active predictions
        predictions = prediction_data.get('active_predictions', [])
        if predictions:
            cv2.putText(frame, f"Warnings: {len(predictions)}", (x, y),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        
        return frame
    
    def draw_crowd_status(self, frame: np.ndarray, crowd_data: dict) -> np.ndarray:
        """Draw crowd analytics status"""
        if not crowd_data:
            return frame
            
        h, w = frame.shape[:2]
        x = w - 180
        y = 140
        
        # Background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x - 10, y - 10), (w - 10, y + 90), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # Title
        cv2.putText(frame, "CROWD", (x, y),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 25
        
        # Density
        density = crowd_data.get('density', {})
        if density:
            total = density.get('total_people', 0)
            max_d = density.get('max_density', 0)
            
            status = crowd_data.get('status', 'normal')
            if status == 'warning':
                color = (0, 0, 255)
            elif status == 'elevated':
                color = (0, 165, 255)
            else:
                color = (0, 200, 0)
                
            cv2.putText(frame, f"People: {total}", (x, y),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            y += 20
            cv2.putText(frame, f"Density: {max_d:.2f}", (x, y),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            
        return frame
    
    def draw_vehicle_status(self, frame: np.ndarray, vehicle_data: dict) -> np.ndarray:
        """Draw vehicle intelligence status"""
        if not vehicle_data:
            return frame
            
        h, w = frame.shape[:2]
        x = w - 200
        y = 10
        
        # Background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x - 10, y - 10), (w - 10, y + 110), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # Title
        cv2.putText(frame, "VEHICLE", (x, y),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 25
        
        # Vehicle count
        vehicles = vehicle_data.get('vehicles', [])
        v_count = len(vehicles)
        
        status = vehicle_data.get('status', 'normal')
        if status == 'high_traffic':
            color = (0, 0, 255)
        elif status == 'active':
            color = (0, 200, 0)
        else:
            color = (150, 150, 150)
            
        cv2.putText(frame, f"Vehicles: {v_count}", (x, y),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        y += 22
        
        # Plates
        plates = vehicle_data.get('plates', [])
        if plates:
            cv2.putText(frame, f"Plates: {len(plates)}", (x, y),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            y += 18
            
        # Re-ID matches
        reid = vehicle_data.get('reid_matches', [])
        if reid:
            cv2.putText(frame, f"Re-ID: {len(reid)}", (x, y),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 1)
            y += 18
            
        # Damage
        damage = vehicle_data.get('damage', [])
        if damage:
            cv2.putText(frame, f"Damage: {len(damage)}", (x, y),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            
        return frame
    
    def draw_anomaly_status(self, frame: np.ndarray, anomaly_data: dict) -> np.ndarray:
        """Draw anomaly detection status"""
        if not anomaly_data:
            return frame
            
        h, w = frame.shape[:2]
        x = 10
        y = 10
        
        # Background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x - 5, y - 5), (x + 180, y + 80), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # Title
        is_anomaly = anomaly_data.get('is_anomaly', False)
        
        if is_anomaly:
            cv2.putText(frame, "ANOMALY", (x, y),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            y += 25
            
            # Anomaly count
            anomalies = anomaly_data.get('anomalies', [])
            cv2.putText(frame, f"Detected: {len(anomalies)}", (x, y),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            y += 20
            
            # Types
            types = anomaly_data.get('anomaly_types', [])
            if types:
                type_str = ', '.join(set(types))[:25]
                cv2.putText(frame, f"Types: {type_str}", (x, y),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        else:
            cv2.putText(frame, "ANOMALY", (x, y),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)
            y += 25
            cv2.putText(frame, "Normal", (x, y),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)
            
        return frame
    
    def draw_recognition_status(self, frame: np.ndarray, rec_data: dict) -> np.ndarray:
        """Draw enhanced recognition status"""
        if not rec_data:
            return frame
            
        h, w = frame.shape[:2]
        x = w - 180
        y = 230
        
        # Background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x - 10, y - 10), (w - 10, y + 70), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # Title
        cv2.putText(frame, "RECOGNITION", (x, y),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 25
        
        # Config status
        config = rec_data.get('config', {})
        
        if config.get('enable_fewshot'):
            cv2.putText(frame, "Few-shot: ON", (x, y),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 0), 1)
            y += 18
            
        if config.get('enable_oneshot'):
            cv2.putText(frame, "One-shot: ON", (x, y),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 0), 1)
            y += 18
            
        if config.get('enable_openset'):
            cv2.putText(frame, "Open-set: ON", (x, y),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 0), 1)
            y += 18
            
        if config.get('enable_continual'):
            cv2.putText(frame, "Continual: ON", (x, y),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 0), 1)
            
        return frame
    
    def draw_interactive_zoom(
        self, 
        frame: np.ndarray, 
        is_zoomed: bool,
        zoom_factor: float,
        zoom_center: tuple,
        zoomed_object: Optional[dict] = None
    ) -> np.ndarray:
        """Draw interactive zoom UI elements"""
        if self.zoom_overlay is None:
            return frame
        
        h, w = frame.shape[:2]
        
        # Draw corner indicators
        frame = self.zoom_overlay.draw_zoomed_region_box(frame, w, h)
        
        # Draw zoom controls
        frame = self.zoom_overlay.draw_zoom_controls(frame, zoom_factor, is_zoomed)
        
        # Draw minimap if zoomed
        if is_zoomed:
            frame = self.zoom_overlay.draw_minimap(frame, zoom_center, zoom_factor)
        
        # Draw large object label if zoomed
        if is_zoomed and zoomed_object:
            frame = self.zoom_overlay.draw_object_label(
                frame,
                class_name=zoomed_object.get('class_name', 'Unknown'),
                confidence=zoomed_object.get('confidence', 0),
                track_id=zoomed_object.get('track_id', 0),
                opacity=0.85
            )
        
        return frame