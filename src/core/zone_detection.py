"""
Zone & Perimeter Detection Module
Defines virtual zones and detects zone violations, cross-line movement, loitering
"""
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict
import logging
import json

from src.utils.headless import is_headless

logger = logging.getLogger(__name__)


@dataclass
class Zone:
    """Virtual zone definition"""
    zone_id: str
    name: str
    points: List[Tuple[int, int]]  # Polygon vertices
    zone_type: str = "restricted"  # restricted, entry, exit, danger
    color: Tuple[int, int, int] = (0, 0, 255)
    metadata: dict = field(default_factory=dict)
    
    def __post_init__(self):
        if not self.points or len(self.points) < 3:
            raise ValueError("Zone must have at least 3 points")
            
    def to_dict(self) -> dict:
        return {
            'zone_id': self.zone_id,
            'name': self.name,
            'points': self.points,
            'zone_type': self.zone_type,
            'color': self.color,
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'Zone':
        return cls(**data)


@dataclass
class Line:
    """Virtual line for cross-line detection"""
    line_id: str
    name: str
    start_point: Tuple[int, int]
    end_point: Tuple[int, int]
    direction: str = "both"  # both, inbound, outbound
    color: Tuple[int, int, int] = (255, 255, 0)
    
    def to_dict(self) -> dict:
        return {
            'line_id': self.line_id,
            'name': self.name,
            'start_point': self.start_point,
            'end_point': self.end_point,
            'direction': self.direction,
            'color': self.color
        }


class ZoneManager:
    """Manages zones and performs zone-based detection"""
    
    def __init__(self, config_path: str = "config/zones.json"):
        self.config_path = config_path
        self.zones: Dict[str, Zone] = {}
        self.lines: Dict[str, Line] = {}
        self._load_config()
        
        # Tracking data
        self.track_positions: Dict[int, List[Tuple[int, int, datetime]]] = defaultdict(list)
        self.loitering_tracks: Dict[int, datetime] = {}
        self.crossing_events: Dict[int, Dict] = {}
        self.zone_violations: Dict[str, List[dict]] = defaultdict(list)
        
    def _load_config(self):
        """Load zone configuration"""
        try:
            if hasattr(self, 'config_path') and self.config_path:
                with open(self.config_path, 'r') as f:
                    config = json.load(f)
                    
                # Load zones
                for zone_data in config.get('zones', []):
                    zone = Zone.from_dict(zone_data)
                    self.zones[zone.zone_id] = zone
                    
                # Load lines
                for line_data in config.get('lines', []):
                    line = Line(**line_data)
                    self.lines[line.line_id] = line
                    
                logger.info(f"Loaded {len(self.zones)} zones and {len(self.lines)} lines")
        except FileNotFoundError:
            logger.info("No zone config found, starting with empty zones")
        except Exception as e:
            logger.error(f"Error loading zone config: {e}")
    
    def _save_config(self):
        """Save zone configuration"""
        config = {
            'zones': [z.to_dict() for z in self.zones.values()],
            'lines': [l.to_dict() for l in self.lines.values()]
        }
        
        os.makedirs(os.path.dirname(self.config_path) or '.', exist_ok=True)
        with open(self.config_path, 'w') as f:
            json.dump(config, f, indent=2)
    
    def add_zone(self, zone: Zone):
        """Add a zone"""
        self.zones[zone.zone_id] = zone
        logger.info(f"Added zone: {zone.name}")
        
    def remove_zone(self, zone_id: str):
        """Remove a zone"""
        if zone_id in self.zones:
            del self.zones[zone_id]
            logger.info(f"Removed zone: {zone_id}")
            
    def add_line(self, line: Line):
        """Add a virtual line"""
        self.lines[line.line_id] = line
        logger.info(f"Added line: {line.name}")
        
    def _point_in_polygon(self, point: Tuple[int, int], 
                          polygon: List[Tuple[int, int]]) -> bool:
        """Check if point is inside polygon using ray casting"""
        x, y = point
        n = len(polygon)
        inside = False
        
        j = n - 1
        for i in range(n):
            xi, yi = polygon[i]
            xj, yj = polygon[j]
            
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside
            j = i
            
        return inside
    
    def _get_detection_center(self, detection: dict) -> Tuple[int, int]:
        """Get center point of detection"""
        bbox = detection['bbox']
        cx = int((bbox[0] + bbox[2]) / 2)
        cy = int((bbox[1] + bbox[3]) / 2)
        return (cx, cy)
    
    def check_zone_violations(self, detections: List[dict], 
                              timestamp: datetime = None) -> List[dict]:
        """Check for zone violations"""
        timestamp = timestamp or datetime.now()
        violations = []
        
        for detection in detections:
            if detection.get('class_name') not in ['person', 'vehicle', 'car', 'truck']:
                continue
                
            center = self._get_detection_center(detection)
            track_id = detection.get('track_id')
            
            for zone_id, zone in self.zones.items():
                if self._point_in_polygon(center, zone.points):
                    # Object in zone
                    if zone.zone_type == 'restricted':
                        violations.append({
                            'type': 'zone_violation',
                            'zone_id': zone_id,
                            'zone_name': zone.name,
                            'zone_type': zone.zone_type,
                            'detection': detection,
                            'timestamp': timestamp
                        })
                        
                    # Track for loitering
                    if track_id is not None:
                        if track_id not in self.loitering_tracks:
                            self.loitering_tracks[track_id] = timestamp
                            
                elif track_id in self.loitering_tracks:
                    # Left the zone
                    del self.loitering_tracks[track_id]
        
        return violations
    
    def check_loitering(self, detections: List[dict],
                        loitering_threshold: int = 30,
                        timestamp: datetime = None) -> List[dict]:
        """Check for loitering in restricted zones"""
        timestamp = timestamp or datetime.now()
        alerts = []
        
        for detection in detections:
            track_id = detection.get('track_id')
            if track_id is None:
                continue
                
            center = self._get_detection_center(detection)
            
            # Check if in restricted zone
            in_restricted = False
            for zone_id, zone in self.zones.items():
                if zone.zone_type == 'restricted':
                    if self._point_in_polygon(center, zone.points):
                        in_restricted = True
                        break
                        
            if in_restricted:
                if track_id not in self.loitering_tracks:
                    self.loitering_tracks[track_id] = timestamp
                else:
                    duration = (timestamp - self.loitering_tracks[track_id]).total_seconds()
                    if duration >= loitering_threshold:
                        alerts.append({
                            'type': 'loitering',
                            'track_id': track_id,
                            'duration': duration,
                            'detection': detection,
                            'timestamp': timestamp
                        })
            else:
                if track_id in self.loitering_tracks:
                    del self.loitering_tracks[track_id]
                    
        return alerts
    
    def _line_crossing(self, p1: Tuple[int, int], 
                       p2: Tuple[int, int],
                       line_start: Tuple[int, int],
                       line_end: Tuple[int, int]) -> Tuple[bool, str]:
        """Check if line segment p1-p2 crosses the detection line"""
        # Vector from line start to end
        line_vec = (line_end[0] - line_start[0], line_end[1] - line_start[1])
        # Vector from line start to p1
        p1_vec = (p1[0] - line_start[0], p1[1] - line_start[1])
        # Vector from line start to p2
        p2_vec = (p2[0] - line_start[0], p2[1] - line_start[1])
        
        # Calculate cross products
        cross1 = line_vec[0] * p1_vec[1] - line_vec[1] * p1_vec[0]
        cross2 = line_vec[0] * p2_vec[1] - line_vec[1] * p2_vec[0]
        
        # Check if crosses
        if cross1 * cross2 < 0:
            # Determine direction
            if p2[1] < p1[1]:
                return True, "inbound"  # Moving up (toward camera)
            else:
                return True, "outbound"  # Moving away
                
        return False, None
    
    def check_line_crossings(self, detections: List[dict],
                            timestamp: datetime = None) -> List[dict]:
        """Check for line crossings"""
        timestamp = timestamp or datetime.now()
        crossings = []
        
        for detection in detections:
            track_id = detection.get('track_id')
            if track_id is None:
                continue
                
            center = self._get_detection_center(detection)
            
            # Get previous position
            if track_id not in self.track_positions:
                self.track_positions[track_id] = []
                
            positions = self.track_positions[track_id]
            if positions:
                prev_center, prev_time = positions[-1]
                
                # Check each line
                for line_id, line in self.lines.items():
                    crossed, direction = self._line_crossing(
                        prev_center, center, 
                        line.start_point, line.end_point
                    )
                    
                    if crossed:
                        if line.direction == "both" or line.direction == direction:
                            crossings.append({
                                'type': 'line_crossing',
                                'line_id': line_id,
                                'line_name': line.name,
                                'direction': direction,
                                'track_id': track_id,
                                'detection': detection,
                                'timestamp': timestamp
                            })
                            
            # Update position
            positions.append((center, timestamp))
            if len(positions) > 30:  # Keep last 30 positions
                positions.pop(0)
                
        return crossings
    
    def process(self, detections: List[dict], 
               timestamp: datetime = None) -> dict:
        """Process all detections and return zone events"""
        timestamp = timestamp or datetime.now()
        
        violations = self.check_zone_violations(detections, timestamp)
        loitering = self.check_loitering(detections, timestamp=timestamp)
        crossings = self.check_line_crossings(detections, timestamp)
        
        return {
            'zone_violations': violations,
            'loitering': loitering,
            'line_crossings': crossings,
            'active_violations': len(violations),
            'loitering_count': len(loitering)
        }
    
    def draw_zones(self, frame: np.ndarray) -> np.ndarray:
        """Draw zones on frame"""
        h, w = frame.shape[:2]
        
        for zone_id, zone in self.zones.items():
            if len(zone.points) < 3:
                continue
                
            pts = np.array(zone.points, np.int32)
            pts = pts.reshape((-1, 1, 2))
            
            # Draw filled polygon with transparency
            overlay = frame.copy()
            cv2.fillPoly(overlay, [pts], zone.color)
            frame = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)
            
            # Draw outline
            cv2.polylines(frame, [pts], True, zone.color, 2)
            
            # Draw zone name
            cx = int(np.mean([p[0] for p in zone.points]))
            cy = int(np.mean([p[1] for p in zone.points]))
            cv2.putText(frame, zone.name, (cx - 30, cy),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, zone.color, 2)
            
        # Draw lines
        for line_id, line in self.lines.items():
            cv2.line(frame, line.start_point, line.end_point, line.color, 2)
            cx = (line.start_point[0] + line.end_point[0]) // 2
            cy = (line.start_point[1] + line.end_point[1]) // 2
            cv2.putText(frame, line.name, (cx - 20, cy - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, line.color, 1)
            
        return frame
    
    def create_zone_interactive(self, frame: np.ndarray, 
                                zone_name: str,
                                zone_type: str = "restricted") -> Optional[Zone]:
        """Interactive zone creation (click to add points)"""
        points = []
        
        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                points.append((x, y))
                
        cv2.namedWindow("Create Zone")
        cv2.setMouseCallback("Create Zone", mouse_callback)
        
        while True:
            temp_frame = frame.copy()
            
            # Draw existing points
            for i, pt in enumerate(points):
                cv2.circle(temp_frame, pt, 5, (0, 255, 0), -1)
                if i > 0:
                    cv2.line(temp_frame, points[i-1], pt, (0, 255, 0), 2)
                    
            # Draw lines to current point
            if len(points) > 0:
                cv2.putText(temp_frame, f"Points: {len(points)} (press ENTER to finish, ESC to cancel)",
                          (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if not is_headless():
                cv2.imshow("Create Zone", temp_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == 13:  # Enter
                    break
                elif key == 27:  # ESC
                    cv2.destroyWindow("Create Zone")
                    return None
        
        if not is_headless():
            cv2.destroyWindow("Create Zone")
        
        if len(points) >= 3:
            zone_id = f"zone_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            zone = Zone(
                zone_id=zone_id,
                name=zone_name,
                points=points,
                zone_type=zone_type
            )
            self.add_zone(zone)
            return zone
            
        return None


# Predefined zone templates
class ZoneTemplates:
    """Predefined zone configurations"""
    
    @staticmethod
    def entry_exit(width: int, height: int) -> Tuple[Zone, Zone]:
        """Create standard entry/exit zones"""
        entry = Zone(
            zone_id="entry",
            name="Entry",
            points=[(width//4, height), (width//4, height-100), 
                   (width//2, height-100), (width//2, height)],
            zone_type="entry",
            color=(0, 255, 0)
        )
        exit_zone = Zone(
            zone_id="exit",
            name="Exit",
            points=[(width//2, height), (width//2, height-100),
                   (3*width//4, height-100), (3*width//4, height)],
            zone_type="exit",
            color=(255, 255, 0)
        )
        return entry, exit_zone
    
    @staticmethod
    def restricted_perimeter(width: int, height: int, 
                            margin: int = 50) -> Zone:
        """Create perimeter restricted zone"""
        return Zone(
            zone_id="perimeter",
            name="Perimeter",
            points=[(margin, margin), (width-margin, margin),
                   (width-margin, height-margin), (margin, height-margin)],
            zone_type="restricted",
            color=(0, 0, 255)
        )


import os