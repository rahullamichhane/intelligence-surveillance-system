"""
Behavioral & Intent Analysis Module
Detects aggression, stalking, and enhanced anomalies using pose estimation and tracking.
"""

import math
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml
from pathlib import Path


class BehavioralAnalyzer:
    """Analyzes human behavior for aggression, stalking, and anomalies."""

    def __init__(self, config_path: str = "config/detection_config.yaml"):
        self.config_path = Path(config_path)
        self._load_config()
        
        # Tracking state
        self.person_positions: Dict[int, deque] = defaultdict(lambda: deque(maxlen=30))
        self.person_velocities: Dict[int, deque] = defaultdict(lambda: deque(maxlen=10))
        self.person_poses: Dict[int, List] = {}
        self.person_interactions: Dict[Tuple[int, int], deque] = defaultdict(lambda: deque(maxlen=60))
        self.stalking_tracks: Dict[int, Dict] = {}
        self.last_alert_time: Dict[str, float] = {}
        
        # Abandoned objects tracking
        self.static_objects: Dict[int, Dict] = {}
        self.object_id_counter = 0
        
    def _load_config(self) -> None:
        config = {}
        if self.config_path.exists():
            with self.config_path.open("r", encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}
        
        # Aggression settings
        agg_cfg = config.get("aggression_detection", {}) or {}
        self.aggression_enabled = agg_cfg.get("enabled", True)
        self.aggression_threshold = agg_cfg.get("threshold", 0.7)
        self.aggression_cooldown = agg_cfg.get("cooldown_seconds", 5.0)
        
        # Stalking settings
        stalk_cfg = config.get("stalking_detection", {}) or {}
        self.stalking_enabled = stalk_cfg.get("enabled", True)
        self.stalking_min_duration = stalk_cfg.get("min_duration_seconds", 15)
        self.stalking_min_proximity = stalk_cfg.get("min_proximity_px", 100)
        self.stalking_cooldown = stalk_cfg.get("cooldown_seconds", 10.0)
        
        # Anomaly settings
        anon_cfg = config.get("enhanced_anomaly", {}) or {}
        self.anomaly_enabled = anon_cfg.get("enabled", True)
        self.run_speed_threshold = anon_cfg.get("run_speed_px_per_sec", 150)
        self.fall_threshold = anon_cfg.get("fall_velocity_px_per_sec", 200)
        
        # Abandoned object settings
        ab_cfg = config.get("abandoned_object", {}) or {}
        self.abandoned_enabled = ab_cfg.get("enabled", True)
        self.abandoned_threshold = ab_cfg.get("threshold_seconds", 30)
        
    def _can_alert(self, key: str, cooldown: float) -> bool:
        """Check if enough time has passed since last alert."""
        now = time.time()
        last = self.last_alert_time.get(key, 0)
        if now - last < cooldown:
            return False
        self.last_alert_time[key] = now
        return True
    
    def _get_bbox_center(self, bbox: List[float]) -> Tuple[float, float]:
        """Get center of bounding box."""
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    
    def _get_bbox_area(self, bbox: List[float]) -> float:
        """Get area of bounding box."""
        x1, y1, x2, y2 = bbox
        return abs(x2 - x1) * abs(y2 - y1)
    
    def _calculate_velocity(self, track_id: int, current_pos: Tuple[float, float], 
                           timestamp: float) -> float:
        """Calculate velocity in pixels per second."""
        positions = self.person_positions[track_id]
        if len(positions) < 2:
            return 0
        
        prev_pos, prev_ts = positions[-1]
        dt = timestamp - prev_ts
        if dt <= 0:
            return 0
            
        distance = math.sqrt(
            (current_pos[0] - prev_pos[0]) ** 2 + 
            (current_pos[1] - prev_pos[1]) ** 2
        )
        velocity = distance / dt
        
        self.person_velocities[track_id].append((velocity, timestamp))
        return velocity
    
    def _calculate_acceleration(self, track_id: int) -> float:
        """Calculate acceleration in pixels per second squared."""
        velocities = self.person_velocities[track_id]
        if len(velocities) < 2:
            return 0
        
        v2, t2 = velocities[-1]
        v1, t1 = velocities[-2]
        dt = t2 - t1
        if dt <= 0:
            return 0
        
        return abs(v2 - v1) / dt
    
    def _analyze_pose_aggression(self, pose: List, bbox: List[float]) -> float:
        """
        Analyze pose for aggressive indicators.
        Returns aggression score 0-1.
        """
        if not pose or len(pose) < 17:
            return 0
        
        score = 0
        keypoints = pose  # 17 keypoints
        
        # Check arm positions (raised arms = potential aggression)
        # Keypoints: 5=left_shoulder, 6=right_shoulder, 7=left_elbow, 8=right_elbow, 
        # 9=left_wrist, 10=right_wrist
        try:
            # Arms raised above shoulders
            left_wrist_y = keypoints[9][1] if len(keypoints) > 9 else 0
            right_wrist_y = keypoints[10][1] if len(keypoints) > 10 else 0
            left_shoulder_y = keypoints[5][1] if len(keypoints) > 5 else 0
            right_shoulder_y = keypoints[6][1] if len(keypoints) > 6 else 0
            
            if left_wrist_y > 0 and left_shoulder_y > 0 and left_wrist_y < left_shoulder_y:
                score += 0.3
            if right_wrist_y > 0 and right_shoulder_y > 0 and right_wrist_y < right_shoulder_y:
                score += 0.3
                
            # Wide stance (legs apart)
            left_hip = keypoints[11][0] if len(keypoints) > 11 else 0
            right_hip = keypoints[14][0] if len(keypoints) > 14 else 0
            hip_width = abs(right_hip - left_hip)
            bbox_width = bbox[2] - bbox[0]
            if bbox_width > 0 and hip_width / bbox_width > 0.8:
                score += 0.2
                
            # Leaning forward (aggressive posture)
            nose_y = keypoints[0][1] if len(keypoints) > 0 else 0
            hip_avg_y = (keypoints[11][1] + keypoints[14][1]) / 2 if len(keypoints) > 14 else 0
            if nose_y > 0 and hip_avg_y > 0:
                lean_ratio = (hip_avg_y - nose_y) / (hip_avg_y + 1)
                if lean_ratio < 0.5:  # Leaning forward
                    score += 0.2
                    
        except (IndexError, ZeroDivisionError):
            pass
            
        return min(score, 1.0)
    
    def detect_aggression(self, detections: List[dict], timestamp: float) -> List[dict]:
        """
        Detect aggressive behavior based on pose and movement.
        """
        if not self.aggression_enabled:
            return []
            
        alerts = []
        
        for det in detections:
            track_id = det.get('track_id')
            if track_id is None:
                continue
                
            class_name = det.get('class', '').lower()
            if class_name not in ['person', 'man', 'woman']:
                continue
                
            bbox = det.get('bbox', [])
            if not bbox:
                continue
                
            center = self._get_bbox_center(bbox)
            self.person_positions[track_id].append((center, timestamp))
            
            # Analyze pose for aggression
            pose = det.get('pose', [])
            pose_score = self._analyze_pose_aggression(pose, bbox)
            
            # Analyze velocity for sudden changes (aggressive movement)
            velocity = self._calculate_velocity(track_id, center, timestamp)
            accel = self._calculate_acceleration(track_id)
            
            # High acceleration = potential aggression
            accel_score = min(accel / 500, 1.0) if accel > 0 else 0
            
            # Combined score
            combined_score = (pose_score * 0.6) + (accel_score * 0.4)
            
            if combined_score >= self.aggression_threshold:
                if self._can_alert(f"aggression_{track_id}", self.aggression_cooldown):
                    alerts.append({
                        'type': 'aggression',
                        'track_id': track_id,
                        'confidence': combined_score,
                        'pose_score': pose_score,
                        'velocity': velocity,
                        'acceleration': accel,
                        'detection': det,
                        'timestamp': datetime.fromtimestamp(timestamp)
                    })
                    
        return alerts
    
    def detect_stalking(self, detections: List[dict], timestamp: float) -> List[dict]:
        """
        Detect stalking/following behavior between persons.
        """
        if not self.stalking_enabled:
            return []
            
        alerts = []
        persons = [d for d in detections 
                  if d.get('class', '').lower() in ['person', 'man', 'woman']]
        
        # Track person-to-person proximity
        for i, person1 in enumerate(persons):
            track_id1 = person1.get('track_id')
            if track_id1 is None:
                continue
                
            center1 = self._get_bbox_center(person1.get('bbox', []))
            self.person_positions[track_id1].append((center1, timestamp))
            
            for person2 in persons[i+1:]:
                track_id2 = person2.get('track_id')
                if track_id2 is None:
                    continue
                    
                center2 = self._get_bbox_center(person2.get('bbox', []))
                
                # Calculate distance
                distance = math.sqrt(
                    (center1[0] - center2[0]) ** 2 + 
                    (center1[1] - center2[1]) ** 2
                )
                
                if distance < self.stalking_min_proximity:
                    # Track this interaction
                    key = tuple(sorted([track_id1, track_id2]))
                    self.person_interactions[key].append({
                        'distance': distance,
                        'timestamp': timestamp,
                        'pos1': center1,
                        'pos2': center2
                    })
                    
                    # Check for sustained close proximity
                    interaction = self.person_interactions[key]
                    if len(interaction) >= 10:  # ~10 seconds of data
                        avg_distance = sum(i['distance'] for i in interaction) / len(interaction)
                        if avg_distance < self.stalking_min_proximity:
                            # Check duration
                            first_ts = interaction[0]['timestamp']
                            duration = timestamp - first_ts
                            
                            if duration >= self.stalking_min_duration:
                                if self._can_alert(f"stalking_{key}", self.stalking_cooldown):
                                    alerts.append({
                                        'type': 'stalking',
                                        'track_id_1': track_id1,
                                        'track_id_2': track_id2,
                                        'duration': duration,
                                        'avg_distance': avg_distance,
                                        'timestamp': datetime.fromtimestamp(timestamp)
                                    })
                else:
                    # Reset interaction if too far apart
                    key = tuple(sorted([track_id1, track_id2]))
                    if key in self.person_interactions:
                        del self.person_interactions[key]
                            
        return alerts
    
    def detect_anomalies(self, detections: List[dict], timestamp: float) -> List[dict]:
        """
        Detect behavioral anomalies: running, sudden stops, falls.
        """
        if not self.anomaly_enabled:
            return []
            
        alerts = []
        
        for det in detections:
            track_id = det.get('track_id')
            if track_id is None:
                continue
                
            class_name = det.get('class', '').lower()
            if class_name not in ['person', 'man', 'woman']:
                continue
                
            bbox = det.get('bbox', [])
            if not bbox:
                continue
                
            center = self._get_bbox_center(bbox)
            area = self._get_bbox_area(bbox)
            
            # Get previous position
            positions = self.person_positions[track_id]
            if len(positions) >= 2:
                prev_pos, prev_ts = positions[-2]
                dt = timestamp - prev_ts
                
                if dt > 0:
                    # Running detection
                    distance = math.sqrt(
                        (center[0] - prev_pos[0]) ** 2 + 
                        (center[1] - prev_pos[1]) ** 2
                    )
                    speed = distance / dt
                    
                    if speed > self.run_speed_threshold:
                        if self._can_alert(f"running_{track_id}", 5.0):
                            alerts.append({
                                'type': 'running',
                                'track_id': track_id,
                                'speed': speed,
                                'detection': det,
                                'timestamp': datetime.fromtimestamp(timestamp)
                            })
                            
                    # Sudden stop (high deceleration)
                    velocities = self.person_velocities[track_id]
                    if len(velocities) >= 2:
                        prev_vel = velocities[-2][0]
                        if prev_vel > self.run_speed_threshold and speed < 20:
                            if self._can_alert(f"sudden_stop_{track_id}", 5.0):
                                alerts.append({
                                    'type': 'sudden_stop',
                                    'track_id': track_id,
                                    'prev_speed': prev_vel,
                                    'detection': det,
                                    'timestamp': datetime.fromtimestamp(timestamp)
                                })
            
            self.person_positions[track_id].append((center, timestamp))
            
            # Fall detection (person becomes very small horizontally)
            if area > 0:
                aspect_ratio = (bbox[2] - bbox[0]) / (bbox[3] - bbox[1])
                if aspect_ratio > 1.5 and area < 8000:  # Wide and small = fallen
                    if self._can_alert(f"fall_{track_id}", 3.0):
                        alerts.append({
                            'type': 'fall',
                            'track_id': track_id,
                            'aspect_ratio': aspect_ratio,
                            'area': area,
                            'detection': det,
                            'timestamp': datetime.fromtimestamp(timestamp)
                        })
                        
        return alerts
    
    def detect_abandoned_objects(self, detections: List[dict], 
                                  timestamp: float) -> List[dict]:
        """
        Detect potentially abandoned objects (items stationary for too long).
        """
        if not self.abandoned_enabled:
            return []
            
        alerts = []
        current_objects = {}
        
        for det in detections:
            bbox = det.get('bbox', [])
            if not bbox:
                continue
                
            class_name = det.get('class', '').lower()
            
            # Skip persons and vehicles
            if class_name in ['person', 'man', 'woman', 'car', 'truck', 'bus', 'bicycle', 'motorcycle']:
                continue
                
            center = self._get_bbox_center(bbox)
            area = self._get_bbox_area(bbox)
            
            # Skip very small detections
            if area < 500:
                continue
                
            # Try to match with previously tracked objects
            matched_id = None
            min_dist = float('inf')
            
            for obj_id, obj_data in self.static_objects.items():
                prev_center = obj_data['center']
                dist = math.sqrt(
                    (center[0] - prev_center[0]) ** 2 + 
                    (center[1] - prev_center[1]) ** 2
                )
                if dist < 50 and dist < min_dist:  # Within 50 pixels
                    min_dist = dist
                    matched_id = obj_id
                    
            if matched_id is not None:
                # Update existing object
                obj = self.static_objects[matched_id]
                obj['center'] = center
                obj['last_seen'] = timestamp
                obj['detection'] = det
                
                # Check if abandoned
                duration = timestamp - obj['first_seen']
                if duration >= self.abandoned_threshold:
                    if self._can_alert(f"abandoned_{matched_id}", 30.0):
                        alerts.append({
                            'type': 'abandoned_object',
                            'object_id': matched_id,
                            'duration': duration,
                            'class': class_name,
                            'detection': det,
                            'timestamp': datetime.fromtimestamp(timestamp)
                        })
            else:
                # New object - track it
                self.object_id_counter += 1
                self.static_objects[self.object_id_counter] = {
                    'center': center,
                    'first_seen': timestamp,
                    'last_seen': timestamp,
                    'detection': det,
                    'class': class_name
                }
        
        # Remove objects not seen recently
        for obj_id in list(self.static_objects.keys()):
            if timestamp - self.static_objects[obj_id]['last_seen'] > 10:
                del self.static_objects[obj_id]
                
        return alerts
    
    def analyze(self, detections: List[dict], timestamp: float) -> Dict[str, List[dict]]:
        """
        Run all behavioral analyses.
        """
        results = {
            'aggression': self.detect_aggression(detections, timestamp),
            'stalking': self.detect_stalking(detections, timestamp),
            'anomalies': self.detect_anomalies(detections, timestamp),
            'abandoned_objects': self.detect_abandoned_objects(detections, timestamp)
        }
        return results
    
    def reset(self):
        """Reset all tracking state."""
        self.person_positions.clear()
        self.person_velocities.clear()
        self.person_poses.clear()
        self.person_interactions.clear()
        self.stalking_tracks.clear()
        self.static_objects.clear()
        self.last_alert_time.clear()