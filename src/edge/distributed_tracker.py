"""
Distributed Tracker for Cross-Camera Person Tracking
Enables tracking persons across multiple cameras using re-identification.
"""

import time
import threading
import queue
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable
from datetime import datetime, timedelta
import numpy as np


@dataclass
class PersonTrack:
    """Track information for a person"""
    track_id: int
    global_id: int  # Cross-camera global ID
    
    # Appearance
    appearance_features: Optional[np.ndarray] = None
    last_appearance_update: float = 0
    
    # Movement
    last_seen: float = 0
    first_seen: float = 0
    position_history: deque = field(default_factory=lambda: deque(maxlen=30))
    
    # Camera info
    camera_ids: List[str] = field(default_factory=list)
    current_camera: str = ""
    
    # Track info
    is_active: bool = True
    confidence: float = 1.0
    
    def update_position(self, bbox: List[float], camera_id: str, timestamp: float):
        """Update position information"""
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[3] + bbox[1]) / 2
        
        self.position_history.append({
            'x': center_x,
            'y': center_y,
            'camera': camera_id,
            'timestamp': timestamp
        })
        
        self.last_seen = timestamp
        if not self.first_seen:
            self.first_seen = timestamp
            
        if camera_id not in self.camera_ids:
            self.camera_ids.append(camera_id)
        self.current_camera = camera_id


class ReIDFeatureExtractor:
    """
    Re-identification feature extractor for person matching.
    Uses appearance features to match persons across cameras.
    """
    
    def __init__(self):
        self.feature_cache: Dict[int, np.ndarray] = {}
        self.embedding_size = 512  # Default embedding size
        
    def extract_features(self, frame: np.ndarray, bbox: List[float]) -> np.ndarray:
        """
        Extract appearance features from person crop.
        Returns embedding vector.
        """
        x1, y1, x2, y2 = map(int, bbox)
        
        # Ensure valid bbox
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        if x2 <= x1 or y2 <= y1:
            return np.zeros(self.embedding_size)
            
        # Extract person crop
        crop = frame[y1:y2, x1:x2]
        
        if crop.size == 0:
            return np.zeros(self.embedding_size)
            
        # Resize to standard size
        crop = cv2.resize(crop, (128, 256))
        
        # In a real implementation, this would use a trained ReID model
        # For now, create simple feature vector from color histogram
        features = self._extract_color_features(crop)
        
        return features
        
    def _extract_color_features(self, crop: np.ndarray) -> np.ndarray:
        """Extract color histogram features"""
        features = []
        
        # Color histogram in HSV space
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        
        # H, S, V histograms
        for i, nbins in enumerate([16, 16, 16]):
            hist = cv2.calcHist([hsv], [i], None, [nbins], [0, 256])
            hist = cv2.normalize(hist, hist).flatten()
            features.extend(hist)
            
        # Add spatial color features (divide into 4x4 grid)
        h, w = crop.shape[:2]
        grid_h, grid_w = h // 4, w // 4
        
        for row in range(4):
            for col in range(4):
                region = crop[row*grid_h:(row+1)*grid_h, col*grid_w:(col+1)*grid_w]
                if region.size > 0:
                    # Mean color in BGR
                    mean_color = region.mean(axis=(0, 1))
                    features.extend(mean_color / 255.0)
                else:
                    features.extend([0, 0, 0])
                    
        return np.array(features[:self.embedding_size])
    
    def compute_similarity(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        """Compute cosine similarity between two feature vectors"""
        if feat1 is None or feat2 is None:
            return 0.0
            
        norm1 = np.linalg.norm(feat1)
        norm2 = np.linalg.norm(feat2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
            
        return np.dot(feat1, feat2) / (norm1 * norm2)


class DistributedTracker:
    """
    Tracks persons across multiple cameras using re-identification.
    Maintains global IDs for consistent tracking.
    """
    
    def __init__(self):
        # Global tracking
        self.global_tracks: Dict[int, PersonTrack] = {}
        self.global_id_counter = 1
        
        # Per-camera tracking
        self.camera_tracks: Dict[str, Dict[int, int]] = defaultdict(dict)
        # camera_tracks[camera_id][local_track_id] = global_id
        
        # Re-ID
        self.reid_extractor = ReIDFeatureExtractor()
        
        # Matching thresholds
        self.feature_match_threshold = 0.7
        self.time_match_threshold = 10.0  # seconds
        
        # Callbacks
        self.on_track_update: Optional[Callable] = None
        self.on_camera_handoff: Optional[Callable] = None
        
        # Threading
        self.lock = threading.Lock()
        
    def process_detections(self, detections: List[dict], camera_id: str, 
                          timestamp: float, frame: np.ndarray = None) -> List[dict]:
        """
        Process detections from a camera and assign global IDs.
        Returns detections with global track IDs.
        """
        with self.lock:
            updated_detections = []
            
            for det in detections:
                local_id = det.get('track_id')
                if local_id is None:
                    continue
                    
                # Extract appearance features
                bbox = det.get('bbox', [])
                if frame is not None and len(bbox) == 4:
                    features = self.reid_extractor.extract_features(frame, bbox)
                else:
                    features = None
                    
                # Try to match with existing global track
                global_id = self._match_or_create(
                    local_id, camera_id, bbox, features, timestamp
                )
                
                # Update detection with global ID
                det['global_track_id'] = global_id
                det['camera_id'] = camera_id
                
                # Add appearance similarity info
                if global_id in self.global_tracks:
                    track = self.global_tracks[global_id]
                    if features is not None and track.appearance_features is not None:
                        sim = self.reid_extractor.compute_similarity(
                            features, track.appearance_features
                        )
                        det['reid_similarity'] = float(sim)
                        
                updated_detections.append(det)
                
            # Clean up old tracks
            self._cleanup_old_tracks(timestamp)
            
            return updated_detections
    
    def _match_or_create(self, local_id: int, camera_id: str, 
                        bbox: List[float], features: Optional[np.ndarray],
                        timestamp: float) -> int:
        """Match detection to existing global track or create new one"""
        
        # Check if we already have a mapping for this camera+local_id
        if camera_id in self.camera_tracks and local_id in self.camera_tracks[camera_id]:
            global_id = self.camera_tracks[camera_id][local_id]
            
            if global_id in self.global_tracks:
                track = self.global_tracks[global_id]
                track.update_position(bbox, camera_id, timestamp)
                
                if features is not None:
                    track.appearance_features = features
                    track.last_appearance_update = timestamp
                    
                return global_id
                
        # Try to match with tracks from OTHER cameras
        best_match_id = None
        best_score = 0
        
        for global_id, track in self.global_tracks.items():
            if not track.is_active:
                continue
                
            # Skip if already on this camera
            if track.current_camera == camera_id:
                continue
                
            # Time-based matching
            time_diff = timestamp - track.last_seen
            if time_diff > self.time_match_threshold:
                continue
                
            # Feature-based matching
            score = 0
            if features is not None and track.appearance_features is not None:
                score = self.reid_extractor.compute_similarity(
                    features, track.appearance_features
                )
                
                # Add time penalty
                time_penalty = min(1.0, time_diff / self.time_match_threshold)
                score *= (1 - time_penalty * 0.5)
                
            if score > best_score and score >= self.feature_match_threshold:
                best_score = score
                best_match_id = global_id
                
        # Create new track or use best match
        if best_match_id is not None:
            # Handoff to new camera
            global_id = best_match_id
            track = self.global_tracks[global_id]
            track.update_position(bbox, camera_id, timestamp)
            if features is not None:
                track.appearance_features = features
                track.last_appearance_update = timestamp
                
            # Callback for handoff
            if self.on_camera_handoff:
                self.on_camera_handoff(global_id, track.current_camera, camera_id)
                
        else:
            # Create new global track
            global_id = self.global_id_counter
            self.global_id_counter += 1
            
            track = PersonTrack(
                track_id=local_id,
                global_id=global_id
            )
            track.update_position(bbox, camera_id, timestamp)
            track.appearance_features = features
            track.last_appearance_update = timestamp
            
            self.global_tracks[global_id] = track
            
        # Update mapping
        self.camera_tracks[camera_id][local_id] = global_id
        
        return global_id
    
    def _cleanup_old_tracks(self, current_time: float, max_age: float = 30.0):
        """Remove old inactive tracks"""
        to_remove = []
        
        for global_id, track in self.global_tracks.items():
            age = current_time - track.last_seen
            if age > max_age:
                track.is_active = False
                to_remove.append(global_id)
                
        # Actually remove very old tracks
        for global_id in to_remove:
            if global_id in self.global_tracks:
                del self.global_tracks[global_id]
                
        # Clean up camera mappings for removed tracks
        for camera_id in list(self.camera_tracks.keys()):
            for local_id in list(self.camera_tracks[camera_id].keys()):
                if self.camera_tracks[camera_id][local_id] in to_remove:
                    del self.camera_tracks[camera_id][local_id]
                    
    def get_global_track(self, global_id: int) -> Optional[PersonTrack]:
        """Get global track by ID"""
        return self.global_tracks.get(global_id)
        
    def get_all_global_tracks(self) -> Dict[int, PersonTrack]:
        """Get all global tracks"""
        return self.global_tracks.copy()
        
    def get_persons_on_camera(self, camera_id: str) -> List[int]:
        """Get global IDs of persons currently on a camera"""
        if camera_id not in self.camera_tracks:
            return []
        return list(self.camera_tracks[camera_id].values())
        
    def get_track_stats(self) -> Dict:
        """Get tracking statistics"""
        active_count = sum(1 for t in self.global_tracks.values() if t.is_active)
        
        return {
            "total_tracks": len(self.global_tracks),
            "active_tracks": active_count,
            "cameras": len(self.camera_tracks),
            "global_id_counter": self.global_id_counter
        }


# Add cv2 import at the end for the feature extractor
import cv2