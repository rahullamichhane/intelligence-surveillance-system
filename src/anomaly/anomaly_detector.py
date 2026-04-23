"""
Anomaly Detection
Main detector combining multiple methods
"""
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from collections import deque, defaultdict
import time
import logging

logger = logging.getLogger(__name__)


@dataclass
class AnomalyConfig:
    """Configuration for anomaly detection"""
    enable_autoencoder: bool = True
    enable_ocsvm: bool = True
    enable_trajectory: bool = True
    enable_temporal: bool = True
    enable_context: bool = True
    
    # Thresholds
    reconstruction_threshold: float = 0.85
    trajectory_speed_threshold: float = 50.0  # pixels/frame
    trajectory_direction_change_threshold: float = 1.5  # radians
    temporal_gap_threshold: float = 2.0  # seconds
    
    # History
    history_length: int = 100
    
    @classmethod
    def from_config(cls, config_path: str = "config/anomaly_config.yaml"):
        try:
            import yaml
            with open(config_path, 'r') as f:
                data = yaml.safe_load(f)
            if data:
                return cls(**data)
        except Exception:
            pass
        return cls()


@dataclass
class AnomalyResult:
    """Anomaly detection result"""
    is_anomaly: bool
    anomaly_type: str  # reconstruction, trajectory, temporal, context
    confidence: float
    details: str
    bbox: Optional[List[int]] = None
    
    def to_dict(self) -> dict:
        return {
            'is_anomaly': self.is_anomaly,
            'type': self.anomaly_type,
            'confidence': self.confidence,
            'details': self.details,
            'bbox': self.bbox
        }


class AutoencoderDetector:
    """Autoencoder-based anomaly detection"""
    
    def __init__(self, config: AnomalyConfig):
        self.config = config
        self.input_dim = 64  # Simplified
        self.latent_dim = 16
        
        # Train normal data statistics
        self.normal_mean: np.ndarray = None
        self.normal_std: np.ndarray = None
        self.threshold: float = config.reconstruction_threshold
        
        # History
        self.reconstruction_errors: deque = deque(maxlen=config.history_length)
        
    def train(self, features: np.ndarray):
        """Train on normal data"""
        if len(features) < 10:
            return
            
        self.normal_mean = np.mean(features, axis=0)
        self.normal_std = np.std(features, axis=0) + 1e-6
        
    def detect(self, features: np.ndarray) -> Optional[AnomalyResult]:
        """Detect anomaly using reconstruction error"""
        if self.normal_mean is None:
            return None
            
        # Calculate reconstruction error (simplified - autoencoder would compute)
        error = np.abs(features - self.normal_mean) / self.normal_std
        recon_error = np.mean(error)
        
        self.reconstruction_errors.append(recon_error)
        
        if recon_error > self.threshold:
            return AnomalyResult(
                is_anomaly=True,
                anomaly_type='reconstruction',
                confidence=min(0.95, recon_error),
                details=f"Reconstruction error: {recon_error:.3f}"
            )
            
        return None
        
    def update_threshold(self, new_threshold: float):
        """Update detection threshold"""
        self.threshold = new_threshold


class OneClassSVMDetector:
    """One-class SVM anomaly detection"""
    
    def __init__(self, config: AnomalyConfig):
        self.config = config
        self.nu = 0.1  # outlier fraction
        self.gamma = 'scale'
        
        # Training data
        self.support_vectors: np.ndarray = None
        self.rho = 0.0  # offset
        
        # State
        self.is_trained = False
        
    def train(self, features: np.ndarray):
        """Train on normal data"""
        if len(features) < 10:
            return
            
        # Simple one-class based on normal distribution
        self.support_vectors = features
        self.is_trained = True
        
    def detect(self, features: np.ndarray) -> Optional[AnomalyResult]:
        """Detect anomaly using One-class SVM"""
        if not self.is_trained:
            return None
            
        # Calculate novelty score (simplified)
        distances = np.linalg.norm(
            features[np.newaxis, :] - self.support_vectors, axis=1
        )
        min_dist = np.min(distances)
        
        # If distance is too large, it's novel/anomalous
        threshold = np.percentile(distances, 90)
        
        if min_dist > threshold:
            return AnomalyResult(
                is_anomaly=True,
                anomaly_type='novelty',
                confidence=min(0.9, min_dist / (threshold + 1e-6)),
                details=f"Novel point detected"
            )
            
        return None


class TrajectoryAnalyzer:
    """Analyze trajectories for anomalies"""
    
    def __init__(self, config: AnomalyConfig):
        self.config = config
        self.trajectories: Dict[int, deque] = {}
        
        # Anomaly patterns
        self.speed_threshold = config.trajectory_speed_threshold
        self.direction_threshold = config.trajectory_direction_change_threshold
        
    def update(self, track_id: int, position: Tuple[float, float], 
              timestamp: float) -> Optional[AnomalyResult]:
        """Update trajectory and check for anomalies"""
        if track_id not in self.trajectories:
            self.trajectories[track_id] = deque(maxlen=50)
            
        traj = self.trajectories[track_id]
        traj.append({'pos': position, 'ts': timestamp})
        
        if len(traj) < 3:
            return None
            
        # Check for speed anomaly
        speed_anomaly = self._check_speed(traj)
        if speed_anomaly:
            return speed_anomaly
            
        # Check for direction change
        direction_anomaly = self._check_direction(traj)
        if direction_anomaly:
            return direction_anomaly
            
        # Check for looping
        loop_anomaly = self._check_looping(traj)
        if loop_anomaly:
            return loop_anomaly
            
        return None
        
    def _check_speed(self, traj: deque) -> Optional[AnomalyResult]:
        """Check for abnormal speed"""
        if len(traj) < 2:
            return None
            
        pos1 = traj[-2]['pos']
        pos2 = traj[-1]['pos']
        dt = traj[-1]['ts'] - traj[-2]['ts']
        
        if dt > 0:
            distance = np.sqrt((pos2[0] - pos1[0])**2 + (pos2[1] - pos1[1])**2)
            speed = distance / dt
            
            if speed > self.speed_threshold * 2:
                return AnomalyResult(
                    is_anomaly=True,
                    anomaly_type='trajectory',
                    confidence=min(0.9, speed / (self.speed_threshold * 3)),
                    details=f"Abnormal speed: {speed:.1f} px/s",
                    bbox=None
                )
                
        return None
        
    def _check_direction(self, traj: deque) -> Optional[AnomalyResult]:
        """Check for sudden direction changes"""
        if len(traj) < 4:
            return None
            
        # Get direction vectors
        p1 = traj[-3]['pos']
        p2 = traj[-2]['pos']
        p3 = traj[-1]['pos']
        
        if p1 == p2 or p2 == p3:
            return None
            
        dir1 = np.arctan2(p2[1] - p1[1], p2[0] - p1[0])
        dir2 = np.arctan2(p3[1] - p2[1], p3[0] - p2[0])
        
        # Direction change
        change = abs(dir2 - dir1)
        if change > self.direction_threshold:
            return AnomalyResult(
                is_anomaly=True,
                anomaly_type='trajectory',
                confidence=min(0.85, change / np.pi),
                details=f"Sudden direction change",
                bbox=None
            )
            
        return None
        
    def _check_looping(self, traj: deque) -> Optional[AnomalyResult]:
        """Check for looping behavior"""
        if len(traj) < 10:
            return None
            
        positions = [t['pos'] for t in traj]
        
        # Simple looping detection - returns near previous position
        current = positions[-1]
        
        for i, pos in enumerate(positions[:-3]):
            dist = np.sqrt((current[0] - pos[0])**2 + (current[1] - pos[1])**2)
            if dist < 30:  # Close to previous position
                return AnomalyResult(
                    is_anomaly=True,
                    anomaly_type='trajectory',
                    confidence=0.7,
                    details="Looping movement detected",
                    bbox=None
                )
                
        return None


class TemporalAnalyzer:
    """Analyze temporal patterns for anomalies"""
    
    def __init__(self, config: AnomalyConfig):
        self.config = config
        self.time_gap_threshold = config.temporal_gap_threshold
        
        # Event history
        self.event_history: deque = deque(maxlen=config.history_length)
        self.activity_by_hour: Dict[int, List] = defaultdict(list)
        
    def update(self, event_type: str, timestamp: float) -> Optional[AnomalyResult]:
        """Update and check for temporal anomalies"""
        self.event_history.append({'type': event_type, 'ts': timestamp})
        
        # Check for temporal gap anomaly
        gap_anomaly = self._check_gap(timestamp)
        if gap_anomaly:
            return gap_anomaly
            
        # Check for unusual timing
        timing_anomaly = self._check_timing(timestamp)
        if timing_anomaly:
            return timing_anomaly
            
        return None
        
    def _check_gap(self, timestamp: float) -> Optional[AnomalyResult]:
        """Check for unusual time gaps"""
        if len(self.event_history) < 2:
            return None
            
        # Check gap from last event of same type
        last_same = None
        for event in reversed(self.event_history):
            if event['type'] == self.event_history[-1]['type']:
                last_same = event
                break
                
        if last_same:
            gap = timestamp - last_same['ts']
            
            # Very short gap (duplicate/spam)
            if gap < 0.1:
                return AnomalyResult(
                    is_anomaly=True,
                    anomaly_type='temporal',
                    confidence=0.8,
                    details="Rapid repeated events",
                    bbox=None
                )
                
            # Very long gap
            if gap > self.time_gap_threshold * 10:
                return AnomalyResult(
                    is_anomaly=True,
                    anomaly_type='temporal',
                    confidence=0.6,
                    details="Unusual time gap",
                    bbox=None
                )
                
        return None
        
    def _check_timing(self, timestamp: float) -> Optional[AnomalyResult]:
        """Check for unusual timing"""
        hour = int(time.localtime(timestamp).tm_hour)
        
        # Unusual hours (late night - 2-4 AM)
        if 2 <= hour <= 4:
            return AnomalyResult(
                is_anomaly=True,
                anomaly_type='temporal',
                confidence=0.7,
                details=f"Activity at unusual hour: {hour}:00",
                bbox=None
            )
            
        return None


class ContextAnalyzer:
    """Context-based anomaly detection"""
    
    def __init__(self, config: AnomalyConfig):
        self.config = config
        self.contexts: Dict[str, Dict] = {}
        
        # Zone-based rules
        self.zone_rules = {
            'entry': {'allowed': ['person'], 'forbidden': []},
            'exit': {'allowed': ['person'], 'forbidden': []},
            'perimeter': {'allowed': ['person'], 'forbidden': ['vehicle']},
            'parking': {'allowed': ['car', 'truck'], 'forbidden': []},
        }
        
    def check(self, detection: Dict, zone: str = None, 
            time_period: str = None) -> Optional[AnomalyResult]:
        """Check context-based anomaly"""
        class_name = detection.get('class_name', '').lower()
        
        # Zone-based check
        if zone and zone in self.zone_rules:
            rules = self.zone_rules[zone]
            
            # Check forbidden
            if class_name in rules.get('forbidden', []):
                return AnomalyResult(
                    is_anomaly=True,
                    anomaly_type='context',
                    confidence=0.9,
                    details=f"Forbidden {class_name} in {zone} zone",
                    bbox=detection.get('bbox')
                )
                
            # Check allowed (if specific, maybe anomaly)
            allowed = rules.get('allowed', [])
            if allowed and class_name not in allowed:
                return AnomalyResult(
                    is_anomaly=True,
                    anomaly_type='context',
                    confidence=0.6,
                    details=f"Unusual {class_name} in {zone} zone",
                    bbox=detection.get('bbox')
                )
                
        return None


class AnomalyDetector:
    """
    Multi-method Anomaly Detection
    Combines autoencoder, One-class SVM, trajectory, temporal, context
    """
    
    def __init__(self, config: AnomalyConfig = None):
        self.config = config or AnomalyConfig()
        self.enabled = True
        
        # Detectors
        self.autoencoder = AutoencoderDetector(self.config) if self.config.enable_autoencoder else None
        self.ocsvm = OneClassSVMDetector(self.config) if self.config.enable_ocsvm else None
        self.trajectory = TrajectoryAnalyzer(self.config) if self.config.enable_trajectory else None
        self.temporal = TemporalAnalyzer(self.config) if self.config.enable_temporal else None
        self.context = ContextAnalyzer(self.config) if self.config.enable_context else None
        
        # State
        self.anomaly_count = 0
        self.total_checked = 0
        self.anomaly_history: deque = deque(maxlen=100)
        
        logger.info("Anomaly Detector initialized")
        
    def detect(self, detections: List[Dict], frame: np.ndarray = None,
             timestamp: float = None, zone: str = None) -> Dict:
        """Detect anomalies in detections"""
        timestamp = timestamp or time.time()
        
        results = {
            'anomalies': [],
            'is_anomaly': False,
            'anomaly_types': [],
            'confidence': 0.0
        }
        
        for det in detections:
            track_id = det.get('track_id')
            class_name = det.get('class_name', '')
            bbox = det.get('bbox', [])
            
            # Get position
            if bbox and len(bbox) == 4:
                position = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
            else:
                position = (0, 0)
                
            anomaly = None
            
            # Trajectory analysis
            if self.trajectory and track_id is not None:
                anomaly = self.trajectory.update(track_id, position, timestamp)
                
            # Temporal analysis
            if not anomaly and self.temporal:
                anomaly = self.temporal.update(class_name, timestamp)
                
            # Context analysis
            if not anomaly and self.context:
                anomaly = self.context.check(det, zone)
                
            if anomaly:
                results['anomalies'].append(anomaly.to_dict())
                results['anomaly_types'].append(anomaly.anomaly_type)
                results['is_anomaly'] = True
                results['confidence'] = max(results['confidence'], anomaly.confidence)
                self.anomaly_count += 1
                self.anomaly_history.append(anomaly)
                
            self.total_checked += 1
            
        return results
        
    def train(self, normal_features: np.ndarray):
        """Train on normal data"""
        if self.autoencoder:
            self.autoencoder.train(normal_features)
        if self.ocsvm:
            self.ocsvm.train(normal_features)
            
    def get_status(self) -> str:
        """Get status"""
        if self.anomaly_count > self.total_checked * 0.3:
            return 'high_anomaly'
        elif self.anomaly_count > 0:
            return 'active'
        return 'idle'
        
    def get_health_report(self) -> dict:
        """Get report"""
        return {
            'status': self.get_status(),
            'anomaly_count': self.anomaly_count,
            'total_checked': self.total_checked,
            'anomaly_rate': self.anomaly_count / max(1, self.total_checked),
            'config': {
                'enable_autoencoder': self.config.enable_autoencoder,
                'enable_ocsvm': self.config.enable_ocsvm,
                'enable_trajectory': self.config.enable_trajectory,
                'enable_temporal': self.config.enable_temporal,
                'enable_context': self.config.enable_context
            }
        }


def create_anomaly_detector(config: AnomalyConfig = None) -> AnomalyDetector:
    """Factory function"""
    return AnomalyDetector(config)