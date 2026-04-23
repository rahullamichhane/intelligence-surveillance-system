"""
Crowd Analytics Module
Density estimation, flow analysis, queue detection, congestion alerts
"""
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from collections import deque, defaultdict
import time
import logging

logger = logging.getLogger(__name__)


@dataclass
class CrowdConfig:
    """Configuration for crowd analytics"""
    enable_density: bool = True
    enable_flow: bool = True
    enable_queue: bool = True
    enable_congestion: bool = True
    density_threshold: float = 0.5
    queue_threshold: int = 5
    flow_window: int = 30
    frame_width: int = 960
    frame_height: int = 540
    
    @classmethod
    def from_config(cls, config_path: str = "config/crowd_config.yaml"):
        try:
            import yaml
            with open(config_path, 'r') as f:
                config_data = yaml.safe_load(f)
            if config_data:
                return cls(**config_data)
        except Exception:
            pass
        return cls()


class DensityEstimator:
    """Estimate crowd density"""
    
    def __init__(self, config: CrowdConfig):
        self.config = config
        self.grid_size = 8
        self.density_history = deque(maxlen=100)
        
    def estimate(self, detections: List[Dict], frame_shape: Tuple) -> Dict:
        """Estimate crowd density"""
        h, w = frame_shape[:2]
        grid_h, grid_w = h // self.grid_size, w // self.grid_size
        
        # Count people in each grid cell
        grid = np.zeros((self.grid_size, self.grid_size))
        
        for det in detections:
            if det.get('class_name', '').lower() != 'person':
                continue
                
            bbox = det.get('bbox', [])
            if len(bbox) == 4:
                cx = (bbox[0] + bbox[2]) / 2
                cy = (bbox[1] + bbox[3]) / 2
                
                gx = min(self.grid_size - 1, int(cx / grid_w))
                gy = min(self.grid_size - 1, int(cy / grid_h))
                grid[gy, gx] += 1
                
        # Calculate density metrics
        total_people = grid.sum()
        grid_density = grid / (grid.max() + 1)
        avg_density = np.mean(grid_density)
        max_density = np.max(grid_density)
        
        # Identify high density cells
        high_density_cells = np.sum(grid_density > self.config.density_threshold)
        
        self.density_history.append({
            'total': total_people,
            'avg': avg_density,
            'max': max_density,
            'high_cells': high_density_cells
        })
        
        return {
            'total_people': int(total_people),
            'avg_density': float(avg_density),
            'max_density': float(max_density),
            'high_density_cells': int(high_density_cells),
            'grid': grid.tolist()
        }
        
    def get_trend(self) -> str:
        """Get density trend"""
        if len(self.density_history) < 10:
            return 'stable'
            
        recent = list(self.density_history)[-10:]
        first_half = np.mean([d['avg'] for d in recent[:5]])
        second_half = np.mean([d['avg'] for d in recent[5:]])
        
        if second_half > first_half * 1.2:
            return 'increasing'
        elif second_half < first_half * 0.8:
            return 'decreasing'
        return 'stable'


class FlowAnalyzer:
    """Analyze crowd flow patterns"""
    
    def __init__(self, config: CrowdConfig):
        self.config = config
        self.flow_history = deque(maxlen=config.flow_window)
        self.track_positions: Dict[int, deque] = {}
        
    def update(self, detections: List[Dict], timestamp: float):
        """Update flow analysis"""
        current_positions = {}
        
        for det in detections:
            track_id = det.get('track_id')
            if track_id is None:
                continue
                
            bbox = det.get('bbox', [])
            if len(bbox) == 4:
                cx = (bbox[0] + bbox[2]) / 2
                cy = (bbox[1] + bbox[3]) / 2
                current_positions[track_id] = (cx, cy, timestamp)
                
        # Calculate flow vectors
        flows = []
        
        for track_id, (cx, cy, ts) in current_positions.items():
            if track_id not in self.track_positions:
                self.track_positions[track_id] = deque(maxlen=10)
                
            history = self.track_positions[track_id]
            
            if history:
                ox, oy, ots = history[-1]
                dx = cx - ox
                dy = cy - oy
                dt = ts - ots
                
                if dt > 0:
                    velocity = np.sqrt(dx**2 + dy**2) / dt
                    direction = np.arctan2(dy, dx)
                    flows.append({
                        'track_id': track_id,
                        'vx': dx / dt,
                        'vy': dy / dt,
                        'velocity': velocity,
                        'direction': direction
                    })
                    
            history.append((cx, cy, ts))
            
        self.flow_history.append({
            'timestamp': timestamp,
            'flows': flows,
            'count': len(flows)
        })
        
        return {
            'active_tracks': len(current_positions),
            'flowing_count': len(flows),
            'flows': flows
        }
        
    def get_average_flow(self) -> Dict:
        """Get average flow statistics"""
        if not self.flow_history:
            return {'velocity': 0, 'direction': 0, 'count': 0}
            
        recent = list(self.flow_history)[-10:]
        
        velocities = []
        directions = []
        
        for frame in recent:
            for flow in frame.get('flows', []):
                velocities.append(flow.get('velocity', 0))
                directions.append(flow.get('direction', 0))
                
        return {
            'avg_velocity': np.mean(velocities) if velocities else 0,
            'avg_direction': np.mean(directions) if directions else 0,
            'total_flows': len(velocities)
        }


class QueueDetector:
    """Detect queues and lines"""
    
    def __init__(self, config: CrowdConfig):
        self.config = config
        self.queue_history = deque(maxlen=50)
        self.stationary_groups: Dict[int, List] = {}
        
    def detect(self, detections: List[Dict], threshold: float = 30.0) -> List[Dict]:
        """Detect queues (stationary groups)"""
        # Get all person detections
        persons = [d for d in detections if d.get('class_name', '').lower() == 'person']
        
        if len(persons) < 2:
            return []
            
        queues = []
        
        # Find clusters of stationary people
        for i, p1 in enumerate(persons):
            track1 = p1.get('track_id')
            bbox1 = p1.get('bbox', [])
            if not bbox1 or track1 is None:
                continue
                
            center1 = ((bbox1[0] + bbox1[2]) / 2, (bbox1[1] + bbox1[3]) / 2)
            
            # Find nearby stationary people
            nearby = []
            
            for p2 in persons[i+1:]:
                track2 = p2.get('track_id')
                bbox2 = p2.get('bbox', [])
                if not bbox2 or track2 is None:
                    continue
                    
                center2 = ((bbox2[0] + bbox2[2]) / 2, (bbox2[1] + bbox2[3]) / 2)
                
                dist = np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
                
                if dist < 150:  # Within 150 pixels
                    nearby.append(track2)
                    
            if len(nearby) >= self.config.queue_threshold - 1:
                queues.append({
                    'track_ids': [track1] + nearby,
                    'size': len(nearby) + 1,
                    'center': center1
                })
                
        self.queue_history.append(queues)
        
        return queues


class CongestionAlerter:
    """Alert for congestion conditions"""
    
    def __init__(self, config: CrowdConfig):
        self.config = config
        self.alerts: deque = deque(maxlen=50)
        self.last_alert_time = 0
        
    def check(self, density: Dict, flow: Dict, timestamp: float) -> List[Dict]:
        """Check for congestion conditions"""
        alerts = []
        
        # Check density threshold
        if density.get('max_density', 0) > self.config.density_threshold * 2:
            alerts.append({
                'type': 'high_density',
                'severity': 'warning',
                'message': f"High crowd density: {density['max_density']:.2f}",
                'timestamp': timestamp
            })
            
        # Check flow stagnation
        if flow.get('active_tracks', 0) > 10 and flow.get('flowing_count', 0) < 3:
            alerts.append({
                'type': 'flow_stagnation',
                'severity': 'warning', 
                'message': 'Crowd flow stalled',
                'timestamp': timestamp
            })
            
        # Rate limit alerts
        if alerts and timestamp - self.last_alert_time > 10:
            self.alerts.extend(alerts)
            self.last_alert_time = timestamp
            
        return alerts


class CrowdAnalytics:
    """
    Crowd analytics for surveillance
    Density, flow, queue detection, congestion alerts
    """
    
    def __init__(self, config: CrowdConfig = None):
        self.config = config or CrowdConfig()
        self.enabled = True
        
        self.density_estimator = DensityEstimator(self.config)
        self.flow_analyzer = FlowAnalyzer(self.config)
        self.queue_detector = QueueDetector(self.config)
        self.congestion_alerter = CongestionAlerter(self.config)
        
        self.frame_count = 0
        
    def analyze(self, detections: List[Dict], frame: np.ndarray, 
              timestamp: float = None) -> Dict:
        """Analyze crowd in frame"""
        timestamp = timestamp or time.time()
        self.frame_count += 1
        
        frame_shape = frame.shape
        
        results = {
            'density': {},
            'flow': {},
            'queues': [],
            'alerts': [],
            'status': 'normal'
        }
        
        # Density estimation
        if self.config.enable_density:
            results['density'] = self.density_estimator.estimate(
                detections, frame_shape
            )
            
        # Flow analysis
        if self.config.enable_flow and self.frame_count % 5 == 0:
            results['flow'] = self.flow_analyzer.update(detections, timestamp)
            
        # Queue detection
        if self.config.enable_queue and self.frame_count % 10 == 0:
            results['queues'] = self.queue_detector.detect(detections)
            
        # Congestion alerts
        if self.config.enable_congestion and self.frame_count % 15 == 0:
            results['alerts'] = self.congestion_alerter.check(
                results['density'], results['flow'], timestamp
            )
            
        # Determine status
        if results['alerts']:
            results['status'] = 'warning'
        elif results['density'].get('max_density', 0) > self.config.density_threshold:
            results['status'] = 'elevated'
            
        return results
        
    def get_density_trend(self) -> str:
        """Get density trend"""
        return self.density_estimator.get_trend()
        
    def get_flow_stats(self) -> Dict:
        """Get flow statistics"""
        return self.flow_analyzer.get_average_flow()
        
    def get_health_report(self) -> dict:
        """Get crowd analytics report"""
        return {
            'status': self.get_status(),
            'frame_count': self.frame_count,
            'config': {
                'enable_density': self.config.enable_density,
                'enable_flow': self.config.enable_flow,
                'enable_queue': self.config.enable_queue,
                'enable_congestion': self.config.enable_congestion
            }
        }
        
    def get_status(self) -> str:
        """Get status"""
        if not self.enabled:
            return 'disabled'
        return 'active'


def create_crowd_analytics(config: CrowdConfig = None) -> CrowdAnalytics:
    """Factory function"""
    return CrowdAnalytics(config)