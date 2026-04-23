"""
Trajectory Anomaly Detection
"""
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import deque
import time


class TrajectoryAnalyzer:
    """Standalone trajectory anomaly detector"""
    
    def __init__(self):
        self.trajectories: Dict[int, deque] = {}
        
    def update(self, track_id: int, x: float, y: float, 
            timestamp: float) -> Dict:
        """Update trajectory"""
        if track_id not in self.trajectories:
            self.trajectories[track_id] = deque(maxlen=50)
            
        self.trajectories[track_id].append({
            'x': x, 'y': y, 'ts': timestamp
        })
        
        return {'track_id': track_id, 'length': len(self.trajectories[track_id])}


def create_trajectory_analyzer():
    """Factory"""
    return TrajectoryAnalyzer()