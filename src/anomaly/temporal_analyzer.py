"""
Temporal Anomaly Detection
"""
import time
from typing import Dict, List
from collections import defaultdict, deque


class TemporalAnalyzer:
    """Standalone temporal anomaly detector"""
    
    def __init__(self):
        self.event_history = deque(maxlen=100)
        self.events_by_type = defaultdict(list)
        
    def record(self, event_type: str, timestamp: float = None):
        """Record event"""
        timestamp = timestamp or time.time()
        self.event_history.append({
            'type': event_type, 
            'ts': timestamp
        })
        self.events_by_type[event_type].append(timestamp)
        
    def get_stats(self) -> Dict:
        """Get temporal stats"""
        stats = {
            'total_events': len(self.event_history),
            'by_type': {k: len(v) for k, v in self.events_by_type.items()}
        }
        
        if self.event_history:
            first = self.event_history[0]['ts']
            last = self.event_history[-1]['ts']
            duration = last - first
            stats['duration'] = duration
            stats['rate'] = len(self.event_history) / max(1, duration)
            
        return stats


def create_temporal_analyzer():
    """Factory"""
    return TemporalAnalyzer()