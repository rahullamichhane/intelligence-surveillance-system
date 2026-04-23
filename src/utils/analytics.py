"""
Analytics Module
Provides analytics, heatmaps, and statistics for the surveillance system
"""
import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
from collections import defaultdict, deque
from dataclasses import dataclass, field
import json
import logging
import threading

logger = logging.getLogger(__name__)


@dataclass
class AnalyticsEvent:
    """Analytics event"""
    event_type: str
    timestamp: datetime
    data: dict


@dataclass
class HeatmapData:
    """Heatmap data container"""
    data: np.ndarray
    width: int
    height: int
    last_update: datetime


class PeopleCounter:
    """Track people counts over time"""
    
    def __init__(self, history_minutes: int = 60):
        self.history_minutes = history_minutes
        self.events: deque = deque(maxlen=1000)
        self.counts_by_minute: Dict[int, int] = defaultdict(int)
        
    def add_entry(self, count: int, timestamp: datetime = None):
        """Add a count entry"""
        timestamp = timestamp or datetime.now()
        self.events.append({
            'count': count,
            'timestamp': timestamp
        })
        
        minute_key = timestamp.minute + timestamp.hour * 60
        self.counts_by_minute[minute_key] = count
        
    def get_current_count(self) -> int:
        """Get current people count"""
        if not self.events:
            return 0
        return self.events[-1]['count']
    
    def get_peak_hour(self) -> Tuple[int, int]:
        """Get peak hour (0-23, count)"""
        hourly_counts = defaultdict(int)
        
        for event in self.events:
            hour = event['timestamp'].hour
            hourly_counts[hour] += event['count']
            
        if not hourly_counts:
            return 0, 0
            
        peak_hour = max(hourly_counts, key=hourly_counts.get)
        return peak_hour, hourly_counts[peak_hour]
    
    def get_average_count(self, last_minutes: int = None) -> float:
        """Get average count over time period"""
        if not self.events:
            return 0.0
            
        if last_minutes:
            cutoff = datetime.now() - timedelta(minutes=last_minutes)
            recent = [e for e in self.events if e['timestamp'] >= cutoff]
            if not recent:
                return 0.0
            return sum(e['count'] for e in recent) / len(recent)
            
        return sum(e['count'] for e in self.events) / len(self.events)
    
    def get_hourly_distribution(self) -> List[Dict]:
        """Get hourly distribution"""
        hourly = defaultdict(lambda: {'total': 0, 'count': 0})
        
        for event in self.events:
            hour = event['timestamp'].hour
            hourly[hour]['total'] += event['count']
            hourly[hour]['count'] += 1
            
        result = []
        for hour in range(24):
            data = hourly[hour]
            avg = data['total'] / data['count'] if data['count'] > 0 else 0
            result.append({
                'hour': hour,
                'average': round(avg, 1),
                'total': data['total']
            })
            
        return result


class HeatmapGenerator:
    """Generate heatmaps of activity"""
    
    def __init__(self, width: int = 640, height: int = 480):
        self.width = width
        self.height = height
        self.heatmap = np.zeros((height, width), dtype=np.float32)
        self.decay_factor = 0.995  # Gradual decay over time
        self.events: deque = deque(maxlen=500)
        
    def add_detection(self, bbox: List[float], weight: float = 1.0):
        """Add detection to heatmap"""
        x1, y1, x2, y2 = map(int, bbox)
        
        # Clamp to bounds
        x1, x2 = max(0, x1), min(self.width, x2)
        y1, y2 = max(0, y1), min(self.height, y2)
        
        if x2 <= x1 or y2 <= y1:
            return
            
        # Add to heatmap
        self.heatmap[y1:y2, x1:x2] += weight
        
        # Record event
        self.events.append({
            'bbox': [x1, y1, x2, y2],
            'weight': weight,
            'timestamp': datetime.now()
        })
    
    def add_detections(self, detections: List[dict]):
        """Add multiple detections"""
        for det in detections:
            # Weight by confidence
            weight = det.get('confidence', 0.5)
            self.add_detection(det['bbox'], weight)
    
    def update(self):
        """Apply decay to heatmap"""
        self.heatmap *= self.decay_factor
        
    def get_heatmap(self, normalize: bool = True) -> np.ndarray:
        """Get current heatmap"""
        if normalize and self.heatmap.max() > 0:
            normalized = (self.heatmap / self.heatmap.max() * 255).astype(np.uint8)
        else:
            normalized = (self.heatmap * 255).astype(np.uint8)
            
        return normalized
    
    def get_colored_heatmap(self, colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
        """Get colored heatmap for visualization"""
        heatmap = self.get_heatmap()
        colored = cv2.applyColorMap(heatmap, colormap)
        return colored
    
    def get_hotspots(self, threshold: float = 0.7) -> List[Tuple[int, int]]:
        """Get hotspot coordinates"""
        if self.heatmap.max() == 0:
            return []
            
        normalized = self.heatmap / self.heatmap.max()
        hotspots = []
        
        # Find local maxima
        heatmap_uint8 = (normalized * 255).astype(np.uint8)
        _, binary = cv2.threshold(heatmap_uint8, int(threshold * 255), 255, cv2.THRESH_BINARY)
        
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            M = cv2.moments(contour)
            if M['m00'] > 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
                hotspots.append((cx, cy))
                
        return hotspots
    
    def reset(self):
        """Reset heatmap"""
        self.heatmap.fill(0)
        self.events.clear()


class ZoneAnalytics:
    """Analytics specific to zones"""
    
    def __init__(self):
        self.zone_events: Dict[str, deque] = defaultdict(lambda: deque(maxlen=200))
        self.zone_durations: Dict[str, deque] = defaultdict(lambda: deque(maxlen=100))
        
    def add_zone_event(self, zone_id: str, event_type: str, 
                      timestamp: datetime = None):
        """Add zone event"""
        timestamp = timestamp or datetime.now()
        self.zone_events[zone_id].append({
            'type': event_type,
            'timestamp': timestamp
        })
    
    def add_zone_duration(self, zone_id: str, duration: float):
        """Add duration spent in zone"""
        self.zone_durations[zone_id].append(duration)
        
    def get_zone_stats(self, zone_id: str) -> dict:
        """Get statistics for a zone"""
        events = list(self.zone_events.get(zone_id, []))
        durations = list(self.zone_durations.get(zone_id, []))
        
        event_types = defaultdict(int)
        for event in events:
            event_types[event['type']] += 1
            
        return {
            'total_events': len(events),
            'event_types': dict(event_types),
            'avg_duration': np.mean(durations) if durations else 0,
            'max_duration': max(durations) if durations else 0,
            'total_time': sum(durations)
        }
    
    def get_all_zone_stats(self) -> Dict[str, dict]:
        """Get stats for all zones"""
        return {zone_id: self.get_zone_stats(zone_id) 
                for zone_id in self.zone_events.keys()}


class SurveillanceAnalytics:
    """Complete analytics system for surveillance"""
    
    def __init__(self, frame_size: Tuple[int, int] = (640, 480)):
        self.frame_size = frame_size
        self.people_counter = PeopleCounter()
        self.heatmap = HeatmapGenerator(*frame_size)
        self.zone_analytics = ZoneAnalytics()
        
        # Detection history
        self.detection_history: deque = deque(maxlen=500)
        self.alert_history: deque = deque(maxlen=200)
        
        # Track history
        self.track_appearances: Dict[int, dict] = {}
        
        # Class distribution
        self.class_distribution: Dict[str, int] = defaultdict(int)
        
        # Lock for thread safety
        self.lock = threading.Lock()
        
        # Session stats
        self.session_start = datetime.now()
        
    def record_detection(self, detections: List[dict], 
                        timestamp: datetime = None):
        """Record detections for analytics"""
        timestamp = timestamp or datetime.now()
        
        with self.lock:
            # Count people
            person_count = sum(1 for d in detections 
                             if d.get('class_name') == 'person')
            self.people_counter.add_entry(person_count, timestamp)
            
            # Update heatmap
            person_dets = [d for d in detections 
                          if d.get('class_name') == 'person']
            self.heatmap.add_detections(person_dets)
            
            # Track class distribution
            for det in detections:
                class_name = det.get('class_name', 'unknown')
                self.class_distribution[class_name] += 1
            
            # Record to history
            self.detection_history.append({
                'detections': detections,
                'timestamp': timestamp,
                'count': len(detections)
            })
            
            # Update track appearances
            for det in detections:
                track_id = det.get('track_id')
                if track_id is not None:
                    if track_id not in self.track_appearances:
                        self.track_appearances[track_id] = {
                            'first_seen': timestamp,
                            'last_seen': timestamp,
                            'appearances': 0
                        }
                    self.track_appearances[track_id]['appearances'] += 1
                    self.track_appearances[track_id]['last_seen'] = timestamp
    
    def record_alert(self, alert_type: str, message: str,
                    timestamp: datetime = None):
        """Record an alert"""
        timestamp = timestamp or datetime.now()
        
        with self.lock:
            self.alert_history.append({
                'type': alert_type,
                'message': message,
                'timestamp': timestamp
            })
    
    def record_zone_event(self, zone_id: str, event_type: str,
                         timestamp: datetime = None):
        """Record zone event"""
        timestamp = timestamp or datetime.now()
        self.zone_analytics.add_zone_event(zone_id, event_type, timestamp)
    
    def get_summary(self) -> dict:
        """Get analytics summary"""
        with self.lock:
            session_duration = (datetime.now() - self.session_start).total_seconds()
            
            # Active tracks
            now = datetime.now()
            active_tracks = [
                track for track in self.track_appearances.values()
                if (now - track['last_seen']).total_seconds() < 60
            ]
            
            return {
                'session': {
                    'start': self.session_start.isoformat(),
                    'duration_seconds': session_duration
                },
                'people': {
                    'current': self.people_counter.get_current_count(),
                    'average': self.people_counter.get_average_count(),
                    'peak_hour': self.people_counter.get_peak_hour()
                },
                'detections': {
                    'total_frames': len(self.detection_history),
                    'total_detections': sum(h['count'] for h in self.detection_history),
                    'class_distribution': dict(self.class_distribution)
                },
                'tracks': {
                    'total_unique': len(self.track_appearances),
                    'active': len(active_tracks)
                },
                'alerts': {
                    'total': len(self.alert_history),
                    'recent': len([a for a in self.alert_history 
                                  if (now - a['timestamp']).total_seconds() < 300])
                }
            }
    
    def get_hourly_report(self) -> List[Dict]:
        """Get hourly analytics report"""
        return self.people_counter.get_hourly_distribution()
    
    def get_heatmap_image(self) -> np.ndarray:
        """Get heatmap image for overlay"""
        return self.heatmap.get_colored_heatmap()
    
    def get_hotspots(self) -> List[Tuple[int, int]]:
        """Get current hotspots"""
        return self.heatmap.get_hotspots()
    
    def get_alerts_report(self, last_minutes: int = 60) -> List[dict]:
        """Get alerts from last N minutes"""
        cutoff = datetime.now() - timedelta(minutes=last_minutes)
        return [alert for alert in self.alert_history 
                if alert['timestamp'] >= cutoff]
    
    def get_tracks_report(self) -> List[dict]:
        """Get tracks report"""
        with self.lock:
            tracks = []
            for track_id, data in self.track_appearances.items():
                tracks.append({
                    'track_id': track_id,
                    'first_seen': data['first_seen'].isoformat(),
                    'last_seen': data['last_seen'].isoformat(),
                    'appearances': data['appearances'],
                    'duration': (data['last_seen'] - data['first_seen']).total_seconds()
                })
            return sorted(tracks, key=lambda x: x['last_seen'], reverse=True)
    
    def get_zone_stats(self) -> Dict[str, dict]:
        """Get zone statistics"""
        return self.zone_analytics.get_all_zone_stats()
    
    def export_json(self) -> str:
        """Export analytics as JSON"""
        return json.dumps({
            'summary': self.get_summary(),
            'hourly': self.get_hourly_report(),
            'alerts': self.get_alerts_report(),
            'tracks': self.get_tracks_report(),
            'zones': self.get_zone_stats()
        }, indent=2, default=str)
    
    def reset(self):
        """Reset all analytics"""
        with self.lock:
            self.people_counter = PeopleCounter()
            self.heatmap.reset()
            self.zone_analytics = ZoneAnalytics()
            self.detection_history.clear()
            self.alert_history.clear()
            self.track_appearances.clear()
            self.class_distribution.clear()
            self.session_start = datetime.now()


def create_analytics(frame_size: Tuple[int, int] = (640, 480)) -> SurveillanceAnalytics:
    """Create analytics system"""
    return SurveillanceAnalytics(frame_size)