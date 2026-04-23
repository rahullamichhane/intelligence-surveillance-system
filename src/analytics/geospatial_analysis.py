"""
Geospatial Analysis Module
GPS coordinates, heatmaps, zone statistics, spatial clustering, trajectory analysis
"""
import time
import logging
import math
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Tuple
from collections import deque, defaultdict

logger = logging.getLogger(__name__)


@dataclass
class GeoConfig:
    """Configuration for geospatial analysis"""
    enable_heatmaps: bool = True            # Enable heatmaps
    enable_trajectories: bool = True     # Enable trajectory tracking
    enable_zones: bool = True            # Enable zone statistics
    enable_clustering: bool = True       # Enable spatial clustering
    heatmap_resolution: int = 20        # Heatmap grid resolution
    trajectory_history: int = 30        # Trajectory history per object
    clustering_radius: float = 50.0    # Clustering radius in pixels
    min_cluster_size: int = 3          # Min points for cluster
    
    @classmethod
    def from_config(cls, config_path: str = "config/geo_config.yaml"):
        """Load config from file"""
        try:
            import yaml
            with open(config_path, 'r') as f:
                config_data = yaml.safe_load(f)
            if config_data:
                return cls(**config_data)
        except Exception:
            pass
        return cls()


class GeoPoint:
    """Geospatial point"""
    x: float
    y: float
    timestamp: float
    track_id: Optional[int] = None
    label: Optional[str] = None
    
    def to_tuple(self) -> Tuple[float, float]:
        return (self.x, self.y)


class Trajectory:
    """Object trajectory"""
    track_id: int
    points: List[GeoPoint]
    start_time: float
    end_time: float
    velocity: float = 0.0
    direction: float = 0.0
    
    def get_centroid(self) -> Tuple[float, float]:
        if not self.points:
            return (0, 0)
        xs = [p.x for p in self.points]
        ys = [p.y for p in self.points]
        return (np.mean(xs), np.mean(ys))
        
    def get_bbox(self) -> Tuple[float, float, float, float]:
        if not self.points:
            return (0, 0, 0, 0)
        xs = [p.x for p in self.points]
        ys = [p.y for p in self.points]
        return (min(xs), min(ys), max(xs), max(ys))
    
    def to_dict(self) -> dict:
        return {
            'track_id': self.track_id,
            'points': [(p.x, p.y, p.timestamp) for p in self.points],
            'start_time': self.start_time,
            'end_time': self.end_time,
            'velocity': self.velocity,
            'direction': self.direction
        }


class SpatialCluster:
    """Spatial cluster"""
    cluster_id: int
    centroid: Tuple[float, float]
    points: List[GeoPoint]
    size: int
    
    def to_dict(self) -> dict:
        return {
            'cluster_id': self.cluster_id,
            'centroid': self.centroid,
            'size': self.size,
            'points': [(p.x, p.y) for p in self.points]
        }


class GeospatialAnalysis:
    """
    Geospatial analysis for surveillance
    Heatmaps, trajectories, zone statistics, spatial clustering
    """
    
    def __init__(self, config: GeoConfig = None):
        self.config = config or GeoConfig()
        self.enabled = True
        
        # Frame dimensions
        self.frame_width = 960
        self.frame_height = 540
        
        # Heatmap grid
        self.heatmap: Optional[np.ndarray] = None
        self.heatmap_normalized: Optional[np.ndarray] = None
        
        # Trajectories
        self.trajectories: Dict[int, Trajectory] = {}
        self.trajectory_history: deque = deque(maxlen=200)
        
        # Zone statistics
        self.zone_counts: Dict[str, int] = defaultdict(int)
        self.zone_visited: Dict[str, set] = defaultdict(set)
        
        # Spatial clustering
        self.clusters: List[SpatialCluster] = []
        self.cluster_count = 0
        
        # Point history for clustering
        self.points_history: deque = deque(maxlen=500)
        
        # Spatial index (for efficient queries)
        self.spatial_index: Dict[Tuple[int, int], List[int]] = {}
        
    def set_frame_size(self, width: int, height: int):
        """Set frame dimensions"""
        self.frame_width = width
        self.frame_height = height
        
        # Initialize heatmap
        self.heatmap = np.zeros((height, width), dtype=np.float32)
        
    def add_detection(self, bbox: List[float], track_id: int = None, 
                   label: str = None, timestamp: float = None) -> Dict:
        """
        Add a detection for spatial analysis
        Returns analysis results
        """
        timestamp = timestamp or time.time()
        
        # Extract center point
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        
        # Create geo point
        point = GeoPoint(
            x=cx, y=cy, 
            timestamp=timestamp,
            track_id=track_id,
            label=label
        )
        
        results = {'heatmap_updated': False, 'trajectory_updated': False}
        
        # Update heatmap
        if self.config.enable_heatmaps and self.heatmap is not None:
            grid_x = int(cx)
            grid_y = int(cy)
            if 0 <= grid_x < self.frame_width and 0 <= grid_y < self.frame_height:
                self.heatmap[grid_y, grid_x] += 1
                results['heatmap_updated'] = True
                
        # Update trajectory
        if self.config.enable_trajectories and track_id is not None:
            self._update_trajectory(point)
            results['trajectory_updated'] = True
            
        # Store point for clustering
        self.points_history.append(point)
        
        # Update clustering periodically
        if self.config.enable_clustering and len(self.points_history) >= 20:
            if len(self.points_history) % 20 == 0:
                clusters = self._update_clustering()
                self.clusters = clusters
                
        return results
        
    def _update_trajectory(self, point: GeoPoint):
        """Update trajectory for track"""
        if point.track_id is None:
            return
            
        if point.track_id not in self.trajectories:
            self.trajectories[point.track_id] = Trajectory(
                track_id=point.track_id,
                points=[],
                start_time=point.timestamp,
                end_time=point.timestamp
            )
            
        traj = self.trajectories[point.track_id]
        traj.points.append(point)
        traj.end_time = point.timestamp
        
        # Limit trajectory length
        if len(traj.points) > self.config.trajectory_history:
            traj.points = traj.points[-self.config.trajectory_history:]
            
        # Calculate velocity
        if len(traj.points) >= 2:
            p1 = traj.points[-2]
            p2 = traj.points[-1]
            
            dx = p2.x - p1.x
            dy = p2.y - p1.y
            dt = p2.timestamp - p1.timestamp
            
            if dt > 0:
                dist = math.sqrt(dx**2 + dy**2)
                traj.velocity = dist / dt
                traj.direction = math.atan2(dy, dx)
                
    def _update_clustering(self) -> List[SpatialCluster]:
        """Perform spatial clustering (DBSCAN-style)"""
        if len(self.points_history) < self.config.min_cluster_size:
            return []
            
        # Get recent points
        points = list(self.points_history)[-100:]
        
        # Simple grid-based clustering
        grid_size = 50
        clusters = []
        used = set()
        cluster_id = 0
        
        for i, point in enumerate(points):
            if i in used:
                continue
                
            # Find neighbors
            neighbors = [point]
            used.add(i)
            
            x_cell = int(point.x // grid_size)
            y_cell = int(point.y // grid_size)
            
            for j, other in enumerate(points[i+1:], start=i+1):
                if j in used:
                    continue
                    
                ox_cell = int(other.x // grid_size)
                oy_cell = int(other.y // grid_size)
                
                # Check if in same or adjacent cell
                if abs(x_cell - ox_cell) <= 1 and abs(y_cell - oy_cell) <= 1:
                    dx = point.x - other.x
                    dy = point.y - other.y
                    if math.sqrt(dx**2 + dy**2) < self.config.clustering_radius:
                        neighbors.append(other)
                        used.add(j)
                        
            if len(neighbors) >= self.config.min_cluster_size:
                cx = np.mean([p.x for p in neighbors])
                cy = np.mean([p.y for p in neighbors])
                
                clusters.append(SpatialCluster(
                    cluster_id=cluster_id,
                    centroid=(cx, cy),
                    points=neighbors,
                    size=len(neighbors)
                ))
                cluster_id += 1
                
        self.cluster_count += len(clusters)
        return clusters
        
    def get_heatmap(self, normalize: bool = True) -> Optional[np.ndarray]:
        """Get heatmap"""
        if self.heatmap is None:
            return None
            
        if normalize:
            if self.heatmap_normalized is None:
                h = self.heatmap.copy()
                # Apply Gaussian smoothing
                from scipy.ndimage import gaussian_filter
                h = gaussian_filter(h, sigma=2)
                # Normalize
                if h.max() > 0:
                    h = h / h.max()
                self.heatmap_normalized = h
            return self.heatmap_normalized
            
        return self.heatmap
        
    def get_trajectory(self, track_id: int) -> Optional[Trajectory]:
        """Get trajectory for track"""
        return self.trajectories.get(track_id)
        
    def get_all_trajectories(self) -> List[Trajectory]:
        """Get all trajectories"""
        return list(self.trajectories.values())
        
    def get_clusters(self) -> List[SpatialCluster]:
        """Get spatial clusters"""
        return self.clusters
        
    def update_zone_stats(self, zone_name: str, track_id: int):
        """Update zone statistics"""
        if not self.config.enable_zones:
            return
            
        self.zone_counts[zone_name] += 1
        self.zone_visited[zone_name].add(track_id)
        
    def get_zone_stats(self) -> Dict[str, dict]:
        """Get zone statistics"""
        return {
            zone: {
                'visit_count': count,
                'unique_tracks': len(tracks)
            }
            for zone, count in self.zone_counts.items()
            for zone, tracks in [(zone, self.zone_visited[zone])]
        }
        
    def get_density_map(self) -> np.ndarray:
        """Get density map"""
        if self.heatmap is None:
            return np.zeros((self.frame_height, self.frame_width))
            
        h = self.heatmap.copy()
        
        if h.max() > 0:
            h = h / h.max()
            
        return h
        
    def get_hotspots(self, top_n: int = 5) -> List[Tuple[int, int]]:
        """Get hotspot locations"""
        if self.heatmap is None:
            return []
            
        h = self.heatmap
        if h.max() == 0:
            return []
            
        # Find local maxima
        from scipy.ndimage import maximum_filter
        local_max = maximum_filter(h, size=10)
        hotspots = (h == local_max) & (h > h.max() * 0.5)
        
        # Get coordinates
        y_coords, x_coords = np.where(hotspots)
        
        # Sort by intensity
        intensities = h[hotspots]
        sorted_indices = np.argsort(intensities)[-top_n:]
        
        return [(int(x_coords[i]), int(y_coords[i]) for i in sorted_indices]
        
    def analyze_movement(self, track_id: int) -> Dict:
        """Analyze movement for track"""
        if track_id not in self.trajectories:
            return {}
            
        traj = self.trajectories[track_id]
        
        if len(traj.points) < 2:
            return {}
            
        # Calculate statistics
        velocities = []
        directions = []
        
        for i in range(1, len(traj.points)):
            p1 = traj.points[i-1]
            p2 = traj.points[i]
            
            dx = p2.x - p1.x
            dy = p2.y - p1.y
            dt = p2.timestamp - p1.timestamp
            
            if dt > 0:
                dist = math.sqrt(dx**2 + dy**2)
                velocities.append(dist / dt)
                directions.append(math.atan2(dy, dx))
                
        if not velocities:
            return {}
            
        return {
            'avg_velocity': np.mean(velocities),
            'max_velocity': max(velocities),
            'avg_direction': np.mean(directions),
            'total_distance': sum(velocities),
            'duration': traj.end_time - traj.start_time
        }
        
    def check_zone_entry(self, zone_poly: List[Tuple[float, float]], 
                      point: GeoPoint) -> bool:
        """Check if point is in zone polygon"""
        # Ray casting algorithm
        x, y = point.x, point.y
        n = len(zone_poly)
        inside = False
        
        j = n - 1
        for i in range(n):
            xi, yi = zone_poly[i]
            xj, yj = zone_poly[j]
            
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside
            j = i
            
        return inside
        
    def get_health_report(self) -> dict:
        """Get geospatial analysis report"""
        return {
            'status': self.get_status(),
            'heatmap_size': self.heatmap.shape if self.heatmap is not None else None,
            'trajectory_count': len(self.trajectories),
            'cluster_count': len(self.clusters),
            'zone_stats': self.get_zone_stats(),
            'hotspots': self.get_hotspots(),
            'config': {
                'enable_heatmaps': self.config.enable_heatmaps,
                'enable_trajectories': self.config.enable_trajectories,
                'enable_zones': self.config.enable_zones,
                'enable_clustering': self.config.enable_clustering
            }
        }
        
    def get_status(self) -> str:
        """Get geospatial analysis status"""
        if len(self.clusters) > 10:
            return 'high_activity'
        elif len(self.trajectories) > 5:
            return 'normal'
        else:
            return 'low_activity'
            
    def get_recommendations(self) -> List[str]:
        """Get recommendations"""
        recommendations = []
        
        if self.get_status() == 'high_activity':
            recommendations.append("High spatial activity detected")
            
        zones = self.zone_counts
        if zones:
            top_zone = max(zones, key=zones.get)
            recommendations.append(f"Most visited zone: {top_zone}")
            
        if self.clusters:
            recommendations.append(f"{len(self.clusters)} spatial clusters detected")
            
        if not recommendations:
            recommendations.append("Normal spatial activity")
            
        return recommendations
        
    def reset(self):
        """Reset geospatial analysis"""
        self.heatmap = None
        self.heatmap_normalized = None
        self.trajectories.clear()
        self.trajectory_history.clear()
        self.zone_counts.clear()
        self.zone_visited.clear()
        self.clusters.clear()
        self.points_history.clear()
        self.cluster_count = 0
        logger.info("Geospatial analysis reset")