"""
LiDAR Integration Module
Processes LiDAR point clouds for 3D detection and depth estimation.
"""

import time
import threading
import struct
import socket
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable
from collections import deque
import numpy as np


@dataclass
class LiDARConfig:
    """Configuration for LiDAR processing"""
    # Connection
    lidar_ip: str = ""
    lidar_port: int = 2368
    data_port: int = 8308
    
    # Processing
    min_distance: float = 0.5       # meters
    max_distance: float = 100.0     # meters
    height_threshold: float = 2.0   # max height for ground detection
    
    # Detection
    detect_people: bool = True
    detect_vehicles: bool = True
    person_height_range: Tuple[float, float] = (1.4, 2.2)  # meters
    vehicle_height_range: Tuple[float, float] = (1.0, 4.0)
    
    # Clustering
    clustering_algorithm: str = "dbscan"  # dbscan, kmeans
    dbscan_eps: float = 0.3
    dbscan_min_samples: int = 3
    
    # Projection
    image_width: int = 960
    image_height: int = 540
    fov_horizontal: float = 90.0    # degrees
    fov_vertical: float = 40.0
    
    # Tracking
    enable_tracking: bool = True
    track_age_limit: int = 10
    
    @classmethod
    def from_config(cls, config_path: str = "config/sensor_config.yaml"):
        """Load from config file"""
        import yaml
        from pathlib import Path
        path = Path(config_path)
        if not path.exists():
            return cls()
        with path.open("r") as f:
            config = yaml.safe_load(f) or {}
        lidar = config.get("lidar", {})
        return cls(
            lidar_ip=lidar.get("lidar_ip", ""),
            lidar_port=lidar.get("lidar_port", 2368),
            data_port=lidar.get("data_port", 8308),
            min_distance=lidar.get("min_distance", 0.5),
            max_distance=lidar.get("max_distance", 100.0),
            enable_tracking=lidar.get("enable_tracking", True),
            clustering_algorithm=lidar.get("clustering_algorithm", "dbscan"),
            image_width=lidar.get("image_width", 960),
            image_height=lidar.get("image_height", 540)
        )


class PointCloud:
    """LiDAR point cloud representation"""
    
    def __init__(self, points: np.ndarray = None):
        self.points = points if points is not None else np.array([])
        self.timestamps = []
        self.intensities = []
        
    def add_points(self, points: np.ndarray, intensities: List[float] = None):
        """Add points to cloud"""
        if len(self.points) == 0:
            self.points = points
        else:
            self.points = np.vstack([self.points, points])
            
        if intensities:
            self.intensities.extend(intensities)
            
    def filter_by_distance(self, min_dist: float, max_dist: float) -> 'PointCloud':
        """Filter points by distance"""
        if len(self.points) == 0:
            return self
            
        distances = np.linalg.norm(self.points[:, :3], axis=1)
        mask = (distances >= min_dist) & (distances <= max_dist)
        
        filtered = PointCloud(self.points[mask])
        filtered.intensities = [i for i, m in zip(self.intensities, mask) if m]
        return filtered
        
    def filter_by_height(self, min_height: float, max_height: float) -> 'PointCloud':
        """Filter points by height (Z axis)"""
        if len(self.points) == 0:
            return self
            
        z = self.points[:, 2]
        mask = (z >= min_height) & (z <= max_height)
        
        filtered = PointCloud(self.points[mask])
        filtered.intensities = [i for i, m in zip(self.intensities, mask) if m]
        return filtered
        
    def to_projected_image(self, width: int, height: int, 
                          fov_h: float, fov_v: float) -> np.ndarray:
        """Project 3D points to 2D image plane"""
        if len(self.points) == 0:
            return np.zeros((height, width, 3), dtype=np.uint8)
            
        # Extract x, y, z
        x = self.points[:, 0]
        y = self.points[:, 1]
        z = self.points[:, 2]
        
        # Calculate distance
        distances = np.sqrt(x**2 + y**2 + z**2)
        
        # Calculate angles
        angles_h = np.arctan2(y, x)  # Horizontal angle
        angles_v = np.arctan2(z, np.sqrt(x**2 + y**2))  # Vertical angle
        
        # Convert to image coordinates
        fov_h_rad = np.radians(fov_h)
        fov_v_rad = np.radians(fov_v)
        
        u = ((angles_h + fov_h_rad/2) / fov_h_rad * width).astype(int)
        v = ((angles_v + fov_v_rad/2) / fov_v_rad * height).astype(int)
        
        # Clamp to image bounds
        u = np.clip(u, 0, width - 1)
        v = np.clip(v, 0, height - 1)
        
        # Create depth image (using distance for visualization)
        depth_img = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Normalize distance for visualization
        max_dist = 50.0  # meters
        normalized_dist = np.clip(distances / max_dist, 0, 1)
        
        # Color by distance (blue close, red far)
        colors = np.zeros((len(self.points), 3), dtype=np.uint8)
        colors[:, 0] = (normalized_dist * 255).astype(np.uint8)  # Red
        colors[:, 1] = ((1 - normalized_dist) * 255).astype(np.uint8)  # Green
        colors[:, 2] = 100  # Blue
        
        # Fill depth image
        for i in range(len(self.points)):
            depth_img[v[i], u[i]] = colors[i]
            
        return depth_img


class LiDARProcessor:
    """
    Processes LiDAR point clouds for object detection.
    Integrates with video for 3D perception.
    """
    
    def __init__(self, config: Optional[LiDARConfig] = None):
        self.config = config or LiDARConfig()
        
        # Point cloud
        self.current_cloud = PointCloud()
        self.previous_cloud = PointCloud()
        
        # Detected objects
        self.detected_objects: List[dict] = []
        self.tracked_objects: Dict[int, dict] = {}
        self.next_track_id = 0
        
        # State
        self.is_running = False
        self.socket = None
        
        # Threading
        self.process_thread: Optional[threading.Thread] = None
        self.lock = threading.Lock()
        
        # Callbacks
        self.on_object_detected: Optional[Callable] = None
        
    def connect(self, ip: str = None, port: int = None) -> bool:
        """Connect to LiDAR sensor"""
        ip = ip or self.config.lidar_ip
        port = port or self.config.lidar_port
        
        if not ip:
            # Simulation mode
            return True
            
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.socket.bind(('0.0.0.0', port))
            self.socket.settimeout(1.0)
            return True
        except Exception as e:
            print(f"LiDAR connection failed: {e}")
            return False
            
    def start(self):
        """Start LiDAR processing"""
        self.is_running = True
        self.process_thread = threading.Thread(target=self._process_loop, daemon=True)
        self.process_thread.start()
        
    def stop(self):
        """Stop LiDAR processing"""
        self.is_running = False
        if self.socket:
            self.socket.close()
            
    def _process_loop(self):
        """Main processing loop"""
        while self.is_running:
            try:
                if self.socket:
                    data, _ = self.socket.recvfrom(65536)
                    points = self._parse_packet(data)
                    
                    with self.lock:
                        self.previous_cloud = self.current_cloud
                        self.current_cloud = PointCloud(points)
                        
                else:
                    # Simulation: generate random points
                    self._simulate_points()
                    
                # Process point cloud
                self._process_point_cloud()
                
            except socket.timeout:
                continue
            except Exception as e:
                print(f"LiDAR processing error: {e}")
                
            time.sleep(0.1)
            
    def _parse_packet(self, data: bytes) -> np.ndarray:
        """Parse LiDAR UDP packet"""
        # This is a simplified parser - actual implementation 
        # depends on LiDAR manufacturer (Velodyne, Ouster, etc.)
        points = []
        
        # Skip header (32 bytes typically)
        payload = data[32:]
        
        # Parse each point (24 bytes for 32-channel LiDAR)
        for i in range(0, len(payload), 24):
            try:
                # Distance (2 bytes, mm)
                dist = struct.unpack('<H', payload[i:i+2])[0] / 1000.0
                
                # Horizontal angle (2 bytes, 0.01 degrees)
                h_angle = struct.unpack('<H', payload[i+2:i+4])[0] / 100.0
                
                # Channel (verticle angle) (1 byte)
                channel = payload[i+4]
                
                # Intensity (1 byte)
                intensity = payload[i+5]
                
                # Calculate 3D coordinates
                h_angle_rad = np.radians(h_angle)
                x = dist * np.cos(h_angle_rad)
                y = dist * np.sin(h_angle_rad)
                z = 0  # Would need channel->angle lookup
                
                points.append([x, y, z, intensity])
                
            except:
                continue
                
        return np.array(points) if points else np.array([])
        
    def _simulate_points(self):
        """Generate simulated point cloud for testing"""
        # Generate random points in front of sensor
        n_points = 1000
        
        # Random positions
        x = np.random.uniform(-10, 10, n_points)
        y = np.random.uniform(-10, 10, n_points)
        z = np.random.uniform(0, 3, n_points)
        
        # Filter by distance
        distances = np.sqrt(x**2 + y**2 + z**2)
        mask = (distances >= self.config.min_distance) & (distances <= self.config.max_distance)
        
        points = np.column_stack([x[mask], y[mask], z[mask], np.random.randint(0, 255, mask.sum())])
        
        with self.lock:
            self.previous_cloud = self.current_cloud
            self.current_cloud = PointCloud(points)
            
    def _process_point_cloud(self):
        """Process point cloud for object detection"""
        with self.lock:
            cloud = self.current_cloud
            
        if len(cloud.points) == 0:
            return
            
        # Filter ground points
        non_ground = cloud.filter_by_height(self.config.height_threshold, 100)
        
        # Cluster points
        clusters = self._cluster_points(non_ground.points)
        
        # Process each cluster
        self.detected_objects = []
        
        for cluster in clusters:
            obj = self._classify_cluster(cluster)
            if obj:
                self.detected_objects.append(obj)
                
        # Track objects
        if self.config.enable_tracking:
            self._track_objects()
            
    def _cluster_points(self, points: np.ndarray) -> List[np.ndarray]:
        """Cluster points using DBSCAN"""
        from sklearn.cluster import DBSCAN
        
        if len(points) < 3:
            return []
            
        # Use only x, y for clustering (top-down view)
        xy = points[:, :2]
        
        # DBSCAN clustering
        db = DBSCAN(eps=self.config.dbscan_eps, 
                   min_samples=self.config.dbscan_min_samples).fit(xy)
        
        labels = db.labels_
        unique_labels = set(labels)
        
        clusters = []
        for label in unique_labels:
            if label == -1:
                continue  # Skip noise
            mask = labels == label
            clusters.append(points[mask])
            
        return clusters
        
    def _classify_cluster(self, cluster: np.ndarray) -> Optional[dict]:
        """Classify cluster as person, vehicle, or other"""
        if len(cluster) < 5:
            return None
            
        # Calculate bounding box
        min_pt = cluster.min(axis=0)
        max_pt = cluster.max(axis=0)
        
        width = max_pt[0] - min_pt[0]
        length = max_pt[1] - min_pt[1]
        height = max_pt[2] - min_pt[2]
        
        # Calculate center
        center = cluster.mean(axis=0)
        
        # Calculate distance
        distance = np.sqrt(center[0]**2 + center[1]**2)
        
        # Classification based on size
        if self.config.person_height_range[0] <= height <= self.config.person_height_range[1]:
            obj_type = "person"
        elif self.config.vehicle_height_range[0] <= height <= self.config.vehicle_height_range[1]:
            obj_type = "vehicle"
        else:
            obj_type = "unknown"
            
        return {
            "type": obj_type,
            "bbox_3d": [min_pt[0], min_pt[1], min_pt[2], 
                       max_pt[0], max_pt[1], max_pt[2]],
            "center_3d": center.tolist(),
            "distance": distance,
            "size": [width, length, height],
            "points": len(cluster)
        }
        
    def _track_objects(self):
        """Track detected objects across frames"""
        current_time = time.time()
        
        # Match with existing tracks
        for obj in self.detected_objects:
            best_match = None
            best_distance = float('inf')
            
            for track_id, track in self.tracked_objects.items():
                if not track.get("active", True):
                    continue
                    
                # Calculate distance between centers
                obj_center = np.array(obj["center_3d"])
                track_center = np.array(track["center_3d"])
                dist = np.linalg.norm(obj_center - track_center)
                
                if dist < best_distance and dist < 2.0:  # 2m threshold
                    best_distance = dist
                    best_match = track_id
                    
            if best_match is not None:
                # Update existing track
                self.tracked_objects[best_match].update({
                    "center_3d": obj["center_3d"],
                    "distance": obj["distance"],
                    "bbox_3d": obj["bbox_3d"],
                    "last_seen": current_time,
                    "age": 0
                })
                obj["track_id"] = best_match
            else:
                # Create new track
                track_id = self.next_track_id
                self.next_track_id += 1
                
                self.tracked_objects[track_id] = {
                    "track_id": track_id,
                    "type": obj["type"],
                    "center_3d": obj["center_3d"],
                    "distance": obj["distance"],
                    "bbox_3d": obj["bbox_3d"],
                    "first_seen": current_time,
                    "last_seen": current_time,
                    "age": 0,
                    "active": True
                }
                obj["track_id"] = track_id
                
        # Age out old tracks
        for track_id, track in self.tracked_objects.items():
            track["age"] += 1
            if track["age"] > self.config.track_age_limit:
                track["active"] = False
                
    def get_detections(self) -> List[dict]:
        """Get current detections with 3D info"""
        return self.detected_objects
        
    def get_tracked_objects(self) -> Dict[int, dict]:
        """Get all tracked objects"""
        return {k: v for k, v in self.tracked_objects.items() if v.get("active", False)}
        
    def get_depth_map(self) -> np.ndarray:
        """Get depth image from point cloud"""
        with self.lock:
            cloud = self.current_cloud
            
        return cloud.to_projected_image(
            self.config.image_width,
            self.config.image_height,
            self.config.fov_horizontal,
            self.config.fov_vertical
        )
        
    def get_3d_bbox_projected(self, width: int, height: int) -> List[Tuple]:
        """Project 3D bboxes to 2D image coordinates"""
        bboxes = []
        
        for obj in self.detected_objects:
            bbox_3d = obj.get("bbox_3d")
            if bbox_3d:
                # Simple projection (front view)
                x_min, y_min, z_min, x_max, y_max, z_max = bbox_3d
                
                # Project to image plane (simplified)
                u1 = int((x_min / z_min + 1) * width / 2) if z_min > 0 else 0
                v1 = int((y_min / z_min + 1) * height / 2) if z_min > 0 else 0
                u2 = int((x_max / z_max + 1) * width / 2) if z_max > 0 else width
                v2 = int((y_max / z_max + 1) * height / 2) if z_max > 0 else height
                
                bboxes.append(((u1, v1), (u2, v2), obj["type"]))
                
        return bboxes
        
    def get_stats(self) -> Dict:
        """Get LiDAR statistics"""
        return {
            "points": len(self.current_cloud.points),
            "detections": len(self.detected_objects),
            "tracked_objects": len(self.get_tracked_objects()),
            "is_connected": self.socket is not None or not self.config.lidar_ip
        }