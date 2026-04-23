"""
Radar-Video Fusion Module
Fuses radar data with video for robust detection in adverse conditions.
"""

import time
import threading
import socket
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable
from collections import deque
import numpy as np


@dataclass
class RadarConfig:
    """Configuration for radar processing"""
    # Connection
    radar_ip: str = ""
    radar_port: int = 5555
    
    # Radar parameters
    max_range: float = 200.0      # meters
    min_range: float = 1.0
    range_resolution: float = 0.5  # meters
    max_speed: float = 50.0        # m/s
    azimuth_fov: float = 90.0      # degrees
    
    # Detection
    detect_person: bool = True
    detect_vehicle: bool = True
    detect_static: bool = True
    
    # Tracking
    enable_tracking: bool = True
    association_distance: float = 5.0  # meters
    
    # Fusion
    video_width: int = 960
    video_height: int = 540
    focal_length: float = 500.0   # pixels
    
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
        radar = config.get("radar", {})
        return cls(
            radar_ip=radar.get("radar_ip", ""),
            radar_port=radar.get("radar_port", 5555),
            max_range=radar.get("max_range", 200.0),
            enable_tracking=radar.get("enable_tracking", True),
            video_width=radar.get("video_width", 960),
            video_height=radar.get("video_height", 540),
            focal_length=radar.get("focal_length", 500.0)
        )


class RadarTarget:
    """Radar target detection"""
    
    def __init__(self, target_id: int, range_m: float, azimuth_deg: float, 
                 doppler_mps: float = 0, snr: float = 0):
        self.target_id = target_id
        self.range_m = range_m           # Distance from radar
        self.azimuth_deg = azimuth_deg   # Angle from boresight
        self.doppler_mps = doppler_mps   # Radial velocity
        self.snr = snr                   # Signal-to-noise ratio
        
        # Position in 3D (assuming ground plane)
        self.x = range_m * np.sin(np.radians(azimuth_deg))
        self.y = range_m * np.cos(np.radians(azimuth_deg))
        self.z = 0
        
        # Tracking
        self.track_id: Optional[int] = None
        self.first_seen = time.time()
        self.last_seen = time.time()
        self.hits = 1
        
    def update(self, range_m: float, azimuth_deg: float, 
               doppler_mps: float = 0, snr: float = 0):
        """Update target with new detection"""
        self.range_m = range_m
        self.azimuth_deg = azimuth_deg
        self.doppler_mps = doppler_mps
        self.snr = snr
        
        self.x = range_m * np.sin(np.radians(azimuth_deg))
        self.y = range_m * np.cos(np.radians(azimuth_deg))
        
        self.last_seen = time.time()
        self.hits += 1
        
    def to_dict(self) -> dict:
        """Convert to dictionary"""
        return {
            "target_id": self.target_id,
            "range_m": self.range_m,
            "azimuth_deg": self.azimuth_deg,
            "doppler_mps": self.doppler_mps,
            "snr": self.snr,
            "position": [self.x, self.y, self.z],
            "track_id": self.track_id
        }


class RadarProcessor:
    """
    Processes radar detections and fuses with video.
    Provides detection in fog, rain, darkness where camera struggles.
    """
    
    def __init__(self, config: Optional[RadarConfig] = None):
        self.config = config or RadarConfig()
        
        # Raw detections
        self.raw_targets: List[RadarTarget] = []
        self.previous_targets: List[RadarTarget] = []
        
        # Tracked targets
        self.tracked_targets: Dict[int, RadarTarget] = {}
        self.next_track_id = 0
        
        # State
        self.is_running = False
        self.socket = None
        
        # Threading
        self.process_thread: Optional[threading.Thread] = None
        self.lock = threading.Lock()
        
        # Callbacks
        self.on_target_detected: Optional[Callable] = None
        
        # Fusion state
        self.fused_detections: List[dict] = []
        
    def connect(self, ip: str = None, port: int = None) -> bool:
        """Connect to radar sensor"""
        ip = ip or self.config.radar_ip
        port = port or self.config.radar_port
        
        if not ip:
            # Simulation mode
            return True
            
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.socket.bind(('0.0.0.0', port))
            self.socket.settimeout(1.0)
            return True
        except Exception as e:
            print(f"Radar connection failed: {e}")
            return False
            
    def start(self):
        """Start radar processing"""
        self.is_running = True
        self.process_thread = threading.Thread(target=self._process_loop, daemon=True)
        self.process_thread.start()
        
    def stop(self):
        """Stop radar processing"""
        self.is_running = False
        if self.socket:
            self.socket.close()
            
    def _process_loop(self):
        """Main processing loop"""
        while self.is_running:
            try:
                if self.socket:
                    data, _ = self.socket.recvfrom(4096)
                    targets = self._parse_packet(data)
                    
                    with self.lock:
                        self.previous_targets = self.raw_targets
                        self.raw_targets = targets
                        
                else:
                    # Simulation mode
                    self._simulate_targets()
                    
                # Track and classify
                self._process_detections()
                
            except socket.timeout:
                pass
            except Exception as e:
                print(f"Radar processing error: {e}")
                
            time.sleep(0.05)  # 20Hz update rate
            
    def _parse_packet(self, data: bytes) -> List[RadarTarget]:
        """Parse radar UDP packet"""
        # Simplified parser - actual depends on radar manufacturer
        # Format: [range(4), azimuth(4), doppler(4), snr(4)] per target
        targets = []
        
        try:
            # Skip header
            pos = 0
            num_targets = len(data) // 16
            
            for i in range(num_targets):
                range_m = struct.unpack('f', data[pos:pos+4])[0]
                azimuth_deg = struct.unpack('f', data[pos+4:pos+8])[0]
                doppler = struct.unpack('f', data[pos+8:pos+12])[0]
                snr = struct.unpack('f', data[pos+12:pos+16])[0]
                
                if self.config.min_range <= range_m <= self.config.max_range:
                    target = RadarTarget(i, range_m, azimuth_deg, doppler, snr)
                    targets.append(target)
                    
                pos += 16
                
        except:
            pass
            
        return targets
        
    def _simulate_targets(self):
        """Generate simulated radar targets"""
        # Random targets based on configuration
        num_targets = np.random.randint(0, 5)
        
        targets = []
        for i in range(num_targets):
            range_m = np.random.uniform(self.config.min_range, self.config.max_range * 0.5)
            azimuth_deg = np.random.uniform(-self.config.azimuth_fov/2, self.config.azimuth_fov/2)
            doppler = np.random.uniform(-5, 5)
            snr = np.random.uniform(10, 30)
            
            target = RadarTarget(i, range_m, azimuth_deg, doppler, snr)
            targets.append(target)
            
        with self.lock:
            self.previous_targets = self.raw_targets
            self.raw_targets = targets
            
    def _process_detections(self):
        """Process and track radar detections"""
        
        # Update existing tracks
        current_time = time.time()
        
        # Simple tracking: match by range/azimuth proximity
        for target in self.raw_targets:
            best_match = None
            best_dist = float('inf')
            
            for track_id, tracked in self.tracked_targets.items():
                if not tracked.track_id:
                    continue
                    
                # Distance in phase space
                dist = abs(target.range_m - tracked.range_m) + \
                       abs(target.azimuth_deg - tracked.azimuth_deg) * target.range_m / 57.3
                       
                if dist < best_dist and dist < self.config.association_distance:
                    best_dist = dist
                    best_match = track_id
                    
            if best_match is not None:
                # Update existing track
                self.tracked_targets[best_match].update(
                    target.range_m, target.azimuth_deg, 
                    target.doppler_mps, target.snr
                )
                target.track_id = best_match
            else:
                # Create new track
                track_id = self.next_track_id
                self.next_track_id += 1
                
                target.track_id = track_id
                self.tracked_targets[track_id] = target
                
    def fuse_with_video(self, video_detections: List[dict]) -> List[dict]:
        """
        Fuse radar targets with video detections.
        Returns combined detections with confidence scores.
        """
        fused = []
        
        # Project radar to image coordinates
        radar_projected = self._project_to_image()
        
        for video_det in video_detections:
            # Get video bbox center
            bbox = video_det.get('bbox', [])
            if len(bbox) != 4:
                continue
                
            vx = (bbox[0] + bbox[2]) / 2
            vy = (bbox[1] + bbox[3]) / 2
            
            # Find matching radar target
            matched_radar = None
            min_dist = float('inf')
            
            for radar in radar_projected:
                rx, ry = radar['image_coords']
                dist = np.sqrt((vx - rx)**2 + (vy - ry)**2)
                
                if dist < 50 and dist < min_dist:  # 50 pixel threshold
                    min_dist = dist
                    matched_radar = radar
                    
            # Create fused detection
            fused_det = video_det.copy()
            
            if matched_radar:
                fused_det['radar_range'] = matched_radar['range_m']
                fused_det['radar_azimuth'] = matched_radar['azimuth_deg']
                fused_det['radar_doppler'] = matched_radar['doppler_mps']
                fused_det['has_radar'] = True
                fused_det['fusion_confidence'] = 1.0 - (min_dist / 50)
            else:
                fused_det['has_radar'] = False
                fused_det['fusion_confidence'] = 0.3
                
            fused.append(fused_det)
            
        # Add unassociated radar targets
        for radar in radar_projected:
            if not radar.get('associated', False):
                # Convert to video-like detection
                fused.append({
                    'class': radar.get('type', 'unknown'),
                    'confidence': min(radar['snr'] / 30, 1.0) * 0.5,
                    'bbox': [radar['image_coords'][0] - 20, radar['image_coords'][1] - 40,
                            radar['image_coords'][0] + 20, radar['image_coords'][1] + 40],
                    'radar_range': radar['range_m'],
                    'radar_azimuth': radar['azimuth_deg'],
                    'has_radar': True,
                    'fusion_confidence': 0.6,
                    'radar_only': True
                })
                
        self.fused_detections = fused
        return fused
        
    def _project_to_image(self) -> List[dict]:
        """Project radar targets to image coordinates"""
        projected = []
        
        for target in self.raw_targets:
            # Simple pinhole projection
            if target.y > 0:  # In front of radar
                # Image coordinates (center origin)
                u = self.config.focal_length * (target.x / target.y)
                v = self.config.focal_length * (target.z / target.y)
                
                # Convert to pixel coordinates
                u_pixel = int(u + self.config.video_width / 2)
                v_pixel = int(v + self.config.video_height / 2)
                
                # Check if in FOV
                if 0 <= u_pixel < self.config.video_width and \
                   0 <= v_pixel < self.config.video_height:
                    
                    projected.append({
                        'target_id': target.target_id,
                        'track_id': target.track_id,
                        'range_m': target.range_m,
                        'azimuth_deg': target.azimuth_deg,
                        'doppler_mps': target.doppler_mps,
                        'snr': target.snr,
                        'image_coords': (u_pixel, v_pixel),
                        'associated': False
                    })
                    
        return projected
        
    def get_targets(self) -> List[RadarTarget]:
        """Get current radar targets"""
        with self.lock:
            return self.raw_targets.copy()
            
    def get_tracked_targets(self) -> Dict[int, RadarTarget]:
        """Get tracked targets"""
        return self.tracked_targets.copy()
        
    def get_fused_detections(self) -> List[dict]:
        """Get fused detections"""
        return self.fused_detections
        
    def draw_radar_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Draw radar detections on video frame"""
        import cv2
        
        result = frame.copy()
        projected = self._project_to_image()
        
        for target in projected:
            u, v = target['image_coords']
            
            # Draw circle
            color = (0, 255, 0)  # Green for radar
            cv2.circle(result, (u, v), 8, color, -1)
            cv2.circle(result, (u, v), 10, color, 2)
            
            # Draw range
            text = f"{target['range_m']:.1f}m"
            cv2.putText(result, text, (u + 12, v), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                       
            # Draw velocity if available
            if abs(target['doppler_mps']) > 0.5:
                vel_text = f"{target['doppler_mps']:.1f}m/s"
                cv2.putText(result, vel_text, (u + 12, v + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 0), 1)
                           
        return result
        
    def get_stats(self) -> Dict:
        """Get radar statistics"""
        return {
            "raw_targets": len(self.raw_targets),
            "tracked_targets": len(self.tracked_targets),
            "fused_detections": len(self.fused_detections),
            "is_connected": self.socket is not None or not self.config.radar_ip
        }