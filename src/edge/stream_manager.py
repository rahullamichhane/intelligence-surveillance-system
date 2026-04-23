"""
Stream Manager for Edge Devices
Handles RTSP/HTTP camera streams with health monitoring.
"""

import time
import threading
import queue
import socket
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable
from datetime import datetime, timedelta
import numpy as np
import cv2


@dataclass
class StreamConfig:
    """Configuration for a camera stream"""
    # Connection
    rtsp_url: str = ""
    http_url: str = ""
    fallback_urls: List[str] = field(default_factory=list)
    
    # Reconnection
    max_retries: int = 5
    retry_delay_seconds: float = 2.0
    health_check_interval_seconds: int = 30
    
    # Buffering
    buffer_size: int = 2  # Keep only latest frames
    
    # Resolution
    target_width: int = 1920
    target_height: int = 1080
    
    # Bandwidth
    bitrate_kbps: int = 2000  # Target bitrate
    
    # Authentication
    username: str = ""
    password: str = ""


@dataclass
class StreamHealth:
    """Health status of a stream"""
    camera_id: str
    is_connected: bool = False
    fps: float = 0.0
    avg_latency_ms: float = 0.0
    dropped_frames: int = 0
    last_frame_time: Optional[float] = None
    last_error: str = ""
    reconnections: int = 0


class StreamManager:
    """
    Manages camera streams with health monitoring and auto-reconnection.
    """
    
    def __init__(self):
        self.streams: Dict[str, dict] = {}
        self.health_status: Dict[str, StreamHealth] = {}
        self.running = False
        
        # Threading
        self.health_thread: Optional[threading.Thread] = None
        
    def add_stream(self, camera_id: str, config: StreamConfig) -> bool:
        """Add a camera stream"""
        # Determine URL
        url = config.rtsp_url or config.http_url
        if not url and config.fallback_urls:
            url = config.fallback_urls[0]
            
        if not url:
            return False
            
        # Add auth to URL if provided
        if config.username and config.password:
            if "://" in url:
                parts = url.split("://", 1)
                url = f"{parts[0]}://{config.username}:{config.password}@{parts[1]}"
                
        self.streams[camera_id] = {
            "config": config,
            "url": url,
            "cap": None,
            "added_at": datetime.now()
        }
        
        self.health_status[camera_id] = StreamHealth(camera_id=camera_id)
        
        return True
        
    def connect(self, camera_id: str) -> bool:
        """Connect to a stream"""
        if camera_id not in self.streams:
            return False
            
        stream = self.streams[camera_id]
        config = stream["config"]
        url = stream["url"]
        
        # Close existing connection
        if stream["cap"]:
            stream["cap"].release()
            
        # Try to connect
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        
        # Try RTSP_TCP if FFMPEG default fails
        if not cap.isOpened():
            rtsp_url = url.replace("rtsp://", "rtsp://", 1)
            cap = cv2.VideoCapture(rtsp_url)
            
        if not cap.isOpened():
            # Try HTTP
            if config.http_url:
                cap = cv2.VideoCapture(config.http_url)
                
        if not cap.isOpened():
            self.health_status[camera_id].last_error = "Failed to connect"
            return False
            
        # Configure
        cap.set(cv2.CAP_PROP_BUFFERSIZE, config.buffer_size)
        if config.target_width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.target_width)
        if config.target_height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.target_height)
            
        stream["cap"] = cap
        self.health_status[camera_id].is_connected = True
        self.health_status[camera_id].last_error = ""
        
        return True
        
    def disconnect(self, camera_id: str):
        """Disconnect a stream"""
        if camera_id in self.streams:
            if self.streams[camera_id]["cap"]:
                self.streams[camera_id]["cap"].release()
                self.streams[camera_id]["cap"] = None
            self.health_status[camera_id].is_connected = False
            
    def read_frame(self, camera_id: str) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a frame from stream"""
        if camera_id not in self.streams:
            return False, None
            
        cap = self.streams[camera_id]["cap"]
        if not cap or not cap.isOpened():
            return False, None
            
        ret, frame = cap.read()
        
        if ret:
            self.health_status[camera_id].last_frame_time = time.time()
            self._update_fps(camera_id)
        else:
            self.health_status[camera_id].dropped_frames += 1
            
        return ret, frame
        
    def _update_fps(self, camera_id: str):
        """Update FPS calculation"""
        health = self.health_status[camera_id]
        current_time = time.time()
        
        if not hasattr(self, '_last_fps_update'):
            self._last_fps_update = {}
            
        if camera_id not in self._last_fps_update:
            self._last_fps_update[camera_id] = {
                'time': current_time,
                'count': 0
            }
            
        stats = self._last_fps_update[camera_id]
        stats['count'] += 1
        
        elapsed = current_time - stats['time']
        if elapsed >= 1.0:
            health.fps = stats['count'] / elapsed
            stats['time'] = current_time
            stats['count'] = 0
            
    def reconnect(self, camera_id: str) -> bool:
        """Reconnect to a stream"""
        if camera_id not in self.streams:
            return False
            
        config = self.streams[camera_id]["config"]
        health = self.health_status[camera_id]
        
        for attempt in range(config.max_retries):
            print(f"  Reconnecting to {camera_id} (attempt {attempt + 1}/{config.max_retries})...")
            
            if self.connect(camera_id):
                health.reconnections += 1
                print(f"  Reconnected to {camera_id}")
                return True
                
            time.sleep(config.retry_delay_seconds)
            
        health.last_error = f"Failed after {config.max_retries} attempts"
        return False
        
    def start_health_monitoring(self):
        """Start health monitoring thread"""
        self.running = True
        self.health_thread = threading.Thread(
            target=self._health_monitor_loop,
            daemon=True
        )
        self.health_thread.start()
        
    def stop_health_monitoring(self):
        """Stop health monitoring"""
        self.running = False
        if self.health_thread:
            self.health_thread.join(timeout=2)
            
    def _health_monitor_loop(self):
        """Monitor stream health"""
        while self.running:
            for camera_id, health in self.health_status.items():
                if not health.is_connected:
                    continue
                    
                config = self.streams[camera_id]["config"]
                
                # Check if stream is still alive
                if health.last_frame_time:
                    elapsed = time.time() - health.last_frame_time
                    if elapsed > config.health_check_interval_seconds:
                        # Try to reconnect
                        print(f"  Stream {camera_id} seems stuck, reconnecting...")
                        self.reconnect(camera_id)
                        
            time.sleep(5)
            
    def get_health(self, camera_id: str) -> Optional[StreamHealth]:
        """Get health status for a camera"""
        return self.health_status.get(camera_id)
        
    def get_all_health(self) -> Dict[str, StreamHealth]:
        """Get all health statuses"""
        return self.health_status.copy()
        
    def close_all(self):
        """Close all streams"""
        for camera_id in list(self.streams.keys()):
            self.disconnect(camera_id)


class AdaptiveStreamManager(StreamManager):
    """
    Stream manager with adaptive quality based on network conditions.
    """
    
    def __init__(self):
        super().__init__()
        self.quality_levels = {
            "high": {"width": 1920, "height": 1080, "bitrate": 2000},
            "medium": {"width": 1280, "height": 720, "bitrate": 1000},
            "low": {"width": 854, "height": 480, "bitrate": 500},
            "ultra_low": {"width": 640, "height": 360, "bitrate": 250}
        }
        self.current_quality = "high"
        
    def adjust_quality(self, camera_id: str, health: StreamHealth):
        """Adjust stream quality based on health"""
        if camera_id not in self.streams:
            return
            
        config = self.streams[camera_id]["config"]
        
        # Determine quality level
        if health.avg_latency_ms > 500 or health.fps < 15:
            new_quality = "ultra_low"
        elif health.avg_latency_ms > 200 or health.fps < 25:
            new_quality = "low"
        elif health.avg_latency_ms > 100 or health.fps < 28:
            new_quality = "medium"
        else:
            new_quality = "high"
            
        if new_quality != self.current_quality:
            self.current_quality = new_quality
            quality = self.quality_levels[new_quality]
            config.target_width = quality["width"]
            config.target_height = quality["height"]
            config.bitrate_kbps = quality["bitrate"]
            
            # Reconnect with new settings
            if health.is_connected:
                self.reconnect(camera_id)
                
            print(f"  Adjusted quality to {new_quality} for {camera_id}")