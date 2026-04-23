"""
Multi-Camera Manager with Grid View
Supports multiple camera streams with real-time grid display
"""
import cv2
import threading
import time
import numpy as np
from typing import Dict, List, Optional, Callable
from collections import deque
import logging

logger = logging.getLogger(__name__)


class CameraStream:
    """Individual camera stream handler"""
    
    def __init__(self, camera_id: str, source, name: str = None):
        self.camera_id = camera_id
        self.source = source
        self.name = name or f"Camera {camera_id}"
        self.capture = None
        self.frame = None
        self.running = False
        self.fps = 0
        self.frame_count = 0
        self.last_fps_time = time.time()
        self.width = 0
        self.height = 0
        self.error = None
        self.lock = threading.Lock()
        
    def start(self):
        """Start the camera stream in a separate thread"""
        if self.running:
            return
            
        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        
    def _capture_loop(self):
        """Continuous capture loop"""
        try:
            # Handle different source types
            if isinstance(self.source, int):
                self.capture = cv2.VideoCapture(self.source, cv2.CAP_AVFOUNDATION)
            else:
                self.capture = cv2.VideoCapture(self.source)
                
            if not self.capture.isOpened():
                self.error = f"Failed to open {self.source}"
                self.running = False
                return
                
            self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            while self.running:
                ret, frame = self.capture.read()
                if not ret:
                    self.error = "Frame read error"
                    time.sleep(0.1)
                    continue
                    
                with self.lock:
                    self.frame = frame.copy()
                    self.frame_count += 1
                    
                # Calculate FPS every second
                current_time = time.time()
                if current_time - self.last_fps_time >= 1.0:
                    self.fps = self.frame_count / (current_time - self.last_fps_time)
                    self.frame_count = 0
                    self.last_fps_time = current_time
                    
        except Exception as e:
            self.error = str(e)
            logger.error(f"Camera {self.camera_id} error: {e}")
        finally:
            self.running = False
            
    def get_frame(self) -> Optional[np.ndarray]:
        """Get current frame"""
        with self.lock:
            return self.frame.copy() if self.frame is not None else None
            
    def stop(self):
        """Stop the camera stream"""
        self.running = False
        if self.capture:
            self.capture.release()


class CameraManager:
    """Manages multiple camera streams with grid view"""
    
    def __init__(self, max_cameras: int = 4):
        self.max_cameras = max_cameras
        self.cameras: Dict[str, CameraStream] = {}
        self.active_camera: Optional[str] = None
        self.grid_layout = self._calculate_grid(max_cameras)
        self.callbacks: Dict[str, List[Callable]] = {
            'frame': [],
            'error': [],
            'motion': []
        }
        self.motion_history: Dict[str, deque] = {}
        
    def _calculate_grid(self, n: int) -> tuple:
        """Calculate optimal grid dimensions"""
        if n == 1:
            return (1, 1)
        elif n == 2:
            return (1, 2)
        elif n <= 4:
            return (2, 2)
        elif n <= 6:
            return (2, 3)
        elif n <= 9:
            return (3, 3)
        else:
            cols = int(np.ceil(np.sqrt(n)))
            return (int(np.ceil(n / cols)), cols)
    
    def add_camera(self, camera_id: str, source, name: str = None) -> bool:
        """Add a camera to the manager"""
        if len(self.cameras) >= self.max_cameras:
            logger.warning(f"Max cameras ({self.max_cameras}) reached")
            return False
            
        if camera_id in self.cameras:
            logger.warning(f"Camera {camera_id} already exists")
            return False
            
        camera = CameraStream(camera_id, source, name)
        self.cameras[camera_id] = camera
        self.motion_history[camera_id] = deque(maxlen=30)
        camera.start()
        
        # Set first camera as active
        if self.active_camera is None:
            self.active_camera = camera_id
            
        return True
    
    def remove_camera(self, camera_id: str):
        """Remove a camera from the manager"""
        if camera_id in self.cameras:
            self.cameras[camera_id].stop()
            del self.cameras[camera_id]
            if self.active_camera == camera_id:
                self.active_camera = next(iter(self.cameras), None)
                
    def get_frame(self, camera_id: str) -> Optional[np.ndarray]:
        """Get frame from specific camera"""
        if camera_id in self.cameras:
            return self.cameras[camera_id].get_frame()
        return None
    
    def get_all_frames(self) -> Dict[str, np.ndarray]:
        """Get frames from all cameras"""
        frames = {}
        for camera_id, camera in self.cameras.items():
            frame = camera.get_frame()
            if frame is not None:
                frames[camera_id] = frame
        return frames
    
    def get_grid_view(self, target_size: tuple = None) -> Optional[np.ndarray]:
        """Create grid view of all camera streams"""
        if not self.cameras:
            return None
            
        frames = self.get_all_frames()
        if not frames:
            return None
            
        rows, cols = self.grid_layout
        
        # Resize frames to target size
        if target_size is None:
            target_size = (320, 240)
            
        resized = {}
        for camera_id, frame in frames.items():
            resized[camera_id] = cv2.resize(frame, target_size)
            
        # Create grid
        grid_rows = []
        for row_idx in range(rows):
            row_frames = []
            for col_idx in range(cols):
                idx = row_idx * cols + col_idx
                if idx < len(frames):
                    camera_ids = list(resized.keys())
                    if idx < len(camera_ids):
                        frame = resized[camera_ids[idx]]
                        # Add camera label
                        frame = self._add_camera_overlay(frame, camera_ids[idx])
                        row_frames.append(frame)
                    else:
                        row_frames.append(np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8))
                else:
                    row_frames.append(np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8))
                    
            if row_frames:
                grid_rows.append(np.hstack(row_frames))
                
        if grid_rows:
            return np.vstack(grid_rows)
        return None
    
    def _add_camera_overlay(self, frame: np.ndarray, camera_id: str) -> np.ndarray:
        """Add camera info overlay"""
        camera = self.cameras.get(camera_id)
        if camera is None:
            return frame
            
        h, w = frame.shape[:2]
        
        # Background for text
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 35), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
        
        # Camera name
        cv2.putText(frame, camera.name, (5, 22), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # FPS
        fps_text = f"{camera.fps:.1f} FPS"
        cv2.putText(frame, fps_text, (w - 70, 22), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0) if camera.fps > 20 else (0, 0, 255), 1)
        
        # Error indicator
        if camera.error:
            cv2.putText(frame, "ERROR", (w // 2 - 25, 22), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
        return frame
    
    def set_active_camera(self, camera_id: str):
        """Set the active (focused) camera"""
        if camera_id in self.cameras:
            self.active_camera = camera_id
            
    def get_active_frame(self) -> Optional[np.ndarray]:
        """Get frame from active camera"""
        if self.active_camera:
            return self.get_frame(self.active_camera)
        return None
    
    def detect_motion(self, camera_id: str, threshold: int = 25) -> bool:
        """Simple motion detection"""
        frame = self.get_frame(camera_id)
        if frame is None:
            return False
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        
        history = self.motion_history.get(camera_id)
        if history is None:
            history = deque(maxlen=30)
            self.motion_history[camera_id] = history
            
        if history:
            prev_frame = history[-1]
            if prev_frame.shape == gray.shape:
                diff = cv2.absdiff(prev_frame, gray)
                thresh = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)[1]
                motion_pixels = cv2.countNonZero(thresh)
                return motion_pixels > 1000
                
        history.append(gray)
        return False
    
    def get_camera_info(self, camera_id: str) -> dict:
        """Get camera information"""
        if camera_id in self.cameras:
            camera = self.cameras[camera_id]
            return {
                'id': camera_id,
                'name': camera.name,
                'source': camera.source,
                'running': camera.running,
                'fps': camera.fps,
                'resolution': (camera.width, camera.height),
                'error': camera.error
            }
        return {}
    
    def get_all_camera_info(self) -> List[dict]:
        """Get info for all cameras"""
        return [self.get_camera_info(cam_id) for cam_id in self.cameras.keys()]
    
    def stop_all(self):
        """Stop all cameras"""
        for camera in self.cameras.values():
            camera.stop()
        self.cameras.clear()