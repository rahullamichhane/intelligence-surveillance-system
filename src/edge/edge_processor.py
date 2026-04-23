"""
Edge-Based Analytics Module
Provides ultra-low latency processing through on-device computation.
"""

import time
import threading
import queue
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable
from datetime import datetime
import numpy as np
import cv2
import yaml
from pathlib import Path


@dataclass
class EdgeConfig:
    """Configuration for edge processing"""
    # Processing
    skip_frames: int = 2  # Process every Nth frame
    detection_interval_ms: int = 100  # Min time between detections
    max_queue_size: int = 3
    
    # Resolution
    process_resolution: Tuple[int, int] = (640, 480)
    output_resolution: Tuple[int, int] = (1920, 1080)
    
    # Bandwidth
    jpeg_quality: int = 85
    send_results_only: bool = True  # Send only detections, not frames
    
    # Latency optimization
    enable_smart_skip: bool = True
    motion_threshold: int = 10  # Skip if motion < threshold
    adaptive_skip: bool = True  # Adjust skip based on FPS
    
    # Debug
    debug_timing: bool = False
    
    @classmethod
    def from_config(cls, config_path: str = "config/edge_config.yaml"):
        """Load configuration from YAML file"""
        path = Path(config_path)
        if not path.exists():
            return cls()
        
        with path.open("r") as f:
            config = yaml.safe_load(f) or {}
        
        edge_cfg = config.get("edge_processor", {})
        return cls(
            skip_frames=edge_cfg.get("skip_frames", 2),
            detection_interval_ms=edge_cfg.get("detection_interval_ms", 100),
            max_queue_size=edge_cfg.get("max_queue_size", 3),
            process_resolution=tuple(edge_cfg.get("process_resolution", [640, 480])),
            output_resolution=tuple(edge_cfg.get("output_resolution", [1920, 1080])),
            jpeg_quality=edge_cfg.get("jpeg_quality", 85),
            send_results_only=edge_cfg.get("send_results_only", True),
            enable_smart_skip=edge_cfg.get("enable_smart_skip", True),
            motion_threshold=edge_cfg.get("motion_threshold", 10),
            adaptive_skip=edge_cfg.get("adaptive_skip", True),
            debug_timing=edge_cfg.get("debug_timing", False)
        )


@dataclass
class ProcessingResult:
    """Result from edge processing"""
    detections: List[dict]
    timestamp: float
    frame_id: int
    processing_time_ms: float = 0
    skipped: bool = False
    frame: Optional[np.ndarray] = None


class MotionDetector:
    """Lightweight motion detection for smart frame skipping"""
    
    def __init__(self, threshold: int = 10):
        self.threshold = threshold
        self.prev_frame = None
        self.prev_gray = None
        
    def detect_motion(self, frame: np.ndarray) -> float:
        """Calculate motion score (0-100)"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (320, 240))
        
        if self.prev_gray is None:
            self.prev_gray = gray
            return 100.0
            
        diff = cv2.absdiff(self.prev_gray, gray)
        non_zero = np.count_nonzero(diff)
        total_pixels = diff.size
        
        motion_score = (non_zero / total_pixels) * 100
        self.prev_gray = gray
        
        return motion_score


class EdgeProcessor:
    """
    Edge-based processor for ultra-low latency analytics.
    Runs detection on frames captured from camera with smart skipping.
    """
    
    def __init__(self, detector_fn: Callable, config: Optional[EdgeConfig] = None):
        self.config = config or EdgeConfig()
        self.detector_fn = detector_fn  # Function that takes frame, returns detections
        
        # State
        self.frame_queue: queue.Queue = queue.Queue(maxsize=self.config.max_queue_size)
        self.result_buffer: deque = deque(maxlen=10)
        self.running = False
        
        # Timing
        self.last_detection_time = 0
        self.frame_count = 0
        self.processed_count = 0
        self.skip_count = 0
        
        # Motion detection
        self.motion_detector = MotionDetector(self.config.motion_threshold)
        
        # Threading
        self.capture_thread: Optional[threading.Thread] = None
        self.process_thread: Optional[threading.Thread] = None
        
        # Callbacks
        self.on_detection: Optional[Callable] = None
        
    def start(self, source):
        """Start edge processing"""
        self.running = True
        
        # Start capture thread
        self.capture_thread = threading.Thread(
            target=self._capture_loop,
            args=(source,),
            daemon=True
        )
        self.capture_thread.start()
        
        # Start processing thread
        self.process_thread = threading.Thread(
            target=self._process_loop,
            daemon=True
        )
        self.process_thread.start()
        
    def stop(self):
        """Stop edge processing"""
        self.running = False
        if self.capture_thread:
            self.capture_thread.join(timeout=2)
        if self.process_thread:
            self.process_thread.join(timeout=2)
            
    def _capture_loop(self, source):
        """Continuous frame capture"""
        if isinstance(source, int):
            cap = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)
        elif isinstance(source, str):
            if source.isdigit():
                cap = cv2.VideoCapture(int(source), cv2.CAP_AVFOUNDATION)
            else:
                cap = cv2.VideoCapture(source)
        else:
            return
            
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.output_resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.output_resolution[1])
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        while self.running:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.1)
                continue
                
            try:
                self.frame_queue.put_nowait((self.frame_count, frame))
                self.frame_count += 1
            except queue.Full:
                # Drop oldest frame
                try:
                    self.frame_queue.get_nowait()
                    self.frame_queue.put_nowait((self.frame_count, frame))
                    self.frame_count += 1
                except:
                    pass
                    
        cap.release()
        
    def _process_loop(self):
        """Process frames with smart skipping"""
        while self.running:
            try:
                frame_id, frame = self.frame_queue.get(timeout=1)
            except queue.Empty:
                continue
                
            # Check if we should skip this frame
            should_skip, skip_reason = self._should_skip_frame(frame, frame_id)
            
            if should_skip:
                self.skip_count += 1
                result = ProcessingResult(
                    detections=[],
                    timestamp=time.time(),
                    frame_id=frame_id,
                    skipped=True
                )
            else:
                # Process the frame
                start_time = time.time()
                
                # Resize for faster processing
                h, w = frame.shape[:2]
                if (w, h) != self.config.process_resolution:
                    processed_frame = cv2.resize(
                        frame, 
                        self.config.process_resolution
                    )
                else:
                    processed_frame = frame
                    
                # Run detection
                detections = self.detector_fn(processed_frame)
                
                # Scale detection coordinates back to original resolution
                scale_x = w / self.config.process_resolution[0]
                scale_y = h / self.config.process_resolution[1]
                for det in detections:
                    if 'bbox' in det:
                        bbox = det['bbox']
                        det['bbox'] = [
                            bbox[0] * scale_x,
                            bbox[1] * scale_y,
                            bbox[2] * scale_x,
                            bbox[3] * scale_y
                        ]
                
                processing_time = (time.time() - start_time) * 1000
                self.last_detection_time = time.time()
                self.processed_count += 1
                
                # Create result
                frame_to_send = frame if not self.config.send_results_only else None
                result = ProcessingResult(
                    detections=detections,
                    timestamp=time.time(),
                    frame_id=frame_id,
                    processing_time_ms=processing_time,
                    skipped=False,
                    frame=frame_to_send
                )
                
            # Store result
            self.result_buffer.append(result)
            
            # Callback
            if self.on_detection and not result.skipped:
                self.on_detection(result)
                
    def _should_skip_frame(self, frame: np.ndarray, frame_id: int) -> Tuple[bool, str]:
        """Determine if frame should be skipped"""
        current_time = time.time() * 1000
        
        # Time-based skip (detection interval)
        if current_time - self.last_detection_time < self.config.detection_interval_ms:
            return True, "interval"
            
        # Frame number skip
        if self.config.enable_smart_skip and frame_id % self.config.skip_frames != 0:
            return True, "frame_skip"
            
        # Motion-based skip (only skip if minimal motion)
        if self.config.enable_smart_skip:
            motion_score = self.motion_detector.detect_motion(frame)
            if motion_score < self.config.motion_threshold:
                return True, f"low_motion({motion_score:.1f})"
                
        return False, ""
        
    def get_latest_result(self) -> Optional[ProcessingResult]:
        """Get the most recent processing result"""
        if self.result_buffer:
            return self.result_buffer[-1]
        return None
    
    def get_stats(self) -> Dict:
        """Get processing statistics"""
        total = self.processed_count + self.skip_count
        skip_rate = (self.skip_count / total * 100) if total > 0 else 0
        process_rate = (self.processed_count / total * 100) if total > 0 else 0
        
        return {
            "frame_count": self.frame_count,
            "processed": self.processed_count,
            "skipped": self.skip_count,
            "skip_rate": f"{skip_rate:.1f}%",
            "process_rate": f"{process_rate:.1f}%",
            "last_detection_ms": self.result_buffer[-1].processing_time_ms if self.result_buffer else 0
        }


class MultiEdgeManager:
    """
    Manages multiple edge devices/cameras.
    Coordinates distributed processing and tracking.
    """
    
    def __init__(self):
        self.edge_devices: Dict[str, EdgeProcessor] = {}
        self.camera_configs: Dict[str, dict] = {}
        
    def add_camera(self, camera_id: str, source, config: Optional[EdgeConfig] = None):
        """Add a camera/edge device"""
        self.camera_configs[camera_id] = {
            "source": source,
            "config": config or EdgeConfig(),
            "added_at": datetime.now()
        }
        
    def start_all(self, detector_fn: Callable):
        """Start all edge devices"""
        for camera_id, cfg in self.camera_configs.items():
            processor = EdgeProcessor(
                detector_fn=detector_fn,
                config=cfg["config"]
            )
            processor.start(cfg["source"])
            self.edge_devices[camera_id] = processor
            
    def stop_all(self):
        """Stop all edge devices"""
        for processor in self.edge_devices.values():
            processor.stop()
            
    def get_all_results(self) -> Dict[str, ProcessingResult]:
        """Get results from all devices"""
        results = {}
        for camera_id, processor in self.edge_devices.items():
            result = processor.get_latest_result()
            if result:
                results[camera_id] = result
        return results
    
    def get_stats(self) -> Dict:
        """Get stats from all devices"""
        stats = {}
        for camera_id, processor in self.edge_devices.items():
            stats[camera_id] = processor.get_stats()
        return stats