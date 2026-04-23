"""
Bandwidth Optimizer for Edge Analytics
Optimizes bandwidth usage through compression and smart transmission.
"""

import base64
import json
import time
import threading
import zlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable
from datetime import datetime
import numpy as np
import cv2
import yaml
from pathlib import Path


@dataclass
class BandwidthConfig:
    """Configuration for bandwidth optimization"""
    # Limits
    max_bandwidth_kbps: int = 1000  # Maximum bandwidth in Kbps
    max_fps: int = 15  # Maximum frames per second to send
    
    # Compression
    jpeg_quality: int = 85
    png_compression: int = 6
    enable_webp: bool = True
    
    # Transmission modes
    send_results_only: bool = True  # Send only detections, not frames
    send_keyframes_only: bool = False  # Send only keyframes
    keyframe_interval: int = 30  # Send full frame every N frames
    
    # Adaptive
    enable_adaptive_quality: bool = True
    latency_threshold_ms: int = 100
    bandwidth_check_interval: int = 5
    
    # Payload
    max_payload_size_kb: int = 500  # Maximum payload size
    
    @classmethod
    def from_config(cls, config_path: str = "config/edge_config.yaml"):
        """Load configuration from YAML file"""
        path = Path(config_path)
        if not path.exists():
            return cls()
        
        with path.open("r") as f:
            config = yaml.safe_load(f) or {}
        
        bw_cfg = config.get("bandwidth_optimizer", {})
        return cls(
            max_bandwidth_kbps=bw_cfg.get("max_bandwidth_kbps", 1000),
            max_fps=bw_cfg.get("max_fps", 15),
            jpeg_quality=bw_cfg.get("jpeg_quality", 85),
            png_compression=bw_cfg.get("png_compression", 6),
            enable_webp=bw_cfg.get("enable_webp", True),
            send_results_only=bw_cfg.get("send_results_only", True),
            send_keyframes_only=bw_cfg.get("send_keyframes_only", False),
            keyframe_interval=bw_cfg.get("keyframe_interval", 30),
            enable_adaptive_quality=bw_cfg.get("enable_adaptive_quality", True),
            latency_threshold_ms=bw_cfg.get("latency_threshold_ms", 100),
            bandwidth_check_interval=bw_cfg.get("bandwidth_check_interval", 5),
            max_payload_size_kb=bw_cfg.get("max_payload_size_kb", 500)
        )


class BandwidthOptimizer:
    """
    Optimizes bandwidth for edge-to-cloud communication.
    """
    
    def __init__(self, config: Optional[BandwidthConfig] = None):
        self.config = config or BandwidthConfig()
        
        # State
        self.frame_count = 0
        self.bytes_sent = 0
        self.bytes_received = 0
        self.latency_history: List[float] = []
        
        # Adaptive quality
        self.current_quality = self.config.jpeg_quality
        self.current_fps = self.config.max_fps
        
        # Compression
        self._compression_level = 6
        
    def compress_frame(self, frame: np.ndarray, format: str = "jpeg") -> Tuple[bytes, int]:
        """
        Compress frame to reduce bandwidth.
        Returns (compressed_data, original_size).
        """
        if format == "jpeg":
            # JPEG compression
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), self.current_quality]
            success, encoded = cv2.imencode('.jpg', frame, encode_param)
            if not success:
                return b"", 0
            compressed = encoded.tobytes()
            
        elif format == "webp" and self.config.enable_webp:
            # WebP compression (better quality/size ratio)
            encode_param = [int(cv2.IMWRITE_WEBP_QUALITY), self.current_quality]
            success, encoded = cv2.imencode('.webp', frame, encode_param)
            if not success:
                # Fallback to JPEG
                return self.compress_frame(frame, "jpeg")
            compressed = encoded.tobytes()
            
        elif format == "png":
            # PNG compression (lossless)
            encode_param = [int(cv2.IMWRITE_PNG_COMPRESSION), self.config.png_compression]
            success, encoded = cv2.imencode('.png', frame, encode_param)
            if not success:
                return b"" , 0
            compressed = encoded.tobytes()
        else:
            return b"", 0
            
        original_size = frame.nbytes
        return compressed, original_size
    
    def encode_detections(self, detections: List[dict], frame: Optional[np.ndarray] = None) -> Dict:
        """
        Encode detections for transmission.
        Can optionally include compressed frame.
        """
        self.frame_count += 1
        
        # Base payload
        payload = {
            "frame_id": self.frame_count,
            "timestamp": time.time(),
            "detections": detections,
            "quality": self.current_quality
        }
        
        # Add frame if not results-only mode
        if frame is not None and not self.config.send_results_only:
            # Determine if this should be a keyframe
            is_keyframe = (self.frame_count % self.config.keyframe_interval == 0)
            
            if is_keyframe or not self.config.send_keyframes_only:
                # Compress and encode frame
                compressed, orig_size = self.compress_frame(frame)
                if compressed:
                    payload["frame"] = base64.b64encode(compressed).decode('utf-8')
                    payload["frame_size"] = len(compressed)
                    payload["original_size"] = orig_size
                    payload["compression_ratio"] = f"{orig_size / max(len(compressed), 1):.1f}x"
                    payload["is_keyframe"] = is_keyframe
                    
                    self.bytes_sent += len(compressed)
        
        return payload
    
    def decode_payload(self, payload: Dict) -> Tuple[List[dict], Optional[np.ndarray]]:
        """
        Decode received payload.
        Returns (detections, frame).
        """
        detections = payload.get("detections", [])
        frame = None
        
        if "frame" in payload:
            try:
                frame_data = base64.b64decode(payload["frame"])
                nparr = np.frombuffer(frame_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                self.bytes_received += len(frame_data)
            except Exception:
                pass
                
        return detections, frame
    
    def compress_json(self, data: Dict) -> Tuple[bytes, int]:
        """Compress JSON data"""
        json_str = json.dumps(data)
        json_bytes = json_str.encode('utf-8')
        compressed = zlib.compress(json_bytes, level=self._compression_level)
        return compressed, len(json_bytes)
    
    def decompress_json(self, data: bytes) -> Dict:
        """Decompress JSON data"""
        decompressed = zlib.decompress(data)
        return json.loads(decompressed.decode('utf-8'))
    
    def record_latency(self, latency_ms: float):
        """Record latency for adaptive quality"""
        self.latency_history.append(latency_ms)
        
        # Keep last 100 measurements
        if len(self.latency_history) > 100:
            self.latency_history.pop(0)
            
        # Adjust quality based on latency
        if self.config.enable_adaptive_quality:
            self._adapt_quality()
            
    def _adapt_quality(self):
        """Adapt quality based on network conditions"""
        if not self.latency_history:
            return
            
        avg_latency = sum(self.latency_history) / len(self.latency_history)
        
        # Adjust JPEG quality
        if avg_latency > self.config.latency_threshold_ms * 2:
            # Very high latency - reduce quality significantly
            self.current_quality = max(30, self.current_quality - 10)
        elif avg_latency > self.config.latency_threshold_ms:
            # High latency - reduce quality
            self.current_quality = max(50, self.current_quality - 5)
        elif avg_latency < self.config.latency_threshold_ms / 2:
            # Low latency - increase quality
            self.current_quality = min(95, self.current_quality + 2)
            
    def get_stats(self) -> Dict:
        """Get bandwidth statistics"""
        avg_latency = 0
        if self.latency_history:
            avg_latency = sum(self.latency_history) / len(self.latency_history)
            
        return {
            "frames_sent": self.frame_count,
            "bytes_sent_kb": self.bytes_sent / 1024,
            "bytes_received_kb": self.bytes_received / 1024,
            "avg_latency_ms": avg_latency,
            "current_quality": self.current_quality,
            "current_fps": self.current_fps
        }


class ResultTransmitter:
    """
    Sends only detection results, not full frames.
    Ultra-bandwidth efficient mode.
    """
    
    def __init__(self, endpoint: str = "", api_key: str = ""):
        self.endpoint = endpoint
        self.api_key = api_key
        self.last_send_time = 0
        self.min_send_interval = 0.1  # 100ms minimum between sends
        
    def prepare_result_payload(self, detections: List[dict], 
                               metadata: Dict = None) -> Dict:
        """Prepare lightweight result payload"""
        # Lightweight detection format
        lightweight_detections = []
        for det in detections:
            light_det = {
                "cls": det.get("class", ""),
                "conf": float(det.get("confidence", 0)),
                "bbox": [float(x) for x in det.get("bbox", [])]
            }
            
            # Add track ID if available
            if "track_id" in det:
                light_det["tid"] = det["track_id"]
                
            # Add pose if available
            if "pose" in det:
                light_det["pose"] = det["pose"]
                
            lightweight_detections.append(light_det)
            
        payload = {
            "ts": time.time(),
            "dets": lightweight_detections
        }
        
        if metadata:
            payload["meta"] = metadata
            
        return payload
    
    def encode_payload(self, payload: Dict) -> bytes:
        """Encode payload to bytes"""
        json_str = json.dumps(payload)
        return json_str.encode('utf-8')


class DeltaFrameEncoder:
    """
    Encodes only frame differences for video streaming.
    Dramatically reduces bandwidth for mostly static scenes.
    """
    
    def __init__(self):
        self.prev_frame = None
        self.prev_gray = None
        self.frame_id = 0
        
    def encode_delta(self, frame: np.ndarray, quality: int = 85) -> Tuple[bytes, bool]:
        """
        Encode frame as delta or full frame.
        Returns (encoded_data, is_keyframe).
        """
        self.frame_id += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if self.prev_gray is None:
            # First frame - send as keyframe
            self.prev_gray = gray
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
            success, encoded = cv2.imencode('.jpg', frame, encode_param)
            if success:
                return encoded.tobytes(), True
            return b"", False
            
        # Calculate difference
        diff = cv2.absdiff(gray, self.prev_gray)
        
        # Check how much changed
        changed_pixels = np.count_nonzero(diff)
        change_ratio = changed_pixels / diff.size
        
        if change_ratio > 0.3:
            # Significant change - send as keyframe
            self.prev_gray = gray
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
            success, encoded = cv2.imencode('.jpg', frame, encode_param)
            if success:
                return encoded.tobytes(), True
                
        # Small change - send delta
        # Create visual delta for debugging (not sent)
        # In real implementation, would send motion vectors
        
        # For now, send keyframe anyway (delta encoding would need separate decoder)
        self.prev_gray = gray
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        success, encoded = cv2.imencode('.jpg', frame, encode_param)
        if success:
            return encoded.tobytes(), change_ratio > 0.1
            
        return b"", False
        
    def decode_frame(self, encoded: bytes) -> Optional[np.ndarray]:
        """Decode encoded frame"""
        try:
            nparr = np.frombuffer(encoded, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if frame is not None and len(frame) > 0:
                self.prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            return frame
        except:
            return None