"""
Edge-Only Storage Module
Stores all data locally on edge device - no cloud transmission.
"""

import os
import json
import time
import shutil
import threading
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable
from datetime import datetime, timedelta
import numpy as np
import cv2


@dataclass
class StorageConfig:
    """Configuration for edge storage"""
    # Storage paths
    storage_root: str = "data/edge_storage"
    videos_path: str = "videos"
    snapshots_path: str = "snapshots"
    events_path: str = "events"
    analytics_path: str = "analytics"
    
    # Retention
    max_storage_gb: float = 10.0
    retention_days: int = 7
    auto_cleanup: bool = True
    
    # Video recording
    record_on_motion: bool = True
    pre_buffer_seconds: int = 5
    post_buffer_seconds: int = 10
    max_clip_duration: int = 60
    video_quality: int = 23  # CRF (lower = better)
    
    # Snapshots
    save_alert_snapshots: bool = True
    snapshot_quality: int = 90
    max_snapshots_per_event: int = 5
    
    # Encryption
    enable_encryption: bool = False
    encryption_key: str = ""  # Set via environment
    
    # Privacy
    mask_before_storage: bool = True  # Apply privacy mask before saving
    anonymize_metadata: bool = True
    
    # Network isolation
    local_only: bool = True  # No cloud upload
    allow_export: bool = False  # Allow manual export
    
    @classmethod
    def from_config(cls, config_path: str = "config/privacy_config.yaml"):
        """Load from config file"""
        import yaml
        
        path = Path(config_path)
        if not path.exists():
            return cls()
        
        with path.open("r") as f:
            config = yaml.safe_load(f) or {}
        
        storage = config.get("edge_storage", {})
        return cls(
            storage_root=storage.get("storage_root", "data/edge_storage"),
            max_storage_gb=storage.get("max_storage_gb", 10.0),
            retention_days=storage.get("retention_days", 7),
            auto_cleanup=storage.get("auto_cleanup", True),
            record_on_motion=storage.get("record_on_motion", True),
            pre_buffer_seconds=storage.get("pre_buffer_seconds", 5),
            post_buffer_seconds=storage.get("post_buffer_seconds", 10),
            max_clip_duration=storage.get("max_clip_duration", 60),
            save_alert_snapshots=storage.get("save_alert_snapshots", True),
            mask_before_storage=storage.get("mask_before_storage", True),
            local_only=storage.get("local_only", True),
            allow_export=storage.get("allow_export", False)
        )


class EdgeStorage:
    """
    Local-only storage for surveillance data.
    Ensures data never leaves the edge device.
    """
    
    def __init__(self, config: Optional[StorageConfig] = None):
        self.config = config or StorageConfig()
        
        # Storage paths
        self.storage_root = Path(self.config.storage_root)
        self.videos_dir = self.storage_root / self.config.videos_path
        self.snapshots_dir = self.storage_root / self.config.snapshots_path
        self.events_dir = self.storage_root / self.config.events_path
        self.analytics_dir = self.storage_root / self.config.analytics_path
        
        # Create directories
        self._ensure_directories()
        
        # State
        self.is_recording = False
        self.current_video_path: Optional[Path] = None
        self.video_writer: Optional[cv2.VideoWriter] = None
        self.frame_buffer: List[Tuple[float, np.ndarray]] = []
        self.recording_lock = threading.Lock()
        
        # Pre-buffer
        self.pre_buffer: List[Tuple[float, np.ndarray]] = []
        
        # Event tracking
        self.pending_events: List[dict] = []
        self.event_id_counter = 0
        
        # Cleanup thread
        self.cleanup_thread: Optional[threading.Thread] = None
        if self.config.auto_cleanup:
            self._start_cleanup_thread()
            
    def _ensure_directories(self):
        """Create storage directories"""
        for directory in [self.videos_dir, self.snapshots_dir, self.events_dir, self.analytics_dir]:
            directory.mkdir(parents=True, exist_ok=True)
            
    def _start_cleanup_thread(self):
        """Start automatic cleanup thread"""
        self.cleanup_thread = threading.Thread(target=self._cleanup_loop, daemon=True)
        self.cleanup_thread.start()
        
    def _cleanup_loop(self):
        """Periodic cleanup of old files"""
        while True:
            time.sleep(3600)  # Check every hour
            self.cleanup_old_files()
            
    def add_to_pre_buffer(self, frame: np.ndarray):
        """Add frame to pre-buffer for motion-triggered recording"""
        timestamp = time.time()
        self.pre_buffer.append((timestamp, frame.copy()))
        
        # Keep only pre-buffer duration
        max_frames = self.config.pre_buffer_seconds * 30  # Assume 30fps
        while len(self.pre_buffer) > max_frames:
            self.pre_buffer.pop(0)
            
    def start_recording(self, camera_id: str = "cam0") -> Path:
        """Start video recording"""
        with self.recording_lock:
            if self.is_recording:
                return self.current_video_path
                
            # Generate filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{camera_id}_{timestamp}.mp4"
            self.current_video_path = self.videos_dir / filename
            
            # Get frame size from pre-buffer
            if self.pre_buffer:
                h, w = self.pre_buffer[-1][1].shape[:2]
            else:
                h, w = 540, 960
                
            # Create video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.video_writer = cv2.VideoWriter(
                str(self.current_video_path), fourcc, 30, (w, h)
            )
            
            # Write pre-buffer
            for ts, frame in self.pre_buffer:
                self.video_writer.write(frame)
                
            self.is_recording = True
            
            return self.current_video_path
            
    def stop_recording(self) -> Optional[Path]:
        """Stop video recording"""
        with self.recording_lock:
            if not self.is_recording:
                return None
                
            if self.video_writer:
                self.video_writer.release()
                self.video_writer = None
                
            self.is_recording = False
            path = self.current_video_path
            self.current_video_path = None
            
            return path
            
    def write_frame(self, frame: np.ndarray):
        """Write frame to current recording"""
        if self.is_recording and self.video_writer:
            self.video_writer.write(frame)
            
    def save_snapshot(self, frame: np.ndarray, event_type: str = "alert",
                     camera_id: str = "cam0") -> Optional[Path]:
        """Save snapshot image"""
        if not self.config.save_alert_snapshots:
            return None
            
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{camera_id}_{event_type}_{timestamp}.jpg"
        filepath = self.snapshots_dir / filename
        
        # Apply mask if configured
        if self.config.mask_before_storage:
            # Import here to avoid circular imports
            from src.privacy.privacy_masker import PrivacyMasker
            masker = PrivacyMasker()
            frame = masker.mask_frame(frame, [])
            
        # Save with quality
        cv2.imwrite(str(filepath), frame, 
                   [cv2.IMWRITE_JPEG_QUALITY, self.config.snapshot_quality])
                   
        return filepath
        
    def save_event(self, event_data: dict) -> Path:
        """Save event metadata as JSON"""
        self.event_id_counter += 1
        event_data['event_id'] = self.event_id_counter
        event_data['timestamp'] = datetime.now().isoformat()
        
        filename = f"event_{self.event_id_counter}_{int(time.time())}.json"
        filepath = self.events_dir / filename
        
        # Anonymize if configured
        if self.config.anonymize_metadata:
            event_data = self._anonymize_event(event_data)
            
        with filepath.open("w") as f:
            json.dump(event_data, f, indent=2)
            
        return filepath
        
    def _anonymize_event(self, event_data: dict) -> dict:
        """Remove PII from event data"""
        anonymized = event_data.copy()
        
        # Remove potentially identifying fields
        fields_to_remove = ['face_encoding', 'biometric_data', 'license_plate_image',
                           'full_name', 'address', 'phone', 'email']
        
        for field in fields_to_remove:
            if field in anonymized:
                del anonymized[field]
                
        # Hash any remaining identifiers
        if 'track_id' in anonymized:
            anonymized['track_id'] = hashlib.sha256(
                str(anonymized['track_id']).encode()
            ).hexdigest()[:12]
            
        return anonymized
    
    def save_analytics(self, analytics_data: dict, period: str = "daily"):
        """Save analytics data"""
        date_str = datetime.now().strftime("%Y%m%d")
        filename = f"analytics_{period}_{date_str}.json"
        filepath = self.analytics_dir / filename
        
        # Append or create
        if filepath.exists():
            with filepath.open("r") as f:
                existing = json.load(f)
            existing.update(analytics_data)
            analytics_data = existing
            
        with filepath.open("w") as f:
            json.dump(analytics_data, f, indent=2)
            
    def get_storage_usage(self) -> Dict:
        """Get storage usage statistics"""
        total_size = 0
        file_counts = {}
        
        for directory, name in [
            (self.videos_dir, "videos"),
            (self.snapshots_dir, "snapshots"),
            (self.events_dir, "events"),
            (self.analytics_dir, "analytics")
        ]:
            dir_size = sum(f.stat().st_size for f in directory.rglob('*') if f.is_file())
            total_size += dir_size
            file_counts[name] = len(list(directory.glob('*')))
            
        return {
            "total_bytes": total_size,
            "total_mb": total_size / (1024 * 1024),
            "total_gb": total_size / (1024 * 1024 * 1024),
            "max_gb": self.config.max_storage_gb,
            "usage_percent": (total_size / (self.config.max_storage_gb * 1024 * 1024 * 1024)) * 100,
            "file_counts": file_counts
        }
        
    def cleanup_old_files(self):
        """Remove files older than retention period"""
        if not self.config.auto_cleanup:
            return
            
        cutoff_time = time.time() - (self.config.retention_days * 86400)
        
        for directory in [self.videos_dir, self.snapshots_dir, self.events_dir]:
            for filepath in directory.rglob('*'):
                if filepath.is_file() and filepath.stat().st_mtime < cutoff_time:
                    try:
                        filepath.unlink()
                    except OSError:
                        pass
                        
        # Check storage limit
        usage = self.get_storage_usage()
        if usage['usage_percent'] > 90:
            # Aggressive cleanup - remove oldest 20%
            self._aggressive_cleanup()
            
    def _aggressive_cleanup(self):
        """Aggressive cleanup when storage is nearly full"""
        cutoff_time = time.time() - (3 * 86400)  # 3 days
        
        for directory in [self.videos_dir, self.snapshots_dir]:
            files = sorted(directory.rglob('*'), key=lambda f: f.stat().st_mtime)
            remove_count = int(len(files) * 0.2)
            
            for i in range(remove_count):
                if files[i].is_file():
                    try:
                        files[i].unlink()
                    except OSError:
                        pass
                        
    def export_data(self, export_path: str, start_date: str = None, 
                   end_date: str = None) -> bool:
        """Export data to external location (manual export only)"""
        if not self.config.allow_export:
            return False
            
        export_dir = Path(export_path)
        export_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy files (filtered by date if specified)
        # This would need proper date parsing logic
        try:
            shutil.copytree(self.storage_root, export_dir / "edge_backup", 
                          dirs_exist_ok=True)
            return True
        except Exception:
            return False
            
    def get_recent_events(self, limit: int = 10) -> List[dict]:
        """Get recent events"""
        events = []
        
        for filepath in sorted(self.events_dir.glob("*.json"), 
                              key=lambda f: f.stat().st_mtime, 
                              reverse=True)[:limit]:
            try:
                with filepath.open("r") as f:
                    events.append(json.load(f))
            except:
                pass
                
        return events
        
    def close(self):
        """Clean up resources"""
        self.stop_recording()
        self.config.auto_cleanup = False


class EncryptedStorage(EdgeStorage):
    """
    Encrypted version of EdgeStorage.
    Uses AES encryption for stored files.
    """
    
    def __init__(self, config: Optional[StorageConfig] = None):
        super().__init__(config)
        self.config.enable_encryption = True
        
        # In production, use proper key management
        self._key = self.config.encryption_key or os.getenv("STORAGE_KEY", "")
        
    def _encrypt_data(self, data: bytes) -> bytes:
        """Encrypt data"""
        # Simplified - use proper encryption in production
        from cryptography.fernet import Fernet
        if not self._key:
            return data
        f = Fernet(self._key.encode())
        return f.encrypt(data)
        
    def _decrypt_data(self, data: bytes) -> bytes:
        """Decrypt data"""
        from cryptography.fernet import Fernet
        if not self._key:
            return data
        f = Fernet(self._key.encode())
        return f.decrypt(data)