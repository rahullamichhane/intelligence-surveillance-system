"""
Predictive Maintenance & System Health Monitoring
Tracks system metrics, performance, and predicts maintenance needs
"""
import time
import logging
import psutil
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable
from collections import deque
from datetime import datetime, timedelta
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class HealthConfig:
    """Configuration for health monitoring"""
    cpu_warning_threshold: float = 80.0      # CPU usage % to trigger warning
    cpu_critical_threshold: float = 95.0     # CPU usage % for critical alert
    memory_warning_threshold: float = 80.0   # Memory usage % 
    memory_critical_threshold: float = 95.0   # Memory for critical
    fps_warning_threshold: float = 15.0     # Min FPS before warning
    fps_critical_threshold: float = 10.0    # Min FPS for critical
    frame_drop_warning_rate: float = 0.1    # 10% frame drop rate warning
    frame_drop_critical_rate: float = 0.25  # 25% for critical
    check_interval_seconds: int = 5          # Health check interval
    history_size: int = 100                 # Number of historical samples
    health_score_weights: Dict[str, float] = field(default_factory=lambda: {
        'cpu': 0.25,
        'memory': 0.20,
        'fps': 0.30,
        'frame_drops': 0.15,
        'temperature': 0.10
    })
    
    @classmethod
    def from_config(cls, config_path: str = "config/health_config.yaml"):
        """Load config from YAML file"""
        # Try to load from yaml if exists, otherwise use defaults
        try:
            import yaml
            with open(config_path, 'r') as f:
                config_data = yaml.safe_load(f)
            if config_data:
                return cls(**config_data)
        except Exception:
            pass
        return cls()


@dataclass
class SystemMetrics:
    """System metrics snapshot"""
    timestamp: float = 0.0
    cpu_usage: float = 0.0
    memory_usage: float = 0.0
    fps: float = 0.0
    frame_drop_rate: float = 0.0
    frames_processed: int = 0
    latency_ms: float = 0.0
    temperature_celsius: Optional[float] = None
    
    def to_dict(self) -> dict:
        return {
            'timestamp': self.timestamp,
            'cpu_usage': self.cpu_usage,
            'memory_usage': self.memory_usage,
            'fps': self.fps,
            'frame_drop_rate': self.frame_drop_rate,
            'frames_processed': self.frames_processed,
            'latency_ms': self.latency_ms,
            'temperature_celsius': self.temperature_celsius
        }


class PredictiveMaintenance:
    """
    Predictive maintenance and system health monitoring
    Tracks CPU, memory, FPS, frame drops, and predicts maintenance needs
    """
    
    def __init__(self, config: HealthConfig = None):
        self.config = config or HealthConfig()
        self.enabled = True
        
        # Metrics history
        self.metrics_history: deque = deque(maxlen=self.config.history_size)
        self.alert_callbacks: List[Callable] = []
        
        # Performance tracking
        self._frame_times: deque = deque(maxlen=30)
        self._frames_since_check = 0
        self._start_time = time.time()
        self._last_check_time = time.time()
        
        # Baseline metrics (established after warmup)
        self.baseline_fps: Optional[float] = None
        self.baseline_cpu: Optional[float] = None
        self.warmup_frames = 100  # Frames to establish baseline
        
        # Current state
        self.current_metrics: Optional[SystemMetrics] = None
        self.health_score = 100.0
        self.maintenance_required = False
        self.maintenance_type: Optional[str] = None
        self.days_until_maintenance: Optional[int] = None
        
        # Failure prediction integration
        self.failure_predictor = None
        
        # Start background monitoring thread
        self._monitor_thread: Optional[threading.Thread] = None
        self._running = False
        
    def start_monitoring(self):
        """Start background health monitoring"""
        if self._running:
            return
        self._running = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
        logger.info("System health monitoring started")
        
    def stop_monitoring(self):
        """Stop background monitoring"""
        self._running = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2)
            
    def _monitor_loop(self):
        """Background monitoring loop"""
        while self._running:
            time.sleep(self.config.check_interval_seconds)
            if self.enabled:
                self._check_system_health()
                
    def _check_system_health(self):
        """Perform periodic health check"""
        cpu = psutil.cpu_percent(interval=0.1)
        memory = psutil.virtual_memory().percent
        
        # Check thresholds and fire alerts
        if cpu >= self.config.cpu_critical_threshold:
            self._fire_alert('cpu_critical', f"CPU critical: {cpu:.1f}%")
        elif cpu >= self.config.cpu_warning_threshold:
            self._fire_alert('cpu_warning', f"CPU high: {cpu:.1f}%")
            
        if memory >= self.config.memory_critical_threshold:
            self._fire_alert('memory_critical', f"Memory critical: {memory:.1f}%")
        elif memory >= self.config.memory_warning_threshold:
            self._fire_alert('memory_warning', f"Memory high: {memory:.1f}%")
            
    def register_alert_callback(self, callback: Callable):
        """Register callback for health alerts"""
        self.alert_callbacks.append(callback)
        
    def register_failure_predictor(self, predictor):
        """Register failure prediction module"""
        self.failure_predictor = predictor
        
    def _fire_alert(self, alert_type: str, message: str):
        """Fire health alert"""
        for callback in self.alert_callbacks:
            try:
                callback(alert_type, message)
            except Exception as e:
                logger.error(f"Alert callback error: {e}")
                
    def process_frame(self, frame, latency_ms: float = 0) -> SystemMetrics:
        """
        Process a frame and track metrics
        Returns current system metrics
        """
        current_time = time.time()
        
        # Track frame timing
        if self._frame_times:
            frame_time_delta = current_time - self._frame_times[-1]
        else:
            frame_time_delta = 0
            
        self._frame_times.append(current_time)
        self._frames_since_check += 1
        
        # Calculate current FPS
        if len(self._frame_times) >= 2 and frame_time_delta > 0:
            current_fps = (len(self._frame_times) - 1) / frame_time_delta
        else:
            current_fps = 30.0  # Default assumption
            
        # Get system metrics
        try:
            cpu_usage = psutil.cpu_percent(interval=0)
            memory_usage = psutil.virtual_memory().percent
        except Exception:
            cpu_usage = 0
            memory_usage = 0
            
        # Estimate temperature (platform dependent)
        temperature = self._estimate_temperature()
        
        # Calculate frame drop rate
        expected_frames = (current_time - self._start_time) * 30  # Assume 30fps target
        actual_frames = self._frames_since_check
        frame_drop_rate = max(0, 1 - (actual_frames / max(1, expected_frames)))
        
        # Create metrics snapshot
        metrics = SystemMetrics(
            timestamp=current_time,
            cpu_usage=cpu_usage,
            memory_usage=memory_usage,
            fps=current_fps,
            frame_drop_rate=frame_drop_rate,
            frames_processed=self._frames_since_check,
            latency_ms=latency_ms,
            temperature_celsius=temperature
        )
        
        self.current_metrics = metrics
        self.metrics_history.append(metrics)
        
        # Establish baseline after warmup
        if self._frames_since_check >= self.warmup_frames and self.baseline_fps is None:
            self._establish_baseline()
            
        # Update health score
        self._update_health_score()
        
        # Check failure prediction
        if self.failure_predictor and metrics:
            self.failure_predictor.record_metrics(metrics)
            
        return metrics
    
    def _estimate_temperature(self) -> Optional[float]:
        """Estimate system temperature (platform dependent)"""
        try:
            # Try psutil's temperature (Linux only)
            temps = psutil.sensors_temperatures()
            for name, entries in temps.items():
                if entries:
                    return entries[0].current
        except Exception:
            pass
        return None
        
    def _establish_baseline(self):
        """Establish baseline metrics after warmup period"""
        if not self.metrics_history:
            return
            
        recent_metrics = list(self.metrics_history)[-50:]
        
        self.baseline_fps = np.mean([m.fps for m in recent_metrics])
        self.baseline_cpu = np.mean([m.cpu_usage for m in recent_metrics])
        
        logger.info(f"Baseline established: FPS={self.baseline_fps:.1f}, CPU={self.baseline_cpu:.1f}%")
        
    def _update_health_score(self):
        """Calculate overall health score (0-100)"""
        if not self.current_metrics:
            self.health_score = 100.0
            return
            
        m = self.current_metrics
        weights = self.config.health_score_weights
        
        score = 100.0
        
        # CPU score
        if m.cpu_usage < self.config.cpu_warning_threshold:
            score -= 0
        elif m.cpu_usage < self.config.cpu_critical_threshold:
            score -= weights['cpu'] * 15
        else:
            score -= weights['cpu'] * 30
            
        # Memory score
        if m.memory_usage < self.config.memory_warning_threshold:
            score -= 0
        elif m.memory_usage < self.config.memory_critical_threshold:
            score -= weights['memory'] * 15
        else:
            score -= weights['memory'] * 30
            
        # FPS score
        if m.fps >= self.config.fps_warning_threshold:
            score -= 0
        elif m.fps >= self.config.fps_critical_threshold:
            score -= weights['fps'] * 20
        else:
            score -= weights['fps'] * 40
            
        # Frame drop score
        if m.frame_drop_rate < self.config.frame_drop_warning_rate:
            score -= 0
        elif m.frame_drop_rate < self.config.frame_drop_critical_rate:
            score -= weights['frame_drops'] * 10
        else:
            score -= weights['frame_drops'] * 25
            
        # Temperature score (if available)
        if m.temperature_celsius:
            if m.temperature_celsius > 80:
                score -= weights['temperature'] * 25
            elif m.temperature_celsius > 70:
                score -= weights['temperature'] * 10
                
        self.health_score = max(0, min(100, score))
        
        # Determine maintenance requirement
        self._check_maintenance_needs()
        
    def _check_maintenance_needs(self):
        """Check if maintenance is needed"""
        self.maintenance_required = False
        self.maintenance_type = None
        self.days_until_maintenance = None
        
        if self.health_score < 50:
            self.maintenance_required = True
            self.maintenance_type = "critical"
            self.days_until_maintenance = 0
            
        elif self.health_score < 70:
            self.maintenance_required = True
            self.maintenance_type = "scheduled"
            self.days_until_maintenance = 7
            
        # Also check specific metrics
        if self.current_metrics:
            if self.current_metrics.fps < self.config.fps_critical_threshold:
                self.maintenance_required = True
                self.maintenance_type = "fps_degradation"
                
            if self.current_metrics.frame_drop_rate > self.config.frame_drop_critical_rate:
                self.maintenance_required = True
                self.maintenance_type = self.maintenance_type or "frame_drops"
                
    def get_health_report(self) -> dict:
        """Get comprehensive health report"""
        report = {
            'health_score': self.health_score,
            'maintenance_required': self.maintenance_required,
            'maintenance_type': self.maintenance_type,
            'days_until_maintenance': self.days_until_maintenance,
            'current_metrics': self.current_metrics.to_dict() if self.current_metrics else None,
            'baseline': {
                'fps': self.baseline_fps,
                'cpu': self.baseline_cpu
            } if self.baseline_fps else None,
            'uptime_seconds': time.time() - self._start_time,
            'total_frames_processed': self._frames_since_check
        }
        
        # Add trend analysis
        if len(self.metrics_history) >= 10:
            recent = list(self.metrics_history)[-10:]
            report['trends'] = {
                'fps_trend': 'stable' if abs(recent[-1].fps - recent[0].fps) < 5 else 'degrading',
                'cpu_trend': 'stable' if abs(recent[-1].cpu_usage - recent[0].cpu_usage) < 20 else 'increasing',
            }
            
        return report
    
    def get_status(self) -> str:
        """Get health status string"""
        if self.health_score >= 80:
            return "GOOD"
        elif self.health_score >= 60:
            return "FAIR"
        elif self.health_score >= 40:
            return "POOR"
        else:
            return "CRITICAL"
            
    def get_recommendations(self) -> List[str]:
        """Get maintenance recommendations"""
        recommendations = []
        
        if not self.current_metrics:
            return ["Collecting baseline data..."]
            
        m = self.current_metrics
            
        if m.cpu_usage > self.config.cpu_warning_threshold:
            recommendations.append(f"Reduce processing load (CPU at {m.cpu_usage:.1f}%)")
            
        if m.memory_usage > self.config.memory_warning_threshold:
            recommendations.append(f"Free up memory (usage at {m.memory_usage:.1f}%)")
            
        if m.fps < self.config.fps_warning_threshold:
            recommendations.append(f"Optimize FPS (currently {m.fps:.1f})")
            
        if m.frame_drop_rate > self.config.frame_drop_warning_rate:
            recommendations.append(f"Check network/encoding (drop rate: {m.frame_drop_rate*100:.1f}%)")
            
        if m.temperature_celsius and m.temperature_celsius > 75:
            recommendations.append(f"Check cooling system (temp: {m.temperature_celsius:.1f}°C)")
            
        if not recommendations:
            recommendations.append("System health is optimal")
            
        return recommendations
        
    def reset_baseline(self):
        """Reset baseline metrics"""
        self.baseline_fps = None
        self.baseline_cpu = None
        self._frames_since_check = 0
        self._start_time = time.time()
        logger.info("Health baseline reset")