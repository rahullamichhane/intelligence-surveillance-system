"""
Failure Prediction Module
ML-based prediction of system failures using historical metrics
"""
import time
import logging
import json
import numpy as np
from dataclasses import dataclass, field, field
from typing import Dict, List, Optional, Callable, Tuple
from collections import deque
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


@dataclass
class FailurePredictionConfig:
    """Configuration for failure prediction"""
    prediction_horizon_hours: int = 24           # Predict failures within N hours
    anomaly_threshold: float = 2.0              # Std deviations for anomaly
    min_samples_for_prediction: int = 50        # Min history for prediction
    failure_window_hours: int = 4               # Lookback window for failures
    enable_ml_predictions: bool = True            # Enable ML predictions
    save_history: bool = True                    # Save metrics to disk
    
    @classmethod
    def from_config(cls, config_path: str = "config/failure_prediction_config.yaml"):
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


@dataclass
class FailureEvent:
    """Represents a predicted or actual failure"""
    event_type: str             # system_crash, fps_drop, memory_overflow, lens_failure, etc.
    timestamp: float
    probability: float          # 0-1 probability
    severity: float             # 0-1 severity
    warning_message: str
    affected_component: str
    predicted_time: Optional[float] = None
    actual_occurred: bool = False
    
    def to_dict(self) -> dict:
        return {
            'event_type': self.event_type,
            'timestamp': self.timestamp,
            'probability': self.probability,
            'severity': self.severity,
            'warning_message': self.warning_message,
            'affected_component': self.affected_component,
            'predicted_time': self.predicted_time,
            'actual_occurred': self.actual_occurred
        }


@dataclass
class MetricSample:
    """Single metric sample"""
    timestamp: float = 0.0
    cpu_usage: float = 0.0
    memory_usage: float = 0.0
    fps: float = 0.0
    frame_drop_rate: float = 0.0
    latency_ms: float = 0.0
    lens_health_score: float = 100.0
    system_health_score: float = 100.0
    
    def to_array(self) -> np.ndarray:
        return np.array([
            self.cpu_usage,
            self.memory_usage,
            self.fps,
            self.frame_drop_rate,
            self.latency_ms,
            self.lens_health_score,
            self.system_health_score
        ])
    
    @classmethod
    def from_metrics(cls, metrics, lens_score: float = 100, system_score: float = 100):
        return cls(
            timestamp=metrics.timestamp if hasattr(metrics, 'timestamp') else time.time(),
            cpu_usage=metrics.cpu_usage,
            memory_usage=metrics.memory_usage,
            fps=metrics.fps,
            frame_drop_rate=metrics.frame_drop_rate,
            latency_ms=metrics.latency_ms,
            lens_health_score=lens_score,
            system_health_score=system_score
        )


class FailurePrediction:
    """
    ML-based failure prediction system
    Uses historical metrics to predict failures before they occur
    """
    
    def __init__(self, config: FailurePredictionConfig = None):
        self.config = config or FailurePredictionConfig()
        self.enabled = True
        
        # Historical data
        self.metrics_history: deque = deque(maxlen=1000)
        self.failure_history: deque = deque(maxlen=100)
        self.predictions: deque = deque(maxlen=50)
        
        # Statistics for anomaly detection
        self.stats: Dict[str, Dict] = {}
        
        # Alert callbacks
        self.alert_callbacks: List[Callable] = []
        
        # State
        self.last_failure_check = time.time()
        self.prediction_count = 0
        self.anomaly_count = 0
        
        # Load history if exists
        if self.config.save_history:
            self._load_history()
            
    def _load_history(self):
        """Load historical data from disk"""
        try:
            history_file = "data/failure_prediction_history.json"
            with open(history_file, 'r') as f:
                data = json.load(f)
                # Convert back to objects
                for sample in data.get('metrics', []):
                    self.metrics_history.append(MetricSample(**sample))
                logger.info(f"Loaded {len(self.metrics_history)} historical samples")
        except Exception:
            pass
            
    def _save_history(self):
        """Save historical data to disk"""
        if not self.config.save_history or not self.metrics_history:
            return
            
        try:
            import os
            os.makedirs("data", exist_ok=True)
            history_file = "data/failure_prediction_history.json"
            data = {
                'metrics': [vars(m) for m in self.metrics_history],
                'last_updated': time.time()
            }
            with open(history_file, 'w') as f:
                json.dump(data, f)
        except Exception as e:
            logger.error(f"Failed to save history: {e}")
            
    def register_alert_callback(self, callback: Callable):
        """Register callback for failure predictions"""
        self.alert_callbacks.append(callback)
        
    def record_metrics(self, metrics, lens_score: float = 100, system_score: float = 100):
        """Record metrics for prediction"""
        sample = MetricSample.from_metrics(metrics, lens_score, system_score)
        self.metrics_history.append(sample)
        
        # Update statistics every 10 samples
        if len(self.metrics_history) % 10 == 0:
            self._update_statistics()
            
        # Check for anomalies every 30 samples
        if len(self.metrics_history) >= 30 and len(self.metrics_history) % 30 == 0:
            self._check_anomalies()
            
        # Try to predict failures periodically
        if (len(self.metrics_history) >= self.config.min_samples_for_prediction and 
            len(self.metrics_history) % 50 == 0):
            self._predict_failures()
            
        # Save periodically
        if len(self.metrics_history) % 100 == 0:
            self._save_history()
            
    def _update_statistics(self):
        """Update running statistics"""
        if len(self.metrics_history) < 10:
            return
            
        recent = list(self.metrics_history)[-50:]
        
        for metric_name in ['cpu_usage', 'memory_usage', 'fps', 'frame_drop_rate', 'latency_ms']:
            values = [getattr(m, metric_name) for m in recent]
            self.stats[metric_name] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values)
            }
            
    def _check_anomalies(self) -> List[FailureEvent]:
        """Check for anomalous conditions"""
        if not self.stats or len(self.metrics_history) < 10:
            return []
            
        current = self.metrics_history[-1]
        anomalies = []
        timestamp = time.time()
        
        # Check each metric
        for metric_name in ['cpu_usage', 'memory_usage', 'fps', 'frame_drop_rate', 'latency_ms']:
            if metric_name not in self.stats:
                continue
                
            value = getattr(current, metric_name)
            mean = self.stats[metric_name]['mean']
            std = self.stats[metric_name]['std']
            
            if std == 0:
                continue
                
            z_score = abs(value - mean) / std
            
            if z_score > self.config.anomaly_threshold:
                self.anomaly_count += 1
                
                # Determine event type
                event_type, component, message = self._get_event_details(metric_name, value, mean)
                
                severity = min(1.0, (z_score - self.config.anomaly_threshold) / 2)
                
                anomaly = FailureEvent(
                    event_type=event_type,
                    timestamp=timestamp,
                    probability=min(1.0, z_score / 5),
                    severity=severity,
                    warning_message=message,
                    affected_component=component
                )
                
                anomalies.append(anomaly)
                self.failure_history.append(anomaly)
                self._fire_alert(anomaly)
                
        return anomalies
        
    def _get_event_details(self, metric_name: str, value: float, baseline: float) -> Tuple[str, str, str]:
        """Get failure event details based on metric"""
        if metric_name == 'cpu_usage':
            return 'cpu_overload', 'processor', f"CPU usage anomalous: {value:.1f}% (baseline: {baseline:.1f}%)"
        elif metric_name == 'memory_usage':
            return 'memory_overflow', 'memory', f"Memory usage anomalous: {value:.1f}% (baseline: {baseline:.1f}%)"
        elif metric_name == 'fps':
            return 'fps_drop', 'stream', f"FPS dropped: {value:.1f} (baseline: {baseline:.1f})"
        elif metric_name == 'frame_drop_rate':
            return 'frame_drops', 'stream', f"Frame drop rate: {value*100:.1f}%"
        elif metric_name == 'latency_ms':
            return 'latency_spike', 'processor', f"Latency spike: {value:.1f}ms"
        else:
            return 'anomaly', 'unknown', f"Anomaly detected in {metric_name}"
            
    def _predict_failures(self) -> List[FailureEvent]:
        """Predict future failures using trend analysis"""
        if not self.config.enable_ml_predictions:
            return []
            
        predictions = []
        timestamp = time.time()
        
        # Need sufficient history
        if len(self.metrics_history) < self.config.min_samples_for_prediction:
            return []
            
        # Analyze trends
        recent = list(self.metrics_history)[-50:]
        
        # CPU trend
        cpu_values = [m.cpu_usage for m in recent]
        cpu_trend = np.polyfit(range(len(cpu_values)), cpu_values, 1)[0]
        cpu_current = cpu_values[-1]
        
        if cpu_trend > 1 and cpu_current > 70:  # Rising trend, already high
            predictions.append(FailureEvent(
                event_type='cpu_overload_predicted',
                timestamp=timestamp,
                probability=min(0.9, cpu_current / 100 + cpu_trend / 10),
                severity=min(1.0, cpu_current / 100),
                warning_message=f"CPU overload predicted in next {self.config.prediction_horizon_hours}h",
                affected_component='processor',
                predicted_time=timestamp + (self.config.prediction_horizon_hours * 3600)
            ))
            
        # Memory trend
        mem_values = [m.memory_usage for m in recent]
        mem_trend = np.polyfit(range(len(mem_values)), mem_values, 1)[0]
        mem_current = mem_values[-1]
        
        if mem_trend > 0.5 and mem_current > 75:
            predictions.append(FailureEvent(
                event_type='memory_overflow_predicted',
                timestamp=timestamp,
                probability=min(0.9, mem_current / 100 + mem_trend / 20),
                severity=min(1.0, mem_current / 100),
                warning_message=f"Memory overflow predicted in next {self.config.prediction_horizon_hours}h",
                affected_component='memory',
                predicted_time=timestamp + (self.config.prediction_horizon_hours * 3600)
            ))
            
        # FPS degradation
        fps_values = [m.fps for m in recent]
        fps_trend = np.polyfit(range(len(fps_values)), fps_values, 1)[0]
        fps_current = fps_values[-1]
        
        if fps_trend < -0.2 and fps_current < 20:
            predictions.append(FailureEvent(
                event_type='fps_critical_predicted',
                timestamp=timestamp,
                probability=min(0.9, abs(fps_trend)),
                severity=max(0, 1 - fps_current / 30),
                warning_message=f"Critical FPS drop predicted",
                affected_component='stream',
                predicted_time=timestamp + (self.config.prediction_horizon_hours * 3600)
            ))
            
        # Add predictions
        for pred in predictions:
            self.predictions.append(pred)
            self.prediction_count += 1
            self._fire_alert(pred)
            
        return predictions
        
    def record_actual_failure(self, event_type: str):
        """Record an actual failure that occurred"""
        timestamp = time.time()
        
        # Find matching prediction
        for pred in self.predictions:
            if pred.event_type == event_type and not pred.actual_occurred:
                pred.actual_occurred = True
                logger.info(f"Recorded actual failure: {event_type}")
                return True
                
        # No prediction found - record new failure
        failure = FailureEvent(
            event_type=event_type,
            timestamp=timestamp,
            probability=1.0,
            severity=1.0,
            warning_message=f"Actual failure: {event_type}",
            affected_component='unknown',
            actual_occurred=True
        )
        self.failure_history.append(failure)
        
        return False
        
    def get_active_predictions(self) -> List[FailureEvent]:
        """Get currently active failure predictions"""
        active = []
        for pred in self.predictions:
            if not pred.actual_occurred:
                if pred.predicted_time and pred.predicted_time > time.time():
                    active.append(pred)
                elif not pred.predicted_time:
                    active.append(pred)
        return active
        
    def get_risk_score(self) -> float:
        """Get overall risk score (0-100, higher = more risk)"""
        risk = 0
        
        # Factor in active predictions
        active = self.get_active_predictions()
        for pred in active:
            risk += pred.probability * pred.severity * 30
            
        # Factor in anomaly count
        if self.anomaly_count > 10:
            risk += 20
        elif self.anomaly_count > 5:
            risk += 10
            
        # Factor in recent failures
        recent_failures = [f for f in self.failure_history 
                         if time.time() - f.timestamp < 3600]  # Last hour
        risk += len(recent_failures) * 10
        
        return min(100, risk)
        
    def _fire_alert(self, event: FailureEvent):
        """Fire alert for failure prediction"""
        for callback in self.alert_callbacks:
            try:
                callback(event)
            except Exception as e:
                logger.error(f"Alert callback error: {e}")
                
    def get_status(self) -> str:
        """Get failure prediction status"""
        risk = self.get_risk_score()
        
        if risk >= 70:
            return "CRITICAL"
        elif risk >= 40:
            return "WARNING"
        elif risk >= 20:
            return "ELEVATED"
        else:
            return "NORMAL"
            
    def get_health_report(self) -> dict:
        """Get comprehensive prediction report"""
        return {
            'status': self.get_status(),
            'risk_score': self.get_risk_score(),
            'active_predictions': [p.to_dict() for p in self.get_active_predictions()],
            'anomaly_count': self.anomaly_count,
            'prediction_count': self.prediction_count,
            'recent_failures': [f.to_dict() for f in list(self.failure_history)[-10:]],
            'stats': self.stats,
            'total_samples': len(self.metrics_history),
            'prediction_model': 'linear_trend' if self.config.enable_ml_predictions else 'disabled'
        }
        
    def get_recommendations(self) -> List[str]:
        """Get maintenance recommendations based on predictions"""
        recommendations = []
        
        for pred in self.get_active_predictions():
            if pred.event_type == 'cpu_overload_predicted':
                recommendations.append("Reduce processing load or upgrade CPU")
            elif pred.event_type == 'memory_overflow_predicted':
                recommendations.append("Free up memory or add RAM")
            elif pred.event_type == 'fps_critical_predicted':
                recommendations.append("Optimize encoding or check network")
            elif pred.event_type == 'cpu_overload':
                recommendations.append("Check for runaway processes")
            elif pred.event_type == 'memory_overflow':
                recommendations.append("Clear memory or restart service")
                
        if not recommendations:
            recommendations.append("No failures predicted - system stable")
            
        return recommendations
        
    def reset(self):
        """Reset prediction data"""
        self.metrics_history.clear()
        self.failure_history.clear()
        self.predictions.clear()
        self.stats.clear()
        self.anomaly_count = 0
        self.prediction_count = 0
        logger.info("Failure prediction data reset")