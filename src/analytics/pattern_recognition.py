"""
Pattern Recognition & Anomaly Detection
Time-series pattern detection, clustering, and anomaly detection
"""
import time
import logging
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable
from collections import deque
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


@dataclass
class PatternConfig:
    """Configuration for pattern recognition"""
    anomaly_threshold: float = 2.5         # Std deviations for anomaly
    min_pattern_length: int = 10          # Min samples for pattern
    history_size: int = 500               # History buffer size
    enable_clustering: bool = True        # Enable clustering
    enable_autoencoder: bool = True        # Enable autoencoder anomaly detection
    clustering_n_clusters: int = 5        # Number of clusters
    smoothing_window: int = 5             # Smoothing window size
    
    @classmethod
    def from_config(cls, config_path: str = "config/pattern_config.yaml"):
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


class PatternEvent:
    """Detected pattern event"""
    event_type: str              # pattern_change, anomaly, trend, cluster
    timestamp: float
    confidence: float           # 0-1
    description: str
    data: dict = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        return {
            'event_type': self.event_type,
            'timestamp': self.timestamp,
            'confidence': self.confidence,
            'description': self.description,
            'data': self.data
        }


class PatternRecognition:
    """
    Pattern recognition and anomaly detection
    Uses statistical methods, clustering, and autoencoders
    """
    
    def __init__(self, config: PatternConfig = None):
        self.config = config or PatternConfig()
        self.enabled = True
        
        # Data history
        self.time_series: deque = deque(maxlen=self.config.history_size)
        self.timestamps: deque = deque(maxlen=self.config.history_size)
        
        # Statistics
        self.mean: Optional[float] = None
        self.std: Optional[float] = None
        self.baseline_mean: Optional[float] = None
        self.baseline_std: Optional[float] = None
        
        # Clustering
        self.cluster_centers: Optional[np.ndarray] = None
        self.cluster_labels: deque = deque(maxlen=self.config.history_size)
        
        # Autoencoder (simple, for anomaly scoring)
        self.encoder_weights: Optional[np.ndarray] = None
        self.decoder_weights: Optional[np.ndarray] = None
        self.reconstruction_error_history: deque = deque(maxlen=100)
        
        # Pattern detection state
        self.last_pattern_check = time.time()
        self.pattern_count = 0
        self.anomaly_count = 0
        
        # Callbacks
        self.alert_callbacks: List[Callable] = []
        
    def register_alert_callback(self, callback: Callable):
        """Register callback for pattern alerts"""
        self.alert_callbacks.append(callback)
        
    def add_sample(self, value: float, timestamp: float = None) -> Dict:
        """
        Add a data sample and detect patterns
        Returns detection results
        """
        timestamp = timestamp or time.time()
        
        self.time_series.append(value)
        self.timestamps.append(timestamp)
        
        results = {
            'anomalies': [],
            'patterns': [],
            'clusters': [],
            'status': 'normal'
        }
        
        # Update statistics after enough samples
        if len(self.time_series) >= 10:
            self._update_statistics()
            
        # Check for anomalies
        if len(self.time_series) >= self.config.min_pattern_length:
            if len(self.time_series) % 10 == 0:
                anomalies = self._detect_anomalies()
                results['anomalies'] = anomalies
                
                for anomaly in anomalies:
                    self.anomaly_count += 1
                    self._fire_alert(anomaly)
                    
            # Detect patterns
            if len(self.time_series) % 20 == 0:
                patterns = self._detect_patterns()
                results['patterns'] = patterns
                
                for pattern in patterns:
                    self.pattern_count += 1
                    self._fire_alert(pattern)
                    
            # Clustering
            if self.config.enable_clustering and len(self.time_series) >= 20:
                clusters = self._update_clustering()
                results['clusters'] = clusters
                
        return results
        
    def _update_statistics(self):
        """Update running statistics"""
        if len(self.time_series) < 10:
            return
            
        data = np.array(self.time_series)
        self.mean = np.mean(data)
        self.std = np.std(data)
        
        # Establish baseline after sufficient data
        if self.baseline_mean is None and len(self.time_series) >= 50:
            self.baseline_mean = np.mean(data[:50])
            self.baseline_std = np.std(data[:50])
            
    def _detect_anomalies(self) -> List[PatternEvent]:
        """Detect anomalies using statistical methods"""
        if self.mean is None or self.std is None or self.std == 0:
            return []
            
        anomalies = []
        timestamp = time.time()
        data = np.array(self.time_series)
        
        # Z-score based anomalies
        z_scores = np.abs((data - self.mean) / self.std)
        
        # Find points exceeding threshold
        for i, z in enumerate(z_scores):
            if z > self.config.anomaly_threshold:
                # Check if within recent window
                if i >= len(data) - 10:  # Last 10 samples
                    anomaly = PatternEvent(
                        event_type='anomaly',
                        timestamp=self.timestamps[i],
                        confidence=min(1.0, z / 5),
                        description=f"Anomaly detected: value {data[i]:.2f} (z={z:.2f})",
                        data={
                            'value': float(data[i]),
                            'z_score': float(z),
                            'threshold': self.config.anomaly_threshold
                        }
                    )
                    anomalies.append(anomaly)
                    
        # Autoencoder-based anomaly detection
        if self.config.enable_autoencoder and self.encoder_weights is not None:
            errors = self._calculate_reconstruction_errors()
            if errors:
                error_mean = np.mean(errors)
                error_std = np.std(errors)
                
                for i, error in enumerate(errors[-5:]):
                    if error > error_mean + 2 * error_std:
                        anomaly = PatternEvent(
                            event_type='autoencoder_anomaly',
                            timestamp=timestamp,
                            confidence=min(1.0, error / (error_mean + 2 * error_std + 1e-6)),
                            description=f"Reconstruction anomaly: error {error:.4f}",
                            data={'reconstruction_error': float(error)}
                        )
                        anomalies.append(anomaly)
                        
        return anomalies
        
    def _detect_patterns(self) -> List[PatternEvent]:
        """Detect patterns in time series"""
        patterns = []
        timestamp = time.time()
        data = np.array(self.time_series)
        
        if len(data) < self.config.min_pattern_length:
            return []
            
        # Trend detection (linear regression)
        x = np.arange(len(data))
        slope, intercept = np.polyfit(x, data, 1)
        
        if abs(slope) > 0.1:  # Significant trend
            trend_type = "increasing" if slope > 0 else "decreasing"
            confidence = min(1.0, abs(slope) * 2)
            
            pattern = PatternEvent(
                event_type='trend',
                timestamp=timestamp,
                confidence=confidence,
                description=f"{trend_type} trend detected (slope: {slope:.4f})",
                data={
                    'slope': float(slope),
                    'intercept': float(intercept),
                    'trend_type': trend_type
                }
            )
            patterns.append(pattern)
            
        # Pattern change detection (mean shift)
        if self.baseline_mean is not None:
            window = data[-20:]
            recent_mean = np.mean(window)
            mean_shift = abs(recent_mean - self.baseline_mean) / (self.baseline_std + 1e-6)
            
            if mean_shift > 1.5:
                pattern = PatternEvent(
                    event_type='pattern_change',
                    timestamp=timestamp,
                    confidence=min(1.0, mean_shift / 3),
                    description=f"Mean shift detected: {recent_mean:.2f} vs baseline {self.baseline_mean:.2f}",
                    data={
                        'recent_mean': float(recent_mean),
                        'baseline_mean': float(self.baseline_mean),
                        'shift': float(mean_shift)
                    }
                )
                patterns.append(pattern)
                
        # Seasonal pattern detection (simple autocorrelation)
        if len(data) >= 50:
            # Check for repeating patterns
            acf = self._autocorrelation(data, lag=10)
            if abs(acf) > 0.5:
                pattern = PatternEvent(
                    event_type='seasonal',
                    timestamp=timestamp,
                    confidence=abs(acf),
                    description=f"Seasonal pattern detected (autocorr: {acf:.3f})",
                    data={'autocorrelation': float(acf), 'lag': 10}
                )
                patterns.append(pattern)
                
        return patterns
        
    def _autocorrelation(self, data: np.ndarray, lag: int) -> float:
        """Calculate autocorrelation at given lag"""
        if len(data) <= lag:
            return 0.0
            
        mean = np.mean(data)
        c0 = np.sum((data - mean) ** 2)
        
        if c0 == 0:
            return 0.0
            
        c = np.sum((data[:-lag] - mean) * (data[lag:] - mean))
        return c / c0
        
    def _update_clustering(self) -> List[PatternEvent]:
        """Update clustering model"""
        if not self.config.enable_clustering:
            return []
            
        try:
            from sklearn.cluster import KMeans
        except ImportError:
            return []
            
        clusters = []
        data = np.array(self.time_series).reshape(-1, 1)
        
        # Initialize clusters
        if self.cluster_centers is None:
            n_clusters = min(self.config.clustering_n_clusters, len(data))
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            kmeans.fit(data)
            self.cluster_centers = kmeans.cluster_centers_
        else:
            # Update incrementally
            labels = (data - self.cluster_centers).argmin(axis=1)
            self.cluster_labels.extend(labels)
            
            # Calculate cluster statistics
            unique, counts = np.unique(labels, return_counts=True)
            
            for cluster_id, count in zip(unique, counts):
                if count > len(labels) * 0.3:  # Large cluster
                    center = self.cluster_centers[cluster_id][0]
                    clusters.append(PatternEvent(
                        event_type='cluster',
                        timestamp=time.time(),
                        confidence=count / len(labels),
                        description=f"Cluster {cluster_id}: {count} samples",
                        data={
                            'cluster_id': int(cluster_id),
                            'center': float(center),
                            'count': int(count)
                        }
                    ))
                    
        return clusters
        
    def _calculate_reconstruction_errors(self) -> List[float]:
        """Calculate autoencoder reconstruction errors"""
        if self.encoder_weights is None:
            # Initialize simple autoencoder
            self._initialize_autoencoder()
            return []
            
        data = np.array(self.time_series)
        
        # Simple encoding (compression to smaller dimension)
        encoded = data @ self.encoder_weights
        # Decoding (reconstruction)
        reconstructed = encoded @ self.decoder_weights
        
        # Calculate errors
        errors = np.abs(data - reconstructed)
        self.reconstruction_error_history.extend(errors)
        
        return list(errors)
        
    def _initialize_autoencoder(self):
        """Initialize simple autoencoder weights"""
        if len(self.time_series) < 20:
            return
            
        data = np.array(self.time_series)
        
        # Simple linear autoencoder
        input_dim = min(10, len(data))
        hidden_dim = max(2, input_dim // 2)
        
        # Generate random orthogonal weights
        np.random.seed(42)
        self.encoder_weights = np.random.randn(input_dim, hidden_dim) * 0.1
        self.decoder_weights = self.encoder_weights.T
        
    def _fire_alert(self, event: PatternEvent):
        """Fire alert for pattern event"""
        for callback in self.alert_callbacks:
            try:
                callback(event)
            except Exception as e:
                logger.error(f"Alert callback error: {e}")
                
    def get_status(self) -> str:
        """Get pattern recognition status"""
        if self.anomaly_count > 10:
            return "CRITICAL"
        elif self.anomaly_count > 5:
            return "WARNING"
        elif self.pattern_count > 0:
            return "ELEVATED"
        else:
            return "NORMAL"
            
    def get_health_report(self) -> dict:
        """Get comprehensive pattern report"""
        return {
            'status': self.get_status(),
            'sample_count': len(self.time_series),
            'anomaly_count': self.anomaly_count,
            'pattern_count': self.pattern_count,
            'statistics': {
                'mean': float(self.mean) if self.mean else None,
                'std': float(self.std) if self.std else None,
                'baseline_mean': float(self.baseline_mean) if self.baseline_mean else None,
                'baseline_std': float(self.baseline_std) if self.baseline_std else None
            },
            'recent_values': list(self.time_series)[-10:] if self.time_series else [],
            'config': {
                'anomaly_threshold': self.config.anomaly_threshold,
                'enable_clustering': self.config.enable_clustering,
                'enable_autoencoder': self.config.enable_autoencoder
            }
        }
        
    def get_recommendations(self) -> List[str]:
        """Get recommendations based on patterns"""
        recommendations = []
        
        if self.anomaly_count > 5:
            recommendations.append("Investigate recent anomalies")
            
        if self.pattern_count > 0:
            data = list(self.time_series)
            if len(data) >= 10:
                slope, _ = np.polyfit(np.arange(10), data[-10:], 1)
                if slope < -0.1:
                    recommendations.append("Performance degradation detected")
                elif slope > 0.1:
                    recommendations.append("System performance improving")
                    
        if not recommendations:
            recommendations.append("No significant patterns detected")
            
        return recommendations
        
    def reset(self):
        """Reset pattern detection"""
        self.time_series.clear()
        self.timestamps.clear()
        self.cluster_labels.clear()
        self.reconstruction_error_history.clear()
        self.mean = None
        self.std = None
        self.baseline_mean = None
        self.baseline_std = None
        self.cluster_centers = None
        self.anomaly_count = 0
        self.pattern_count = 0
        logger.info("Pattern recognition reset")