"""
Predictive Analytics Module
Trend forecasting, predictive modeling, and risk scoring
"""
import time
import logging
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Tuple
from collections import deque
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


@dataclass
class PredictiveConfig:
    """Configuration for predictive analytics"""
    forecast_horizon_hours: int = 24           # Hours to forecast
    min_samples_for_prediction: int = 30       # Min samples for forecast
    history_size: int = 500                   # History buffer
    enable_arima: bool = True                 # Enable ARIMA-style prediction
    enable_exponential_smoothing: bool = True  # Enable exponential smoothing
    enable_seasonal: bool = True              # Enable seasonal detection
    seasonal_period: int = 24              # Seasonal period (hours)
    confidence_level: float = 0.95           # Confidence interval
    
    @classmethod
    def from_config(cls, config_path: str = "config/predictive_config.yaml"):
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


class ForecastResult:
    """Forecast result"""
    metric: str
    current_value: float
    forecast_values: List[float]
    confidence_lower: List[float]
    confidence_upper: List[float]
    trend: str              # increasing, decreasing, stable
    trend_slope: float
    seasonal_pattern: bool
    risk_score: float      # 0-1 risk of anomaly
    
    def to_dict(self) -> dict:
        return {
            'metric': self.metric,
            'current_value': self.current_value,
            'forecast_values': self.forecast_values,
            'confidence_lower': self.confidence_lower,
            'confidence_upper': self.confidence_upper,
            'trend': self.trend,
            'trend_slope': self.trend_slope,
            'seasonal_pattern': self.seasonal_pattern,
            'risk_score': self.risk_score
        }


class PredictiveAnalytics:
    """
    Predictive analytics for forecasting trends and anomalies
    Uses time-series analysis and statistical methods
    """
    
    def __init__(self, config: PredictiveConfig = None):
        self.config = config or PredictiveConfig()
        self.enabled = True
        
        # Time series data per metric
        self.time_series: Dict[str, deque] = {}
        self.timestamps: Dict[str, deque] = {}
        
        # Forecasting model state
        self.forecasts: Dict[str, ForecastResult] = {}
        self.baselines: Dict[str, Dict] = {}
        
        # Exponential smoothing state
        self.smoothing_state: Dict[str, Dict] = {}
        
        # Trend detection
        self.trend_history: deque = deque(maxlen=100)
        
        # Forecasting state
        self.forecast_count = 0
        self.last_forecast_time = time.time()
        
        # Callbacks
        self.callbacks: List[Callable] = []
        
    def register_callback(self, callback: Callable):
        """Register callback for forecast alerts"""
        self.callbacks.append(callback)
        
    def add_sample(self, metric: str, value: float, timestamp: float = None) -> Dict:
        """
        Add a data sample for a metric
        Returns forecast results
        """
        timestamp = timestamp or time.time()
        
        # Initialize metric history
        if metric not in self.time_series:
            self.time_series[metric] = deque(maxlen=self.config.history_size)
            self.timestamps[metric] = deque(maxlen=self.config.history_size)
            self.smoothing_state[metric] = {'level': None, 'trend': None, 'seasonal': None}
            
        self.time_series[metric].append(value)
        self.timestamps[metric].append(timestamp)
        
        results = {'forecasts': {}, 'status': 'ok'}
        
        # Generate forecasts when enough data
        if len(self.time_series[metric]) >= self.config.min_samples_for_prediction:
            if len(self.time_series[metric]) % 10 == 0:
                forecast = self._generate_forecast(metric)
                if forecast:
                    results['forecasts'][metric] = forecast
                    self.forecasts[metric] = forecast
                    self.forecast_count += 1
                    
        return results
        
    def _generate_forecast(self, metric: str) -> Optional[ForecastResult]:
        """Generate forecast for metric"""
        if metric not in self.time_series:
            return None
            
        data = np.array(self.time_series[metric])
        timestamps = np.array(self.timestamps[metric])
        
        if len(data) < self.config.min_samples_for_prediction:
            return None
            
        current_value = float(data[-1])
        
        # 1. Exponential smoothing forecast
        forecast_exp = self._exponential_smoothing(data)
        
        # 2. Linear trend forecast
        forecast_linear, trend_slope = self._linear_trend_forecast(data)
        
        # 3. Seasonal detection
        seasonal = self._detect_seasonality(data)
        
        # Combine forecasts
        if forecast_exp is not None and forecast_linear is not None:
            # Weighted average
            forecast_values = (forecast_exp + forecast_linear) / 2
        else:
            forecast_values = forecast_exp or forecast_linear
            if forecast_values is None:
                return None
                
        # Determine trend
        if abs(trend_slope) < 0.05:
            trend = 'stable'
        elif trend_slope > 0:
            trend = 'increasing'
        else:
            trend = 'decreasing'
            
        # Calculate confidence intervals
        std = np.std(data)
        z = 1.96 for 95% confidence (approximate)
        
        confidence_lower = forecast_values - 1.96 * std
        confidence_upper = forecast_values + 1.96 * std
        
        # Calculate risk score
        risk_score = self._calculate_risk(data, trend_slope)
        
        # Set baseline if not exists
        if metric not in self.baselines:
            self.baselines[metric] = {
                'mean': np.mean(data[:min(20, len(data))]),
                'std': np.std(data[:min(20, len(data))])
            }
            
        return ForecastResult(
            metric=metric,
            current_value=current_value,
            forecast_values=forecast_values.tolist() if hasattr(forecast_values, 'tolist') else [forecast_values],
            confidence_lower=confidence_lower.tolist() if hasattr(confidence_lower, 'tolist') else [confidence_lower],
            confidence_upper=confidence_upper.tolist() if hasattr(confidence_upper, 'tolist') else [confidence_upper],
            trend=trend,
            trend_slope=trend_slope,
            seasonal_pattern=seasonal,
            risk_score=risk_score
        )
        
    def _exponential_smoothing(self, data: np.ndarray) -> Optional[np.ndarray]:
        """Exponential smoothing forecast"""
        if not self.config.enable_exponential_smoothing:
            return None
            
        n = len(data)
        alpha = 0.3  # Smoothing factor
        
        # Simple exponential smoothing
        level = self.smoothing_state.get('level', data[0])
        
        for i in range(1, n):
            level = alpha * data[i] + (1 - alpha) * level
            
        self.smoothing_state['level'] = level
        
        # Forecast next few points
        forecast = np.full(self.config.forecast_horizon_hours, level)
        
        return forecast
        
    def _linear_trend_forecast(self, data: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
        """Linear trend forecast"""
        n = len(data)
        x = np.arange(n)
        
        # Fit linear regression
        slope, intercept = np.polyfit(x, data, 1)
        
        # Forecast
        future_x = np.arange(n, n + self.config.forecast_horizon_hours)
        forecast = slope * future_x + intercept
        
        return forecast, slope
        
    def _detect_seasonality(self, data: np.ndarray) -> bool:
        """Detect seasonal patterns"""
        if not self.config.enable_seasonal or len(data) < self.config.seasonal_period * 2:
            return False
            
        period = self.config.seasonal_period
        
        # Calculate autocorrelation at seasonal lag
        mean = np.mean(data)
        
        if mean == 0:
            return False
            
        c0 = np.sum((data - mean) ** 2)
        if c0 == 0:
            return False
            
        # Autocorrelation at lag = period
        c = np.sum((data[:-period] - mean) * (data[period:] - mean))
        acf = c / c0
        
        return abs(acf) > 0.5
        
    def _calculate_risk(self, data: np.ndarray, trend_slope: float) -> float:
        """Calculate risk score based on recent data and trends"""
        # Recent variance
        if len(data) < 10:
            return 0.0
            
        recent = data[-10:]
        recent_std = np.std(recent)
        
        if self.baselines:
            baseline_std = list(self.baselines.values())[0]['std']
        else:
            baseline_std = 1.0
            
        # Risk from variance increase
        variance_risk = min(1.0, recent_std / (baseline_std + 1e-6))
        
        # Risk from trend
        if abs(trend_slope) > 0.2:
            trend_risk = min(1.0, abs(trend_slope) * 2)
        else:
            trend_risk = 0.0
            
        # Combined risk
        risk = (variance_risk + trend_risk) / 2
        
        return min(1.0, risk)
        
    def get_forecast(self, metric: str) -> Optional[ForecastResult]:
        """Get current forecast for metric"""
        return self.forecasts.get(metric)
        
    def get_all_forecasts(self) -> Dict[str, ForecastResult]:
        """Get all forecasts"""
        return self.forecasts
        
    def predict_next(self, metric: str, steps: int = 1) -> Optional[float]:
        """Predict next value for metric"""
        if metric not in self.forecasts:
            return None
            
        forecast = self.forecasts[metric]
        
        if steps <= len(forecast.forecast_values):
            return forecast.forecast_values[steps - 1]
            
        return None
        
    def get_trend(self, metric: str) -> str:
        """Get trend for metric"""
        if metric not in self.forecasts:
            return 'unknown'
            
        return self.forecasts[metric].trend
        
    def get_risk_score(self, metric: str) -> float:
        """Get risk score for metric"""
        if metric not in self.forecasts:
            return 0.0
            
        return self.forecasts[metric].risk_score
        
    def get_overall_risk(self) -> float:
        """Get overall system risk score"""
        if not self.forecasts:
            return 0.0
            
        risks = [f.risk_score for f in self.forecasts.values()]
        return max(risks) if risks else 0.0
        
    def _fire_alert(self, event_type: str, message: str):
        """Fire alert"""
        for callback in self.callbacks:
            try:
                callback(event_type, message)
            except Exception as e:
                logger.error(f"Alert callback error: {e}")
                
    def get_status(self) -> str:
        """Get predictive analytics status"""
        risk = self.get_overall_risk()
        
        if risk >= 0.7:
            return 'critical'
        elif risk >= 0.4:
            return 'warning'
        elif risk >= 0.2:
            return 'elevated'
        else:
            return 'normal'
            
    def get_health_report(self) -> dict:
        """Get predictive analytics report"""
        return {
            'status': self.get_status(),
            'overall_risk': self.get_overall_risk(),
            'forecast_count': self.forecast_count,
            'metrics': list(self.time_series.keys()),
            'forecasts': {m: f.to_dict() for m, f in self.forecasts.items()},
            ' baselines': 'calculated in method',
            'config': {
                'forecast_horizon_hours': self.config.forecast_horizon_hours,
                'enable_seasonal': self.config.enable_seasonal
            }
        }
        
    def get_recommendations(self) -> List[str]:
        """Get recommendations based on forecasts"""
        recommendations = []
        
        for metric, forecast in self.forecasts.items():
            if forecast.risk_score > 0.6:
                recommendations.append(f"Monitor {metric} closely - high risk detected")
                
            if forecast.trend == 'increasing' and forecast.trend_slope > 0.1:
                recommendations.append(f"{metric} trending upward")
            elif forecast.trend == 'decreasing' and forecast.trend_slope < -0.1:
                recommendations.append(f"{metric} trending downward")
                
            if forecast.seasonal_pattern:
                recommendations.append(f"Seasonal pattern detected in {metric}")
                
        if not recommendations:
            recommendations.append("No significant predictions")
            
        return recommendations
        
    def reset(self):
        """Reset predictive analytics"""
        self.time_series.clear()
        self.timestamps.clear()
        self.forecasts.clear()
        self.baselines.clear()
        self.smoothing_state.clear()
        self.forecast_count = 0
        logger.info("Predictive analytics reset")