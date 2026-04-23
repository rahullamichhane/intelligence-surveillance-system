"""
Alert Manager
Telegram notifications + Sound alerts
"""
import logging
import os
import time
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Try to import sounddevice
try:
    import sounddevice as sd
    SOUND_AVAILABLE = True
except ImportError:
    SOUND_AVAILABLE = False
    logger.warning("sounddevice not available - no audio alerts")


class AlertManager:
    """Manage alerts: Telegram + Sound"""
    
    def __init__(self, telegram_notifier=None):
        self.telegram = telegram_notifier
        self.last_alert_time = 0.0
        self.alert_cooldown = 5.0  # seconds between alerts
        
        # Alert history
        self.alert_history: List[Dict] = []
        
    def send_alert(self, message: str, level: str = "warning", 
                 bbox: List[int] = None, frame=None) -> bool:
        """Send alert via Telegram and/or sound"""
        timestamp = time.time()
        
        # Check cooldown
        if timestamp - self.last_alert_time < self.alert_cooldown:
            return False
            
        self.last_alert_time = timestamp
        
        # Format message
        if level == "critical":
            prefix = "🚨 CRITICAL ALERT: "
            self._play_alert_sound("critical")
        elif level == "warning":
            prefix = "⚠️ WARNING: "
            self._play_alert_sound("warning")
        else:
            prefix = "ℹ️ INFO: "
            
        full_message = f"{prefix}{message}"
        
        # Add bbox info if available
        if bbox and len(bbox) == 4:
            full_message += f" | bbox: {bbox}"
            
        # Send Telegram
        telegram_sent = False
        if self.telegram and hasattr(self.telegram, 'send_message'):
            try:
                telegram_sent = self.telegram.send_message(full_message)
            except Exception as e:
                logger.error(f"Telegram send failed: {e}")
                
        # Store history
        self.alert_history.append({
            'message': message,
            'level': level,
            'timestamp': timestamp,
            'telegram_sent': telegram_sent
        })
        
        return True
        
    def _play_alert_sound(self, level: str):
        """Play alert sound"""
        if not SOUND_AVAILABLE:
            return
            
        try:
            if level == "critical":
                # Critical: 3 short beeps
                self._beep(800, 0.1)
                time.sleep(0.1)
                self._beep(800, 0.1)
                time.sleep(0.1)
                self._beep(800, 0.2)
            elif level == "warning":
                # Warning: 2 beeps
                self._beep(600, 0.15)
                time.sleep(0.1)
                self._beep(600, 0.15)
            else:
                # Info: 1 beep
                self._beep(400, 0.1)
                
        except Exception as e:
            logger.error(f"Sound play failed: {e}")
            
    def _beep(self, frequency: float, duration: float):
        """Play a beep tone"""
        if not SOUND_AVAILABLE:
            return
            
        try:
            # Simple sine wave using numpy
            import numpy as np
            sample_rate = 44100
            t = np.linspace(0, duration, int(sample_rate * duration))
            tone = (np.sin(2 * np.pi * frequency * t) * 0.5 * 32767).astype(np.int16)
            
            sd.play(tone, sample_rate)
            sd.wait()
            
        except Exception as e:
            pass  # Silent fail
            
    def get_alert_stats(self) -> Dict:
        """Get alert statistics"""
        total = len(self.alert_history)
        critical = sum(1 for a in self.alert_history if a.get('level') == 'critical')
        warning = sum(1 for a in self.alert_history if a.get('level') == 'warning')
        
        return {
            'total_alerts': total,
            'critical': critical,
            'warning': warning,
            'last_alert': self.alert_history[-1] if self.alert_history else None
        }


def create_alert_manager(telegram_notifier=None) -> AlertManager:
    """Factory function"""
    return AlertManager(telegram_notifier)