import base64
import json
import logging
import os
import time
from typing import Dict, List, Optional
from urllib import error, parse, request
import cv2
import numpy as np


logger = logging.getLogger(__name__)


class TelegramNotifier:
    """Sends warning messages to a Telegram chat via Bot API."""

    def __init__(
        self,
        bot_token: Optional[str] = None,
        chat_id: Optional[str] = None,
        min_interval_seconds: float = 10.0,
    ) -> None:
        self.bot_token = bot_token or os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        # Backwards compatible: support TELEGRAM_CHAT_ID (single) and TELEGRAM_CHAT_IDS (comma-separated).
        env_chat_ids = os.getenv("TELEGRAM_CHAT_IDS", "").strip()
        if env_chat_ids:
            self.chat_ids = [c.strip() for c in env_chat_ids.split(",") if c.strip()]
        else:
            single = chat_id or os.getenv("TELEGRAM_CHAT_ID", "").strip()
            self.chat_ids = [single] if single else []
        self.min_interval_seconds = float(
            os.getenv("TELEGRAM_MIN_INTERVAL_SECONDS", str(min_interval_seconds))
        )
        self.enabled = bool(self.bot_token and self.chat_ids)
        self._last_sent_at: Dict[str, float] = {}

        if not self.enabled:
            logger.info(
                "Telegram notifier disabled. Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID(S) to enable."
            )

    def _can_send(self, key: str, timestamp: float) -> bool:
        last = self._last_sent_at.get(key, 0.0)
        if timestamp - last < self.min_interval_seconds:
            return False
        self._last_sent_at[key] = timestamp
        return True

    def send_message(self, text: str, timeout_seconds: float = 5.0) -> bool:
        if not self.enabled:
            return False

        ok_any = False
        for chat_id in self.chat_ids:
            if not chat_id:
                continue
            url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
            payload = parse.urlencode(
                {
                    "chat_id": chat_id,
                    "text": text,
                }
            ).encode("utf-8")
            req = request.Request(url=url, data=payload, method="POST")
            try:
                with request.urlopen(req, timeout=timeout_seconds) as response:
                    body = response.read().decode("utf-8")
                    data = json.loads(body)
                    ok_any = ok_any or bool(data.get("ok"))
            except (error.URLError, json.JSONDecodeError, TimeoutError) as exc:
                logger.error("Failed to send Telegram message to %s: %s", chat_id, exc)
        return ok_any

    def notify_event(self, event_key: str, message: str, timestamp: Optional[float] = None) -> bool:
        ts = time.time() if timestamp is None else timestamp
        if not self._can_send(event_key, ts):
            return False
        return self.send_message(message)

    def send_photo(self, image: np.ndarray, caption: str = "", timeout_seconds: float = 10.0) -> bool:
        """Send a photo to Telegram"""
        if not self.enabled:
            return False

        # Encode image to JPEG
        _, img_encoded = cv2.imencode('.jpg', image)
        if img_encoded is None:
            return False
            
        img_bytes = img_encoded.tobytes()
        img_base64 = base64.b64encode(img_bytes).decode('utf-8')

        ok_any = False
        for chat_id in self.chat_ids:
            if not chat_id:
                continue
            url = f"https://api.telegram.org/bot{self.bot_token}/sendPhoto"
            
            # Create multipart form data
            boundary = '----WebKitFormBoundary7MA4YWxkTrZu0gW'
            body = f'--{boundary}\r\n'
            body += f'Content-Disposition: form-data; name="chat_id"\r\n\r\n{chat_id}\r\n'
            body += f'--{boundary}\r\n'
            body += f'Content-Disposition: form-data; name="photo"; filename="alert.jpg"\r\n'
            body += 'Content-Type: image/jpeg\r\n\r\n'
            
            body_bytes = body.encode('utf-8')
            img_part = img_bytes + f'\r\n--{boundary}--\r\n'.encode('utf-8')
            full_body = body_bytes + img_part
            
            req = request.Request(url=url, data=full_body, method="POST")
            req.add_header('Content-Type', f'multipart/form-data; boundary={boundary}')
            
            try:
                with request.urlopen(req, timeout=timeout_seconds) as response:
                    body = response.read().decode("utf-8")
                    data = json.loads(body)
                    ok_any = ok_any or bool(data.get("ok"))
            except (error.URLError, json.JSONDecodeError, TimeoutError) as exc:
                logger.error("Failed to send Telegram photo to %s: %s", chat_id, exc)
        
        return ok_any

    def send_alert_with_image(self, event_key: str, message: str, image: np.ndarray, 
                              timestamp: Optional[float] = None, send_photo: bool = True) -> bool:
        """Send alert message with optional image"""
        ts = time.time() if timestamp is None else timestamp
        if not self._can_send(event_key, ts):
            return False
        
        # Send message
        msg_sent = self.send_message(message)
        
        # Send photo if available
        if send_photo and image is not None and self.enabled:
            try:
                self.send_photo(image, message)
            except Exception as e:
                logger.error(f"Failed to send alert image: {e}")
        
        return msg_sent


# ===== Specialized Alert Functions =====

class AlertManager:
    """Manages different types of alerts and their Telegram notifications"""
    
    def __init__(self, telegram: TelegramNotifier):
        self.telegram = telegram
        self.alert_count = 0
        
    def alert_unknown_person(self, frame: np.ndarray, bbox: List, timestamp: float) -> bool:
        """Alert for unknown person detected"""
        self.alert_count += 1
        message = (
            f"🚨 *ALERT: Unknown Person Detected*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"⏰ Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"📍 Event: #{self.alert_count}\n\n"
            f"An unknown person has been detected by the surveillance system."
        )
        return self.telegram.send_alert_with_image(
            event_key=f"unknown_person_{self.alert_count}",
            message=message,
            image=frame,
            timestamp=timestamp
        )
        
    def alert_known_person(self, name: str, track_id: int, timestamp: float) -> bool:
        """Alert for known person (watchlist)"""
        message = (
            f"⚠️ *Watchlist Alert*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"👤 Name: {name}\n"
            f"🆔 Track ID: {track_id}\n"
            f"⏰ Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
        )
        return self.telegram.notify_event(
            event_key=f"watchlist_{name}_{track_id}",
            message=message,
            timestamp=timestamp
        )
        
    def alert_zone_violation(self, zone_name: str, track_id: int, 
                            frame: np.ndarray, timestamp: float) -> bool:
        """Alert for zone violation"""
        message = (
            f"🔴 *ZONE VIOLATION*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"📍 Zone: {zone_name}\n"
            f"🆔 Track ID: {track_id}\n"
            f"⏰ Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
        )
        return self.telegram.send_alert_with_image(
            event_key=f"zone_violation_{zone_name}_{track_id}",
            message=message,
            image=frame,
            timestamp=timestamp
        )
        
    def alert_loitering(self, zone_name: str, track_id: int, duration: float,
                       timestamp: float) -> bool:
        """Alert for loitering"""
        message = (
            f"⏱️ *LOITERING DETECTED*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"📍 Location: {zone_name}\n"
            f"🆔 Track ID: {track_id}\n"
            f"⏱️ Duration: {duration:.0f} seconds\n"
            f"⏰ Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
        )
        return self.telegram.notify_event(
            event_key=f"loitering_{zone_name}_{track_id}",
            message=message,
            timestamp=timestamp
        )
        
    def alert_unknown_vehicle(self, plate_number: str, frame: np.ndarray, 
                             timestamp: float) -> bool:
        """Alert for unknown vehicle"""
        message = (
            f"🚗 *UNKNOWN VEHICLE*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"🔢 Plate: {plate_number}\n"
            f"⏰ Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
        )
        return self.telegram.send_alert_with_image(
            event_key=f"unknown_vehicle_{plate_number}",
            message=message,
            image=frame,
            timestamp=timestamp
        )
        
    def alert_fire(self, frame: np.ndarray, timestamp: float) -> bool:
        """Alert for fire detected"""
        message = (
            f"🔥 *FIRE DETECTED*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"⚠️ WARNING: Fire detected!\n"
            f"⏰ Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"🚨 Take immediate action!"
        )
        return self.telegram.send_alert_with_image(
            event_key=f"fire_detected",
            message=message,
            image=frame,
            timestamp=timestamp
        )
        
    def alert_weapon(self, frame: np.ndarray, timestamp: float) -> bool:
        """Alert for weapon detected"""
        message = (
            f"🔫 *WEAPON DETECTED*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"⚠️ WARNING: Weapon detected!\n"
            f"⏰ Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"🚨 Take immediate action!"
        )
        return self.telegram.send_alert_with_image(
            event_key=f"weapon_detected",
            message=message,
            image=frame,
            timestamp=timestamp
        )
        
    def alert_gunshot(self, confidence: float, timestamp: float) -> bool:
        """Alert for gunshot sound"""
        message = (
            f"🔫 *GUNSHOT DETECTED*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"🎯 Confidence: {confidence*100:.0f}%\n"
            f"⏰ Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"🚨 Investigate immediately!"
        )
        return self.telegram.notify_event(
            event_key=f"gunshot_{timestamp}",
            message=message,
            timestamp=timestamp
        )
        
    def alert_glass_break(self, confidence: float, timestamp: float) -> bool:
        """Alert for glass break sound"""
        message = (
            f"🪟 *GLASS BREAK DETECTED*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"🎯 Confidence: {confidence*100:.0f}%\n"
            f"⏰ Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"⚠️ Possible break-in!"
        )
        return self.telegram.notify_event(
            event_key=f"glass_break_{timestamp}",
            message=message,
            timestamp=timestamp
        )
        
    def alert_scream(self, confidence: float, timestamp: float) -> bool:
        """Alert for scream sound"""
        message = (
            f"😱 *SCREAM DETECTED*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"🎯 Confidence: {confidence*100:.0f}%\n"
            f"⏰ Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"🚨 Possible emergency!"
        )
        return self.telegram.notify_event(
            event_key=f"scream_{timestamp}",
            message=message,
            timestamp=timestamp
        )
        
    def alert_anomaly(self, anomaly_type: str, message_text: str, 
                     frame: np.ndarray, timestamp: float) -> bool:
        """General anomaly alert"""
        message = (
            f"⚠️ *{anomaly_type.upper()}*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"{message_text}\n"
            f"⏰ Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
        )
        return self.telegram.send_alert_with_image(
            event_key=f"anomaly_{anomaly_type}_{timestamp}",
            message=message,
            image=frame,
            timestamp=timestamp
        )
        
    def alert_aggression(self, track_id: int, confidence: float, 
                        frame: np.ndarray, timestamp: float) -> bool:
        """Alert for aggressive behavior detected"""
        message = (
            f"👊 *AGGRESSION DETECTED*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"🆔 Track ID: {track_id}\n"
            f"🎯 Confidence: {confidence*100:.0f}%\n"
            f"⏰ Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"⚠️ Possible violent behavior!"
        )
        return self.telegram.send_alert_with_image(
            event_key=f"aggression_{track_id}_{timestamp}",
            message=message,
            image=frame,
            timestamp=timestamp
        )
        
    def alert_stalking(self, track_id_1: int, track_id_2: int, 
                       duration: float, timestamp: float) -> bool:
        """Alert for stalking/following behavior"""
        message = (
            f"🔎 *STALKING DETECTED*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"👤 Person 1 (ID): {track_id_1}\n"
            f"👤 Person 2 (ID): {track_id_2}\n"
            f"⏱️ Duration: {duration:.1f} seconds\n"
            f"⏰ Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"⚠️ Possible harassment!"
        )
        return self.telegram.notify_event(
            event_key=f"stalking_{track_id_1}_{track_id_2}_{timestamp}",
            message=message,
            timestamp=timestamp
        )
        
    def alert_abandoned_object(self, duration: float, class_name: str,
                               frame: np.ndarray, timestamp: float) -> bool:
        """Alert for abandoned object"""
        message = (
            f"📦 *ABANDONED OBJECT*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"🔍 Object: {class_name}\n"
            f"⏱️ Stationary for: {duration:.0f} seconds\n"
            f"⏰ Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"⚠️ Possible threat!"
        )
        return self.telegram.send_alert_with_image(
            event_key=f"abandoned_{timestamp}",
            message=message,
            image=frame,
            timestamp=timestamp
        )
        
    def alert_running(self, track_id: int, speed: float,
                      frame: np.ndarray, timestamp: float) -> bool:
        """Alert for running person (suspicious)"""
        message = (
            f"🏃 *RUNNING DETECTED*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"🆔 Track ID: {track_id}\n"
            f"⚡ Speed: {speed:.0f} px/s\n"
            f"⏰ Time: {time.strftime('%Y-%m-%d %H:%M:%S')}"
        )
        return self.telegram.send_alert_with_image(
            event_key=f"running_{track_id}_{timestamp}",
            message=message,
            image=frame,
            timestamp=timestamp
        )
        
    def alert_fall(self, track_id: int, frame: np.ndarray, timestamp: float) -> bool:
        """Alert for person fallen"""
        message = (
            f"⚠️ *FALL DETECTED*\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"🆔 Track ID: {track_id}\n"
            f"⏰ Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"🚨 Person may need assistance!"
        )
        return self.telegram.send_alert_with_image(
            event_key=f"fall_{track_id}_{timestamp}",
            message=message,
            image=frame,
            timestamp=timestamp
        )

