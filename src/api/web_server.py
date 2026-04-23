"""
Flask Web Server for Browser-Based Surveillance Viewing
Provides real-time video streaming, alerts, and system controls
"""

import io
import threading
import time
import json
import logging
import numpy as np
from datetime import datetime
from flask import Flask, render_template, Response, request, jsonify
from flask_socketio import SocketIO, emit
import cv2

logger = logging.getLogger(__name__)

# Flask app setup
app = Flask(__name__)
app.config['SECRET_KEY'] = 'surveillance-secret-key'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Global state
class WebServerState:
    def __init__(self):
        self.current_frame = None
        self.frame_lock = threading.Lock()
        self.is_streaming = False
        self.alerts = []
        self.stats = {
            'fps': 0,
            'total_detections': 0,
            'critical_alerts': 0,
            'system_status': 'idle',
            'uptime': time.time(),
        }
        self.clients_connected = 0
        self.max_alerts = 100  # Keep last 100 alerts
        
    def update_frame(self, frame):
        """Thread-safe frame update"""
        with self.frame_lock:
            self.current_frame = frame.copy() if frame is not None else None
    
    def get_frame(self):
        """Thread-safe frame retrieval"""
        with self.frame_lock:
            return self.current_frame
    
    def add_alert(self, alert_type, message, severity='info', metadata=None):
        """Add alert and broadcast to WebSocket clients"""
        alert = {
            'id': len(self.alerts) + 1,
            'type': alert_type,
            'message': message,
            'severity': severity,
            'timestamp': datetime.now().isoformat(),
            'metadata': metadata or {}
        }
        
        self.alerts.append(alert)
        
        # Keep only recent alerts
        if len(self.alerts) > self.max_alerts:
            self.alerts = self.alerts[-self.max_alerts:]
        
        # Update critical alerts count
        if severity in ['critical', 'warning']:
            self.stats['critical_alerts'] += 1
        
        # Broadcast to WebSocket clients
        self._broadcast_alert(alert)
        
    def _broadcast_alert(self, alert):
        """Broadcast alert to all connected WebSocket clients"""
        try:
            socketio.emit('new_alert', alert, namespace='/alerts')
        except Exception as e:
            logger.warning(f"Failed to broadcast alert: {e}")
    
    def update_stats(self, **kwargs):
        """Update stats dictionary"""
        self.stats.update(kwargs)
    
    def get_stats(self):
        """Get current stats"""
        stats = self.stats.copy()
        stats['uptime_seconds'] = time.time() - stats['uptime']
        stats['clients_connected'] = self.clients_connected
        stats['alerts_count'] = len(self.alerts)
        return stats
    
    def get_alerts(self, limit=50):
        """Get recent alerts"""
        return self.alerts[-limit:]
    
    def clear_alerts(self):
        """Clear all alerts"""
        self.alerts = []
        self.stats['critical_alerts'] = 0

# Global state instance
state = WebServerState()


# ==================== ROUTES ====================

@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('index.html')


@app.route('/video')
def video_stream():
    """MJPEG video stream endpoint"""
    def generate():
        while True:
            frame = state.get_frame()
            if frame is not None:
                # Encode frame as JPEG
                ret, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ret:
                    frame_bytes = jpeg.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
            # Frame rate control - aim for ~20 FPS
            time.sleep(0.05)
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


# ==================== REST API ====================

@app.route('/api/stats')
def get_stats():
    """Get system statistics"""
    return jsonify(state.get_stats())


@app.route('/api/alerts')
def get_alerts():
    """Get recent alerts"""
    limit = request.args.get('limit', 50, type=int)
    return jsonify(state.get_alerts(limit))


@app.route('/api/alerts/clear', methods=['POST'])
def clear_alerts():
    """Clear all alerts"""
    state.clear_alerts()
    return jsonify({'status': 'success', 'message': 'Alerts cleared'})


@app.route('/api/status')
def get_status():
    """Get system status"""
    return jsonify({
        'status': 'running' if state.is_streaming else 'idle',
        'streaming': state.is_streaming,
        'clients': state.clients_connected,
        'uptime': time.time() - state.stats['uptime']
    })


# ==================== WEBSOCKET EVENTS ====================

@socketio.on('connect', namespace='/alerts')
def handle_connect():
    """Handle client connection"""
    state.clients_connected += 1
    logger.info(f"Client connected. Total: {state.clients_connected}")
    emit('connected', {'status': 'connected', 'clients': state.clients_connected})


@socketio.on('disconnect', namespace='/alerts')
def handle_disconnect():
    """Handle client disconnection"""
    state.clients_connected = max(0, state.clients_connected - 1)
    logger.info(f"Client disconnected. Total: {state.clients_connected}")


@socketio.on('request_alerts', namespace='/alerts')
def handle_request_alerts(data):
    """Send all recent alerts to newly connected client"""
    limit = data.get('limit', 50) if data else 50
    emit('all_alerts', {'alerts': state.get_alerts(limit)})


# ==================== API FOR MAIN PROCESS ====================

def update_frame(frame):
    """Call this from main.py to update the streaming frame"""
    state.update_frame(frame)


def update_stats(fps=0, detections=0, **kwargs):
    """Update system stats - call from main.py"""
    state.stats['fps'] = fps
    state.stats['total_detections'] += detections
    state.update_stats(**kwargs)


def send_alert(alert_type, message, severity='info', metadata=None):
    """Send alert from main.py - will be broadcast to all web clients"""
    state.add_alert(alert_type, message, severity, metadata)


def set_streaming(is_streaming):
    """Update streaming status"""
    state.is_streaming = is_streaming


def start_server(host='0.0.0.0', port=8080, debug=False):
    """Start the Flask-SocketIO server"""
    logger.info(f"Starting web server on {host}:{port}")
    socketio.run(app, host=host, port=port, debug=debug, allow_unsafe_werkzeug=True)


def run_server_thread(host='0.0.0.0', port=8080, debug=False):
    """Run server in a separate thread"""
    thread = threading.Thread(target=start_server, args=(host, port, debug), daemon=True)
    thread.start()
    return thread


# ==================== STANDALONE TEST ====================

if __name__ == '__main__':
    # Generate test frames for standalone testing
    def test_frame_generator():
        frame_count = 0
        while True:
            # Create test frame
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            frame[:] = (30, 30, 30)  # Dark background
            
            # Add some text
            cv2.putText(frame, f"Test Frame #{frame_count}", (50, 240),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(frame, f"Time: {datetime.now().strftime('%H:%M:%S')}", (50, 280),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
            
            state.update_frame(frame)
            frame_count += 1
            time.sleep(0.1)
    
    # Start test frame generator
    test_thread = threading.Thread(target=test_frame_generator, daemon=True)
    test_thread.start()
    
    # Add some test alerts
    def test_alerts():
        alerts = [
            ('zone_violation', 'Zone violation in Restricted Area', 'warning', {'zone': 'perimeter'}),
            ('weapon', 'Weapon detected', 'critical', {'class': 'knife', 'confidence': 0.92}),
            ('unknown_person', 'Unknown person detected', 'warning', {'track_id': 42}),
        ]
        for i, (at, msg, sev, meta) in enumerate(alerts):
            time.sleep(2 + i)
            state.add_alert(at, msg, sev, meta)
    
    alert_thread = threading.Thread(target=test_alerts, daemon=True)
    alert_thread.start()
    
    # Run server
    print("Starting web server at http://localhost:8080")
    start_server(port=8080, debug=True)