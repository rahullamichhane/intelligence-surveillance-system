import cv2
import time
import argparse
import logging
import os
from pathlib import Path
import numpy as np

from src.core.analyzer import AnomalyAnalyzer
from src.core.behavioral_analyzer import BehavioralAnalyzer
from src.edge.edge_processor import EdgeProcessor, EdgeConfig
from src.edge.stream_manager import StreamManager, StreamConfig
from src.edge.bandwidth_optimizer import BandwidthOptimizer, BandwidthConfig
from src.edge.distributed_tracker import DistributedTracker
from src.privacy.privacy_masker import PrivacyMasker
from src.privacy.edge_storage import EdgeStorage
from src.core.detector import ObjectDetector
from src.core.hazard_detector import HazardDetector
from src.core.specialized_detector import SpecializedDetector
from src.core.tracker import MultiObjectTracker
from src.core.watchlist import WatchlistManager
from src.core.zone_detection import ZoneManager, Zone, ZoneTemplates
from src.models.pose_estimator import PoseEstimator
from src.models.hand_gesture import HandGestureZoom
from src.models.interactive_zoom import InteractiveZoom
from src.models.face_recognition import FaceRecognitionSystem
from src.models.license_plate import ANPRSystem
from src.models.audio_detector import AudioAnalytics, create_audio_analytics
from src.utils.telegram_notifier import TelegramNotifier
from src.utils.telegram_notifier import AlertManager as AlertManager
from src.utils.video_processor import VideoProcessor
from src.utils.visualization import Visualizer
from src.utils.analytics import SurveillanceAnalytics, create_analytics
from src.cameras.camera_manager import CameraManager
from src.system_health.predictive_maintenance import PredictiveMaintenance, HealthConfig
from src.system_health.lens_integrity import LensIntegrity, LensHealthConfig
from src.system_health.failure_prediction import FailurePrediction, FailurePredictionConfig
from src.cv.computer_vision import ComputerVision, CVConfig
from src.crowd.crowd_analytics import CrowdAnalytics, CrowdConfig
from src.vehicle.vehicle_intelligence import VehicleIntelligence, VehicleConfig
from src.anomaly.anomaly_detector import AnomalyDetector, AnomalyConfig
from src.recognition.enhanced_recognition import EnhancedRecognition, RecognitionConfig
from src.query.nl_query import QueryMatcher, create_query_matcher
from src.utils.alert_manager import AlertManager as NLAlertManager, create_alert_manager
from src.utils.headless import set_headless, is_headless, get_output_dir, has_display
from src.api import web_server

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _ensure_test_video(path: str, seconds: int = 6, fps: int = 20) -> bool:
    video_path = Path(path)
    if video_path.exists():
        return True

    width, height = 960, 540
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        return False

    total_frames = max(1, seconds * fps)
    for i in range(total_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        t = i / max(1, total_frames - 1)
        cx = int(120 + t * (width - 240))
        cy = int(height / 2 + 80 * np.sin(2 * np.pi * t * 2))
        cv2.rectangle(frame, (40, 60), (340, 220), (35, 35, 35), -1)
        cv2.circle(frame, (cx, cy), 48, (0, 200, 255), -1)
        cv2.putText(frame, "Synthetic Test Clip", (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(frame, f"frame={i:03d}", (60, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 220, 220), 2)
        writer.write(frame)
    writer.release()
    return video_path.exists()


def find_available_cameras():
    print(" Looking for available cameras...")
    working_cameras = []
    
    for i in range(5):
        cap = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                working_cameras.append(i)
                print(f"   Camera found at index {i}")
            cap.release()
        else:
            print(f"   No camera at index {i}")
    
    return working_cameras


def setup_zones(width: int, height: int, config_path: str = "config/zones.json") -> ZoneManager:
    """Setup zone detection with default zones"""
    zone_manager = ZoneManager(config_path)
    
    # Add default zones if none exist
    if not zone_manager.zones:
        entry, exit_zone = ZoneTemplates.entry_exit(width, height)
        zone_manager.add_zone(entry)
        zone_manager.add_zone(exit_zone)
        
        # Add restricted perimeter
        perimeter = ZoneTemplates.restricted_perimeter(width, height)
        zone_manager.add_zone(perimeter)
        
        logger.info("Created default zones")
    
    return zone_manager


def main():
    parser = argparse.ArgumentParser(description='Intelligent Surveillance System - Advanced')
    parser.add_argument('--source', type=str, default='0',
                       help='Camera index (0,1,2), video file, or RTSP URL')
    parser.add_argument('--list-cameras', action='store_true',
                       help='List available cameras and exit')
    parser.add_argument('--test-mode', action='store_true',
                       help='Use test video instead of camera')
    parser.add_argument('--multi-camera', action='store_true',
                       help='Enable multi-camera grid view')
    parser.add_argument('--face-recognition', action='store_true', default=True,
                       help='Enable face recognition')
    parser.add_argument('--anpr', action='store_true',
                       help='Enable license plate recognition')
    parser.add_argument('--audio', action='store_true',
                       help='Enable audio analytics')
    parser.add_argument('--zones', action='store_true', default=True,
                       help='Enable zone detection')
    parser.add_argument('--analytics', action='store_true', default=True,
                       help='Enable analytics and heatmaps')
    parser.add_argument('--behavioral', action='store_true', default=True,
                       help='Enable behavioral analysis (aggression, stalking, anomalies)')
    parser.add_argument('--edge-mode', action='store_true', default=False,
                       help='Enable edge-based processing (ultra-low latency)')
    parser.add_argument('--bandwidth-limit', type=int, default=1000,
                       help='Maximum bandwidth in Kbps for edge mode')
    parser.add_argument('--distributed-tracking', action='store_true', default=False,
                       help='Enable distributed cross-camera tracking')
    parser.add_argument('--privacy-masking', action='store_true', default=False,
                       help='Enable privacy masking for faces')
    parser.add_argument('--local-storage', action='store_true', default=False,
                       help='Enable edge-only local storage')
    parser.add_argument('--system-health', action='store_true', default=True,
                       help='Enable system health monitoring')
    parser.add_argument('--lens-integrity', action='store_true', default=True,
                       help='Enable lens integrity monitoring')
    parser.add_argument('--failure-prediction', action='store_true', default=True,
                       help='Enable failure prediction')
    parser.add_argument('--cv-enhanced', action='store_true', default=True,
                       help='Enable computer vision enhancements')
    parser.add_argument('--crowd-analytics', action='store_true', default=True,
                       help='Enable crowd analytics')
    parser.add_argument('--vehicle-intelligence', action='store_true', default=True,
                       help='Enable vehicle intelligence')
    parser.add_argument('--anomaly-detection', action='store_true', default=True,
                       help='Enable anomaly detection')
    parser.add_argument('--enhanced-recognition', action='store_true', default=True,
                       help='Enable enhanced recognition')
    parser.add_argument('--nl-queries', action='store_true', default=True,
                       help='Enable NL query alerts')
    parser.add_argument('--headless', action='store_true', default=False,
                       help='Run without display (for servers/containers)')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Directory to save frames in headless mode')
    parser.add_argument('--web', action='store_true', default=False,
                       help='Enable web server for browser viewing')
    parser.add_argument('--port', type=int, default=8080,
                       help='Web server port (default: 8080)')

    args = parser.parse_args()

    if args.list_cameras:
        find_available_cameras()
        return
    
    # Initialize headless mode
    if args.headless:
        set_headless(True, args.output_dir)
        print(" Running in HEADLESS mode (no display)")
    elif not has_display():
        print(" WARNING: No DISPLAY found. Using headless mode.")
        set_headless(True, args.output_dir)
        args.headless = True
    
    # Determine output directory message
    if args.headless and args.output_dir:
        print(f" Output directory: {args.output_dir}")
    
    # Start web server if enabled
    if args.web:
        print(f" Starting web server on port {args.port}")
        web_server.run_server_thread(host='0.0.0.0', port=args.port, debug=False)
        web_server.set_streaming(True)
        print(f"   Web dashboard: http://localhost:{args.port}")
    
    print(" Starting Intelligent Surveillance System - Advanced Edition")
    print("Press 'q' to quit, 's' to save frame, 'p' to pause, 'g' for grid view")
    
   
    print("\n Initializing components...")
    
    # Core detection
    detector = ObjectDetector()
    analyzer = AnomalyAnalyzer()
    specialized_detector = SpecializedDetector()
    pose_estimator = PoseEstimator()
    tracker = MultiObjectTracker()
    watchlist = WatchlistManager()
    hazard_detector = HazardDetector.from_config("config/detection_config.yaml")
    hand_zoom = HandGestureZoom()
    interactive_zoom = InteractiveZoom()
    visualizer = Visualizer()
    telegram = TelegramNotifier()
    alert_manager = AlertManager(telegram)
    
    # Debug: Telegram not enabled message if no chat IDs configured here add token and chat ID to enable
    if not telegram.enabled:
        print("  Telegram alerts DISABLED - Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID environment variables")
    else:
        print(f"✓ Telegram enabled - {len(telegram.chat_ids)} chat ID(s) configured")
    
    # Advanced features
    face_system = FaceRecognitionSystem() if args.face_recognition else None
    anpr_system = ANPRSystem() if args.anpr else None
    behavioral_analyzer = BehavioralAnalyzer() if args.behavioral else None
    if behavioral_analyzer:
        print("  Behavioral analysis enabled (aggression, stalking, anomalies)")
    
    # Edge-based processing
    edge_processor = None
    bandwidth_optimizer = None
    if args.edge_mode:
        edge_config = EdgeConfig.from_config("config/edge_config.yaml")
        edge_config.max_bandwidth_kbps = args.bandwidth_limit
        edge_processor = EdgeProcessor(detector.detect, edge_config)
        bandwidth_optimizer = BandwidthOptimizer(BandwidthConfig.from_config("config/edge_config.yaml"))
        bandwidth_optimizer.config.max_bandwidth_kbps = args.bandwidth_limit
        print(f"  Edge mode enabled (bandwidth: {args.bandwidth_limit} Kbps)")
    
    # Distributed tracking
    distributed_tracker = None
    if args.distributed_tracking:
        distributed_tracker = DistributedTracker()
        print("  Distributed cross-camera tracking enabled")
    
    # Privacy masking
    privacy_masker = None
    if args.privacy_masking:
        privacy_masker = PrivacyMasker()
        print("  Privacy masking enabled (faces will be blurred)")
    
    # Edge-only storage
    edge_storage = None
    if args.local_storage:
        edge_storage = EdgeStorage()
        print("  Edge-only storage enabled")
    # Audio analytics with alert callback
    if args.audio:
        def audio_alert_callback(event):
            if event.event_type == "gunshot":
                alert_manager.alert_gunshot(event.confidence, event.timestamp.timestamp())
            elif event.event_type == "glass_break":
                alert_manager.alert_glass_break(event.confidence, event.timestamp.timestamp())
            elif event.event_type == "scream":
                alert_manager.alert_scream(event.confidence, event.timestamp.timestamp())
        
        audio_analytics = create_audio_analytics(audio_alert_callback)
        audio_analytics.start_listening()
        print(" Audio analytics enabled")
    else:
        audio_analytics = None
    
    # Zone detection
    zone_manager = setup_zones(960, 540) if args.zones else None
    
    # Analytics
    analytics = create_analytics((960, 540)) if args.analytics else None
    
    # Multi-camera manager
    camera_manager = None
    if args.multi_camera:
        camera_manager = CameraManager(max_cameras=4)
        camera_manager.add_camera("cam0", 0, "Main Camera")
        print("  Multi-camera grid enabled")
    
    # System health monitoring
    system_health = None
    lens_integrity = None
    failure_prediction = None
    
    if args.system_health:
        system_health = PredictiveMaintenance()
        print("  System health monitoring enabled")
        
    if args.lens_integrity:
        lens_integrity = LensIntegrity()
        print("  Lens integrity monitoring enabled")
        
    if args.failure_prediction and system_health:
        failure_prediction = FailurePrediction()
        system_health.register_failure_predictor(failure_prediction)
        print("  Failure prediction enabled")
    
    # Computer vision enhancements
    cv_processor = None
    if args.cv_enhanced:
        cv_processor = ComputerVision()
        print("  Computer vision enhancements enabled")
    
    # Crowd analytics
    crowd_analytics = None
    if args.crowd_analytics:
        crowd_analytics = CrowdAnalytics()
        print("  Crowd analytics enabled")
    
    # Vehicle intelligence
    vehicle_intelligence = None
    if args.vehicle_intelligence:
        vehicle_intelligence = VehicleIntelligence()
        print("  Vehicle intelligence enabled")
    
    # Anomaly detection
    anomaly_detector = None
    if args.anomaly_detection:
        anomaly_detector = AnomalyDetector()
        print("  Anomaly detection enabled")
    
    # Enhanced recognition
    enhanced_recognition = None
    if args.enhanced_recognition:
        enhanced_recognition = EnhancedRecognition()
        print("  Enhanced recognition enabled")
    
    # NL Query processor with alert manager
    query_matcher = None
    nl_alert_manager = None  # Alert manager for NL queries
    if args.nl_queries:
        # Create query matcher
        query_matcher = create_query_matcher()
        
        # Add default dangerous queries
        default_queries = [
            "Find a person wearing helmet",
            "Find a person wearing mask",
            "Find a person with gun",
            "Find a person with pistol",
            "Find a person with machine-gun",
        ]
        for q in default_queries:
            query_matcher.add_query(q)
        
        # Create alert manager for NL queries (uses existing telegram)
        nl_alert_manager = create_alert_manager(telegram)
        print("  NL Query alerts enabled")
        print(f"   Monitoring: {len(default_queries)} queries")

    # Start audio if enabled
    if audio_analytics:
        audio_analytics.start_listening()
        print("   Audio analytics enabled")
    
    # Telegram startup message
    startup_message = os.getenv("TELEGRAM_STARTUP_MESSAGE", "").strip()
    if startup_message:
        telegram.send_message(startup_message)
    
    # Determine source
    if args.test_mode:
        source = "test_video.mp4"
        _ensure_test_video(source)
        print(f" Using test video: {source}")
    else:
        source = args.source
        if source.isdigit():
            source = int(source)
            print(f" Using camera index: {source}")
    
    # Initialize video processor
    try:
        if isinstance(source, int):
            processor = VideoProcessor(source=source, api_preference=cv2.CAP_AVFOUNDATION)
        else:
            processor = VideoProcessor(source=source)
        
        width, height, fps = processor.open_stream()
        print(f"   Stream: {width}x{height} @ {fps:.1f}FPS")
        
        # Initialize interactive zoom with frame size
        interactive_zoom.set_frame_size(width, height)
        print("   Interactive zoom enabled (click to zoom)")
        
    except Exception as e:
        print(f" Failed to open video source: {e}")
        print("\n Troubleshooting tips:")
        print("1. Check camera permissions in System Settings → Privacy → Camera")
        print("2. Try a different camera index: python main.py --source 1")
        print("3. List available cameras: python main.py --list-cameras")
        print("4. Use test mode: python main.py --test-mode")
        return
    
    # FPS calculation
    prev_time = time.time()
    frame_count = 0
    fps_display = 0
    
    # State
    paused = False
    grid_view = args.multi_camera
    
    # Background color for stats
    stats_bg_color = (40, 40, 40)
    
    # Setup mouse callback for interactive zoom
    if not is_headless():
        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                # Click on detected object to zoom
                interactive_zoom.handle_click(x, y, detections)
            elif event == cv2.EVENT_RBUTTONDOWN:
                # Right-click to reset zoom
                interactive_zoom.reset_zoom()
            elif event == cv2.EVENT_MOUSEWHEEL:
                # Scroll to adjust zoom level
                if flags > 0:
                    interactive_zoom.adjust_zoom(0.3)
                else:
                    interactive_zoom.adjust_zoom(-0.3)
        
        cv2.namedWindow('Surveillance System')
        cv2.setMouseCallback('Surveillance System', mouse_callback)
        print("   Click on objects to zoom | Right-click to reset | Scroll to adjust")
    
    try:
        while True:
            if not paused:
                # Read frame
                ret, frame = processor.read_frame()
                if not ret:
                    print("XXXX Failed to read frame")
                    break
                
                h, w = frame.shape[:2]
                frame_ts = time.time()
                
                # Update interactive zoom frame size (may have changed)
                interactive_zoom.set_frame_size(w, h)
                
                # Apply interactive zoom (click-to-zoom) if enabled
                frame = interactive_zoom.apply_zoom(frame)
                
                # Hand gesture zoom (pinch gesture zoom)
                zoom_factor, _ = hand_zoom.process_frame(frame)
                frame = hand_zoom.apply_zoom(frame, zoom_factor)
                
                # System health monitoring
                if system_health:
                    latency = (time.time() - frame_ts) * 1000
                    system_health.process_frame(frame, latency)
                    
                # Lens integrity monitoring
                if lens_integrity:
                    lens_result = lens_integrity.process_frame(frame)
                    frame = visualizer.draw_lens_health(frame, lens_result)
                
                # Object detection
                detections, _ = detector.detect(frame)
                
                # Computer vision enhancements
                if cv_processor:
                    cv_result = cv_processor.process_frame(frame, detections)
                    frame = cv_result.get('enhanced', frame)
                
                # Edge-based processing (ultra-low latency)
                if edge_processor:
                    edge_result = edge_processor.get_latest_result()
                    if edge_result and not edge_result.skipped:
                        # Use edge-processed detections
                        detections = edge_result.detections + detections
                        edge_stats = edge_processor.get_stats()
                
                # Distributed tracking
                if distributed_tracker:
                    detections = distributed_tracker.process_detections(
                        detections, "cam0", frame_ts, frame
                    )
                
                # Pose estimation
                pose_outputs = pose_estimator.estimate(frame)
                detections = pose_estimator.attach_to_detections(detections, pose_outputs)
                
                # Multi-object tracking
                detections = tracker.attach_ids(detections, frame)
                
                # Crowd analytics
                if crowd_analytics:
                    crowd_result = crowd_analytics.analyze(detections, frame, frame_ts)
                    frame = visualizer.draw_crowd_status(frame, crowd_result)
                
                # Vehicle intelligence
                if vehicle_intelligence:
                    vehicle_result = vehicle_intelligence.process(detections, frame, frame_ts)
                    frame = visualizer.draw_vehicle_status(frame, vehicle_result)
                
                # Anomaly detection
                if anomaly_detector:
                    anomaly_result = anomaly_detector.detect(detections, frame, frame_ts)
                    frame = visualizer.draw_anomaly_status(frame, anomaly_result)
                
                # Enhanced recognition
                if enhanced_recognition:
                    rec_result = enhanced_recognition.get_health_report()
                    frame = visualizer.draw_recognition_status(frame, rec_result)
                
                # NL Query matching and alerts
                if query_matcher and nl_alert_manager:
                    matches = query_matcher.match(detections)
                    if matches:
                        for match in matches:
                            det = match.get('detection', {})
                            query = match.get('query', '')
                            level = match.get('alert_level', 'warning')
                            
                            class_name = det.get('class_name', 'unknown')
                            track_id = det.get('track_id', 'N/A')
                            
                            
                            alert_msg = f"DETECTED: {class_name} | Query: {query} | Track: {track_id}"
                            
                            # Send alert
                            if nl_alert_manager.send_alert(alert_msg, level, det.get('bbox')):
                                logger.warning(f"ALERT: {alert_msg}")
                
                # Specialized detection (fire/weapon)
                specialized = specialized_detector.detect(frame)
                if specialized["weapon"]:
                    detections.extend(specialized["weapon"])
                if specialized["fire"]:
                    detections.extend(specialized["fire"])
                
                # Hazard analysis
                hazards = hazard_detector.analyze(frame)
                hazards.setdefault("fire_boxes", [])
                if specialized["fire"]:
                    for det in specialized["fire"]:
                        x1, y1, x2, y2 = map(int, det["bbox"])
                        hazards["fire_boxes"].append((x1, y1, x2, y2))
                    hazards["fire_present"] = True
                
                # === ADVANCED FEATURES ===
                
                # Face Recognition
                if face_system:
                    face_result = face_system.process(frame)
                    face_detections = face_result['detections']
                    frame = face_system.draw_faces(frame, face_detections)
                    
                    # Alert for unknown persons with image
                    if face_result.get('unknown_alert'):
                        alert = face_result['unknown_alert']
                        alert_manager.alert_unknown_person(
                            frame, 
                            alert.get('bbox', []), 
                            frame_ts
                        )
                
                # License Plate Recognition
                if anpr_system:
                    anpr_result = anpr_system.process(frame)
                    plates = anpr_result.get('plates', [])
                    frame = anpr_system.draw_plates(frame, plates)
                    
                    # Alert for unknown plates
                    for plate_data in plates:
                        if not plate_data['is_known'] and not plate_data['is_duplicate']:
                            plate = plate_data['plate']
                            telegram.notify_event(
                                event_key=f"plate:{plate.plate_number}",
                                message=f"[ALERT] Unknown vehicle: {plate.plate_number}",
                                timestamp=frame_ts
                            )
                
                # Zone Detection
                zone_events = {}
                if zone_manager:
                    zone_events = zone_manager.process(detections)
                    frame = zone_manager.draw_zones(frame)
                    
                    # Alert for zone violations with image
                    for violation in zone_events.get('zone_violations', []):
                        alert_manager.alert_zone_violation(
                            violation.get('zone_name', 'Unknown'),
                            violation.get('track_id', 0),
                            frame,
                            frame_ts
                        )
                    
                    # Alert for loitering
                    for loiter in zone_events.get('loitering', []):
                        alert_manager.alert_loitering(
                            violation.get('zone_name', 'Unknown'),
                            loiter.get('track_id', 0),
                            loiter.get('duration', 0),
                            frame_ts
                        )
                
                # Behavioral Analysis
                if behavioral_analyzer:
                    behavior_results = behavioral_analyzer.analyze(detections, frame_ts)
                    
                    # Aggression alerts
                    for aggression in behavior_results.get('aggression', []):
                        alert_manager.alert_aggression(
                            aggression.get('track_id', 0),
                            aggression.get('confidence', 0),
                            frame,
                            frame_ts
                        )
                    
                    # Stalking alerts
                    for stalking in behavior_results.get('stalking', []):
                        alert_manager.alert_stalking(
                            stalking.get('track_id_1', 0),
                            stalking.get('track_id_2', 0),
                            stalking.get('duration', 0),
                            frame_ts
                        )
                    
                    # Anomaly alerts (running, fall, sudden stop)
                    for anomaly in behavior_results.get('anomalies', []):
                        anomaly_type = anomaly.get('type', '')
                        if anomaly_type == 'running':
                            alert_manager.alert_running(
                                anomaly.get('track_id', 0),
                                anomaly.get('speed', 0),
                                frame,
                                frame_ts
                            )
                        elif anomaly_type == 'fall':
                            alert_manager.alert_fall(
                                anomaly.get('track_id', 0),
                                frame,
                                frame_ts
                            )
                    
                    # Abandoned object alerts
                    for obj in behavior_results.get('abandoned_objects', []):
                        alert_manager.alert_abandoned_object(
                            obj.get('duration', 0),
                            obj.get('class', 'object'),
                            frame,
                            frame_ts
                        )
                
                # === END ADVANCED FEATURES ===
                
                # Scene analysis
                analysis = analyzer.process(detections, hazards=hazards)
                
                # Watchlist evaluation
                watchlist_hits = watchlist.evaluate(detections, frame, timestamp=frame_ts)
                for hit in watchlist_hits:
                    if hit["type"] == "watchlist":
                        message = f"Watchlist hit: {hit['name']} (ID {hit['person_id']})"
                        logger.error(message)
                        alert_manager.alert_known_person(
                            hit.get('name', 'Unknown'),
                            hit.get('person_id', 0),
                            frame_ts
                        )
                    else:
                        message = f"Recurring visitor detected"
                        logger.info(message)
                    analysis.setdefault("anomalies", []).append({
                        "type": hit["type"],
                        "object": hit.get("person_id", "person"),
                        "message": message,
                    })
                
                # Analytics recording
                if analytics:
                    analytics.record_detection(detections)
                    for event in zone_events.get('zone_violations', []):
                        analytics.record_alert('zone_violation', event.get('zone_name', ''))
                    if face_system:
                        analytics.record_detection(face_detections)
                
                # Draw visualizations
                frame = visualizer.draw_detections(frame, detections, analysis["critical_hits"])
                frame = visualizer.draw_detection_summary(
                    frame,
                    analysis["counts"],
                    analysis["callouts"],
                    analysis["critical_hits"],
                    zoom_factor=zoom_factor,
                )
                frame = visualizer.draw_hazard_status(frame, hazards)
                frame = visualizer.draw_nearby_objects(frame, analysis["nearby_objects"])
                
                # FPS calculation
                frame_count += 1
                if frame_count % 30 == 0:
                    curr_time = time.time()
                    fps_display = 30 / (curr_time - prev_time)
                    prev_time = curr_time
                
                frame = visualizer.draw_fps(frame, fps_display)
                frame = visualizer.draw_anomalies(frame, analysis["anomalies"])
                
                # Fire overlay
                if hazards.get("fire_present"):
                    frame = hazard_detector.draw_fire_overlay(frame, hazards["fire_boxes"])
                
                # Anomaly alerts
                for anomaly in analysis["anomalies"]:
                    logger.warning(anomaly["message"])
                    telegram.notify_event(
                        event_key=f"anomaly:{anomaly.get('type', 'anomaly')}",
                        message=f"[SURVEILLANCE WARNING] {anomaly['message']}",
                        timestamp=frame_ts,
                    )
                
                # Posture events
                for event in analysis.get("posture_events", []):
                    posture = event.get("posture", {})
                    label = posture.get("label")
                    confidence = posture.get("confidence", 0)
                    if label and label != "standing" and confidence >= 0.6:
                        logger.info(f"Posture: {label} ({confidence:.2f})")
                
                # Draw heatmap overlay (toggle with 'h')
                if analytics and hasattr(analytics, 'heatmap'):
                    # Heatmap could be overlaid here
                    pass
            
            # Multi-camera grid view
            if grid_view and camera_manager:
                display_frame = camera_manager.get_grid_view((320, 240))
                if display_frame is not None and not is_headless():
                    cv2.imshow('Camera Grid', display_frame)
            
            # Status overlay
            status = "PAUSED" if paused else "RUNNING"
            cv2.putText(frame, f"Status: {status}", (10, 190),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if paused else (0, 255, 0), 2)
            
            # Feature indicators
            features = []
            if face_system: features.append(" Face")
            if anpr_system: features.append(" ANPR")
            if audio_analytics: features.append(" Audio")
            if zone_manager: features.append(" Zones")
            if analytics: features.append(" Analytics")
            if privacy_masker: features.append(" Privacy")
            if edge_storage: features.append(" Local")
            
            if features:
                feature_text = " | ".join(features)
                cv2.putText(frame, feature_text, (10, 220),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 200, 255), 1)
            
            # Apply privacy masking
            if privacy_masker:
                frame = privacy_masker.mask_frame(frame, detections)
            
            # Draw system health overlays
            if system_health:
                health_report = system_health.get_health_report()
                frame = visualizer.draw_system_health(frame, health_report)
                
            if lens_integrity:
                lens_report = lens_integrity.get_health_report()
                frame = visualizer.draw_lens_health(frame, lens_report)
                
            if failure_prediction:
                pred_report = failure_prediction.get_health_report()
                frame = visualizer.draw_failure_prediction(frame, pred_report)
            
            # Draw interactive zoom UI (object name + zoom controls)
            zoomed_object_dict = None
            if interactive_zoom.zoomed_object:
                z = interactive_zoom.zoomed_object
                zoomed_object_dict = {
                    'class_name': z.class_name,
                    'confidence': z.confidence,
                    'track_id': z.track_id
                }
            frame = visualizer.draw_interactive_zoom(
                frame,
                is_zoomed=interactive_zoom.is_zoomed,
                zoom_factor=interactive_zoom.current_zoom,
                zoom_center=interactive_zoom.zoom_center,
                zoomed_object=zoomed_object_dict
            )
            
            # Save to edge storage if enabled
            if edge_storage:
                edge_storage.add_to_pre_buffer(frame)
            
            # Handle headless mode frame saving or display
            if is_headless():
                output_dir = get_output_dir()
                if output_dir:
                    timestamp = time.strftime("%Y%m%d_%H%M%S_%f")
                    filename = f"{output_dir}/frame_{timestamp}.jpg"
                    cv2.imwrite(filename, frame)
            else:
                cv2.imshow('Surveillance System', frame)
            
            # Send frame to web server if enabled
            if args.web:
                web_server.update_frame(frame)
                web_server.update_stats(fps=fps_display, detections=len(detections))
                
                # Send critical alerts to web dashboard
                for critical in analysis["critical_hits"]:
                    web_server.send_alert(
                        'critical_detection',
                        f"{critical.get('class_name', 'Object')} detected",
                        'critical',
                        {'class_name': critical.get('class_name'), 'confidence': critical.get('confidence', 0)}
                    )
            
            # Key handling
            key = cv2.waitKey(1 if not paused else 0) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"data/screenshot_{timestamp}.jpg"
                cv2.imwrite(filename, frame)
                print(f" Saved: {filename}")
            elif key == ord('p'):
                paused = not paused
                print(f"{'  Paused' if paused else '  Resumed'}")
            elif key == ord('g') and camera_manager:
                grid_view = not grid_view
                print(f"{' Grid view ON' if grid_view else ' Grid view OFF'}")
            elif key == ord('h') and analytics:
                # Toggle heatmap overlay
                pass
            
            # Camera switching (1-4)
            if key in [ord(str(i)) for i in range(1, 5)] and camera_manager:
                cam_idx = int(chr(key))
                cam_id = f"cam{cam_idx-1}"
                if cam_id in camera_manager.cameras:
                    camera_manager.set_active_camera(cam_id)
    
    except KeyboardInterrupt:
        print("\n Interrupted by user")
    finally:
        # Cleanup
        processor.release()
        if audio_analytics:
            audio_analytics.stop_listening()
        if camera_manager:
            camera_manager.stop_all()
        print(" XXXX System stopped")


if __name__ == "__main__":
    main()