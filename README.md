main.py
================
Install requirements.txt



============
This is an Intelligent Surveillance System - a comprehensive Python-based video surveillance
application with advanced AI/ML capabilities.
The system runs a real-time video analysis pipeline with multiple detection modules chained
together, displaying overlays for zones, bounding boxes, and analytics on the video feed.
Core Features
- Object Detection - YOLO-based person/vehicle detection
- Audio Analytics - Detect gunshots, glass breaking, screams/**updating**
- Zone Detection - Define entry/exit/perimeter zones/
- Behavioral Analysis - Detect aggression, stalking, anomalies/**updating**
- Crowd Analytics - Density and flow analysis/**updating**
- Vehicle Intelligence - Vehicle classification and tracking
- Hand Gesture Zoom - Zoom by hand gestures
- Telegram Alerts - Real-time notifications
Technical Stack
- YOLOv8 (Ultralytics) for object detection
- MediaPipe for hand gesture tracking
- OpenCV for video processing
- PyTorch for deep learning
- Flask for web server
- Face-recognition, EasyOCR, PyAudio libraries
- Unsual activities notification system for security 
  
CNNs
 YOLOv8 for object detection
 MediaPipe (CNN-based pose estimation)
 Face-recognition library (CNN embeddings)
 EasyOCR (CNN-based OCR)
 Custom YOLO models for weapons/fire
