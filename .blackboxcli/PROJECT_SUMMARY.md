# Project Summary

## Overall Goal
The user has an Intelligent Surveillance System that processes video feeds using YOLO object detection and multiple AI/ML models for real-time surveillance monitoring.

## Key Knowledge

### Project Location
`/Users/rahul/intelligence-surveillance-system`

### Technology Stack
- **YOLOv8** (Ultralytics) - CNN-based object detection
- **OpenCV** 4.13.0 for video processing
- **MediaPipe** for hand gesture zoom and pose estimation
- **PyTorch** for deep learning
- **Face-recognition**, **EasyOCR**, **PyAudio** for specialized detection
- Python 3

### Architecture
- Core modules in `src/core/` (detector, analyzer, tracker, zone_detection)
- Models in `src/models/` (pose_estimator, hand_gesture, face_recognition, license_plate, audio_detector)
- System health in `src/system_health/` (predictive_maintenance, lens_integrity, failure_prediction)
- Configuration in `config/detection_config.yaml`

### Running Commands
```bash
python3 main.py --test-mode          # Test with synthetic video
python3 main.py --source 0           # Use camera 0
python3 main.py --list-cameras       # List available cameras
```

### User Preferences
- Uses `python3` command (not `python`)
- System must run without errors immediately
- CNN algorithms confirmed as core detection method

## Recent Actions

### Problems Fixed

1. **False Positive Alert Spam**
   - **Issue**: "Unapproved object detected: sports ball" warnings on every frame
   - **Root Cause**: `allowed_classes` had only 12 items but YOLOv8 detects 80 classes
   - **Fix**: Updated `config/detection_config.yaml` - expanded `allowed_classes` from 12 to 72 classes

2. **Unknown Object Policy**
   - **Issue**: `unknown_object_policy: flag` flagged every non-allowed object
   - **Fix**: Changed to `unknown_object_policy: allow`

3. **Class Name Mismatch**
   - **Issue**: Config used `gun` but YOLO class is `handgun`
   - **Fix**: Added `handgun`, `scissors`, `pistol` to class definitions

4. **FailureEvent TypeError**
   - **Issue**: `TypeError: FailureEvent() takes no arguments`
   - **Root Cause**: `@dataclass` decorator missing from class definition
   - **Fix**: Added `@dataclass` above `class FailureEvent:` in `src/system_health/failure_prediction.py`

### Verification Results
- 72 allowed classes configured
- `unknown_object_policy: allow`
- `critical_classes: {'firearm', 'weapon', 'knife', 'gun'}` (still alerts for weapons)
- System initializes and processes video without errors

## Current Plan

1. [DONE] Fix false positive alerts - expanded allowed_classes
2. [DONE] Fix unknown_object_policy - changed to "allow"
3. [DONE] Fix FailureEvent dataclass - added @dataclass decorator
4. [DONE] Add headless mode for environments without DISPLAY
5. [DONE] Fix AlertManager variable collision with NL queries
6. [TODO] Optional: Add Flask web API for browser-based viewing

### Implemented Features

**Headless Mode:**
- Added `--headless` flag to run without display (for servers/containers)
- Added `--output-dir` to save frames in headless mode
- Auto-detects missing DISPLAY and switches to headless mode
- All video processing, detection, and analytics work without display

### Bug Fixes
- **AlertManager Variable Collision**: Fixed `AttributeError: 'AlertManager' object has no attribute 'alert_zone_violation'`
  - Root cause: `alert_manager` variable was being reassigned for NL queries, overwriting the original Telegram AlertManager
  - Fix: Renamed NL query's alert manager to `nl_alert_manager`

### Usage:
```bash
python3 main.py --headless --source 0           # Headless camera mode
python3 main.py --headless --test-mode         # Headless test mode
python3 main.py --headless --test-mode --output-dir data/frames  # Save frames
```

---

## Summary Metadata
**Update time**: 2026-04-23T13:46:29.806Z 
