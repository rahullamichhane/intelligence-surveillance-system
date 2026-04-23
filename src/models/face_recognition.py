"""
Face Recognition Module
Real-time face detection, recognition, and identification
"""
import cv2
import numpy as np
import pickle
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import threading
import logging

logger = logging.getLogger(__name__)

# Try to import face_recognition, fallback to OpenCV DNN
try:
    import face_recognition
    USE_FACE_RECOGNITION_LIB = True
except ImportError:
    USE_FACE_RECOGNITION_LIB = False
    logger.info("face_recognition not available, using OpenCV DNN fallback")


class FaceDatabase:
    """Manages known faces database"""
    
    def __init__(self, db_path: str = "data/faces"):
        self.db_path = Path(db_path)
        self.db_path.mkdir(parents=True, exist_ok=True)
        self.known_faces: Dict[str, dict] = {}
        self.encoding_file = self.db_path / "encodings.pkl"
        self._load_database()
        
    def _load_database(self):
        """Load face database from disk"""
        if self.encoding_file.exists():
            try:
                with open(self.encoding_file, 'rb') as f:
                    self.known_faces = pickle.load(f)
                logger.info(f"Loaded {len(self.known_faces)} known faces")
            except Exception as e:
                logger.error(f"Error loading face database: {e}")
                self.known_faces = {}
                
    def _save_database(self):
        """Save face database to disk"""
        try:
            with open(self.encoding_file, 'wb') as f:
                pickle.dump(self.known_faces, f)
        except Exception as e:
            logger.error(f"Error saving face database: {e}")
            
    def add_person(self, name: str, encoding: np.ndarray, 
                   image_path: str = None, metadata: dict = None):
        """Add a known person to database"""
        person_id = f"person_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        self.known_faces[person_id] = {
            'name': name,
            'encoding': encoding,
            'image_path': image_path,
            'metadata': metadata or {},
            'added_at': datetime.now().isoformat(),
            'last_seen': None,
            'seen_count': 0
        }
        self._save_database()
        return person_id
    
    def update_person(self, person_id: str, encoding: np.ndarray):
        """Update person's encoding (for recognition improvement)"""
        if person_id in self.known_faces:
            # Average with existing encoding for better recognition
            old_encoding = self.known_faces[person_id]['encoding']
            self.known_faces[person_id]['encoding'] = 0.7 * old_encoding + 0.3 * encoding
            self.known_faces[person_id]['last_seen'] = datetime.now().isoformat()
            self.known_faces[person_id]['seen_count'] += 1
            self._save_database()
            
    def get_person(self, person_id: str) -> Optional[dict]:
        """Get person by ID"""
        return self.known_faces.get(person_id)
    
    def find_by_name(self, name: str) -> List[dict]:
        """Find all entries for a given name"""
        return [p for p in self.known_faces.values() if p['name'].lower() == name.lower()]
    
    def remove_person(self, person_id: str) -> bool:
        """Remove person from database"""
        if person_id in self.known_faces:
            del self.known_faces[person_id]
            self._save_database()
            return True
        return False
    
    def get_all_known(self) -> List[Tuple[str, str]]:
        """Get all known persons (id, name)"""
        return [(pid, p['name']) for pid, p in self.known_faces.items()]


class FaceRecognizer:
    """Real-time face recognition"""
    
    def __init__(self, database: FaceDatabase = None, 
                 tolerance: float = 0.6,
                 detection_interval: int = 5):
        self.database = database or FaceDatabase()
        self.tolerance = tolerance
        self.detection_interval = detection_interval  # Process every N frames
        self.frame_count = 0
        self.recognition_cache: Dict[str, Tuple[str, float, datetime]] = {}
        self.cache_ttl_seconds = 30
        self.unknown_counter = 0
        self.last_detections: List[dict] = []
        
    def detect_faces_dlib(self, frame: np.ndarray) -> List[dict]:
        """Detect faces using dlib/face_recognition"""
        if not USE_FACE_RECOGNITION_LIB:
            return []
            
        # Convert to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Find faces
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
        
        detections = []
        for (top, right, bottom, left), encoding in zip(face_locations, face_encodings):
            detections.append({
                'bbox': [left, top, right, bottom],
                'encoding': encoding,
                'confidence': 1.0
            })
            
        return detections
    
    def detect_faces_opencv(self, frame: np.ndarray) -> List[dict]:
        """Detect faces using OpenCV Haar Cascade"""
        # Load cascade if not already loaded
        if not hasattr(self, 'face_cascade'):
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(30, 30)
        )
        
        detections = []
        for (x, y, w, h) in faces:
            # Extract face ROI
            face_roi = frame[y:y+h, x:x+w]
            
            detections.append({
                'bbox': [float(x), float(y), float(x+w), float(y+h)],
                'roi': face_roi,
                'confidence': 0.8  # Haar cascade doesn't provide confidence
            })
            
        return detections
    
    def detect(self, frame: np.ndarray, use_dlib: bool = True) -> List[dict]:
        """Detect faces in frame"""
        self.frame_count += 1
        
        # Skip frames for performance
        if self.frame_count % self.detection_interval != 0:
            return self.last_detections
            
        if use_dlib and USE_FACE_RECOGNITION_LIB:
            detections = self.detect_faces_dlib(frame)
        else:
            detections = self.detect_faces_opencv(frame)
            
        self.last_detections = detections
        return detections
    
    def recognize(self, detections: List[dict]) -> List[dict]:
        """Recognize detected faces"""
        if not self.database.known_faces:
            # No known faces, just return detections
            for det in detections:
                det['name'] = 'Unknown'
                det['person_id'] = None
                det['match_confidence'] = 0
            return detections
            
        recognized = []
        now = datetime.now()
        
        for det in detections:
            encoding = det.get('encoding')
            if encoding is None:
                # Skip if no encoding (OpenCV fallback)
                det['name'] = 'Unknown'
                det['person_id'] = None
                det['match_confidence'] = 0
                recognized.append(det)
                continue
                
            # Compare with known faces
            best_match = None
            best_distance = float('inf')
            
            for person_id, person in self.database.known_faces.items():
                known_encoding = person['encoding']
                
                # Calculate face distance
                if USE_FACE_RECOGNITION_LIB:
                    distance = np.linalg.norm(known_encoding - encoding)
                else:
                    # Simple MSE for fallback
                    distance = np.mean((known_encoding - encoding) ** 2)
                    
                if distance < best_distance:
                    best_distance = distance
                    best_match = (person_id, person['name'], distance)
            
            # Check if match is good enough
            if best_match and best_distance < self.tolerance:
                person_id, name, distance = best_match
                confidence = 1 - distance / max(self.tolerance, 0.1)
                
                det['name'] = name
                det['person_id'] = person_id
                det['match_confidence'] = confidence
                
                # Update cache
                self.recognition_cache[person_id] = (name, confidence, now)
                
                # Update database
                self.database.update_person(person_id, encoding)
            else:
                det['name'] = 'Unknown'
                det['person_id'] = None
                det['match_confidence'] = 0
                self.unknown_counter += 1
                
            recognized.append(det)
            
        return recognized
    
    def process_frame(self, frame: np.ndarray) -> List[dict]:
        """Detect and recognize faces in frame"""
        # Detect faces
        detections = self.detect(frame)
        
        # Recognize faces
        detections = self.recognize(detections)
        
        # Add unknown persons to notification queue
        unknown_faces = [d for d in detections if d['name'] == 'Unknown']
        
        return detections
    
    def get_unknown_alert(self, frame: np.ndarray, 
                          detections: List[dict]) -> Optional[dict]:
        """Check if we should alert about unknown person"""
        unknown_detections = [d for d in detections if d['name'] == 'Unknown']
        
        if not unknown_detections:
            return None
            
        # Only alert if unknown face is large enough (close to camera)
        for det in unknown_detections:
            bbox = det['bbox']
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]
            area = width * height
            
            if area > 5000:  # Face is large enough
                # Crop face for alert
                x1, y1, x2, y2 = map(int, bbox)
                face_crop = frame[max(0, y1):y2, max(0, x1):x2]
                
                return {
                    'type': 'unknown_person',
                    'timestamp': datetime.now(),
                    'face_image': face_crop,
                    'bbox': bbox,
                    'frame': frame.copy()
                }
                
        return None
    
    def register_unknown(self, frame: np.ndarray, 
                         name: str, 
                         detections: List[dict]) -> bool:
        """Register an unknown face as known person"""
        # Find the largest unknown face
        unknown_dets = [d for d in detections if d['name'] == 'Unknown']
        if not unknown_dets:
            return False
            
        # Get largest face
        largest = max(unknown_dets, 
                     key=lambda d: (d['bbox'][2]-d['bbox'][0]) * (d['bbox'][3]-d['bbox'][1]))
        
        encoding = largest.get('encoding')
        if encoding is None:
            logger.warning("Cannot register face without encoding")
            return False
            
        # Add to database
        person_id = self.database.add_person(
            name=name,
            encoding=encoding,
            metadata={'registered_via': 'unknown_alert'}
        )
        
        logger.info(f"Registered new person: {name} (ID: {person_id})")
        return True


class FaceRecognitionSystem:
    """Complete face recognition system combining detection and recognition"""
    
    def __init__(self, db_path: str = "data/faces",
                 tolerance: float = 0.6,
                 enable_matching: bool = True):
        self.database = FaceDatabase(db_path)
        self.recognizer = FaceRecognizer(
            self.database, 
            tolerance=tolerance,
            detection_interval=3
        )
        self.enable_matching = enable_matching
        
    def process(self, frame: np.ndarray) -> dict:
        """Process frame and return face detections with recognition"""
        detections = self.recognizer.process_frame(frame)
        
        # Get unknown alert if enabled
        alert = None
        if self.enable_matching:
            alert = self.recognizer.get_unknown_alert(frame, detections)
        
        return {
            'detections': detections,
            'known_count': sum(1 for d in detections if d['name'] != 'Unknown'),
            'unknown_count': sum(1 for d in detections if d['name'] == 'Unknown'),
            'unknown_alert': alert
        }
    
    def register_person(self, name: str, 
                       image_path: str = None,
                       encoding: np.ndarray = None) -> str:
        """Register a new known person"""
        if encoding is not None:
            return self.database.add_person(name, encoding, image_path)
            
        if image_path and os.path.exists(image_path):
            # Load and encode image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Cannot load image: {image_path}")
                
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            if USE_FACE_RECOGNITION_LIB:
                encodings = face_recognition.face_encodings(rgb)
                if not encodings:
                    raise ValueError("No face found in image")
                encoding = encodings[0]
            else:
                # Use simple histogram as fallback
                encoding = self._simple_encoding(image)
                
            return self.database.add_person(name, encoding, image_path)
            
        raise ValueError("Either image_path or encoding must be provided")
    
    def _simple_encoding(self, image: np.ndarray) -> np.ndarray:
        """Simple image encoding as fallback"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (64, 64))
        return resized.flatten().astype(np.float32) / 255.0
    
    def draw_faces(self, frame: np.ndarray, 
                   detections: List[dict]) -> np.ndarray:
        """Draw face boxes and names on frame"""
        for det in detections:
            x1, y1, x2, y2 = map(int, det['bbox'])
            
            # Color based on known/unknown
            if det['name'] == 'Unknown':
                color = (0, 0, 255)  # Red for unknown
                label = f"Unknown"
            else:
                color = (0, 255, 0)  # Green for known
                label = f"{det['name']} ({det['match_confidence']:.0%})"
            
            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            cv2.rectangle(frame, (x1, y1 - 25), (x2, y1), color, -1)
            cv2.putText(frame, label, (x1 + 5, y1 - 7),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
        return frame