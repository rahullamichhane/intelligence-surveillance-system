"""
License Plate Recognition (ANPR) Module
Detects and reads vehicle license plates
"""
import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

# Try to import OCR libraries
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    logger.info("easyocr not available, using template matching fallback")


@dataclass
class LicensePlate:
    """Detected license plate"""
    plate_number: str
    confidence: float
    bbox: List[float]
    plate_image: np.ndarray
    timestamp: datetime
    vehicle_type: str = "unknown"
    
    def to_dict(self) -> dict:
        return {
            'plate_number': self.plate_number,
            'confidence': self.confidence,
            'bbox': self.bbox,
            'timestamp': self.timestamp.isoformat(),
            'vehicle_type': self.vehicle_type
        }


class PlateDetector:
    """Detect license plates in images"""
    
    def __init__(self):
        self.min_plate_ratio = 2.5  # Width/Height ratio for plates
        self.max_plate_ratio = 6.0
        
    def detect_opencv(self, frame: np.ndarray) -> List[dict]:
        """Detect license plates using OpenCV"""
        detections = []
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply bilateral filter to reduce noise
        blur = cv2.bilateralFilter(gray, 11, 17, 17)
        
        # Edge detection
        edges = cv2.Canny(blur, 30, 200)
        
        # Find contours
        contours, _ = cv2.findContours(edges.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        # Sort by area
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:20]
        
        for contour in contours:
            # Approximate contour
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
            
            if len(approx) == 4:
                x, y, w, h = cv2.boundingRect(contour)
                ratio = w / h if h > 0 else 0
                
                if self.min_plate_ratio <= ratio <= self.max_plate_ratio:
                    # Extract plate region
                    plate_roi = frame[y:y+h, x:x+w]
                    
                    detections.append({
                        'bbox': [float(x), float(y), float(x+w), float(y+h)],
                        'roi': plate_roi,
                        'confidence': 0.7,
                        'contour': contour
                    })
                    
        return detections
    
    def detect_yolo(self, frame: np.ndarray, model) -> List[dict]:
        """Detect using YOLO model (if trained for plates)"""
        # Would use a plate-specific YOLO model
        # For now, fall back to OpenCV
        return self.detect_opencv(frame)
    
    def detect(self, frame: np.ndarray, model=None) -> List[dict]:
        """Detect license plates"""
        if model is not None:
            return self.detect_yolo(frame, model)
        return self.detect_opencv(frame)


class PlateOCR:
    """OCR for reading license plate text"""
    
    def __init__(self, languages: List[str] = ['en']):
        self.languages = languages
        self.reader = None
        
        if EASYOCR_AVAILABLE:
            try:
                self.reader = easyocr.Reader(languages, gpu=False)
                logger.info("EasyOCR initialized")
            except Exception as e:
                logger.warning(f"EasyOCR init failed: {e}")
                
    def read_easyocr(self, plate_image: np.ndarray) -> Tuple[str, float]:
        """Read plate using EasyOCR"""
        if self.reader is None:
            return "", 0.0
            
        try:
            # Convert to RGB if needed
            if len(plate_image.shape) == 2:
                plate_image = cv2.cvtColor(plate_image, cv2.COLOR_GRAY2RGB)
                
            results = self.reader.readtext(plate_image)
            
            if results:
                # Combine all detected text
                text = ""
                confidence = 0.0
                
                for (bbox, text_part, conf) in results:
                    text += text_part.replace(" ", "")
                    confidence += conf
                    
                confidence /= len(results) if len(results) > 0 else 1
                
                return text.upper(), confidence
                
        except Exception as e:
            logger.error(f"EasyOCR error: {e}")
            
        return "", 0.0
    
    def read_template(self, plate_image: np.ndarray) -> Tuple[str, float]:
        """Simple template matching fallback"""
        # Convert to grayscale
        if len(plate_image.shape) == 3:
            gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = plate_image
            
        # Apply threshold
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Find contours for characters
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return "", 0.0
            
        # Sort by x position
        contours = sorted(contours, key=lambda c: cv2.boundingRect(c)[0])
        
        # This is a simplified placeholder
        # Real implementation would use character classification
        return "DETECTED", 0.5
    
    def read(self, plate_image: np.ndarray) -> Tuple[str, float]:
        """Read plate number from image"""
        if EASYOCR_AVAILABLE and self.reader:
            return self.read_easyocr(plate_image)
        return self.read_template(plate_image)


class VehicleClassifier:
    """Classify vehicle type from plate region"""
    
    def __init__(self):
        self.vehicle_classes = ['car', 'truck', 'van', 'motorcycle', 'bus']
        
    def classify(self, plate_image: np.ndarray, 
                detection: dict) -> str:
        """Classify vehicle type"""
        # Simple heuristic based on plate size
        bbox = detection.get('bbox', [0, 0, 100, 100])
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        area = width * height
        
        if area > 10000:
            return 'truck' if height > width * 0.4 else 'bus'
        elif area > 5000:
            return 'van'
        elif area > 2000:
            return 'car'
        else:
            return 'motorcycle'


class ANPRSystem:
    """Complete ANPR (Automatic Number Plate Recognition) System"""
    
    def __init__(self, db_path: str = "data/plates"):
        self.detector = PlateDetector()
        self.ocr = PlateOCR()
        self.classifier = VehicleClassifier()
        
        # Database for known plates
        self.db_path = db_path
        self.known_plates: Dict[str, dict] = {}
        self._load_database()
        
        # Recent detections (for deduplication)
        self.recent_detections: List[dict] = []
        self.detection_ttl = 10  # seconds
        
    def _load_database(self):
        """Load plate database"""
        import os
        import pickle
        
        db_file = os.path.join(self.db_path, "plates.pkl")
        if os.path.exists(db_file):
            try:
                with open(db_file, 'rb') as f:
                    self.known_plates = pickle.load(f)
                logger.info(f"Loaded {len(self.known_plates)} known plates")
            except Exception as e:
                logger.error(f"Error loading plate database: {e}")
                
    def _save_database(self):
        """Save plate database"""
        import os
        import pickle
        
        os.makedirs(self.db_path, exist_ok=True)
        db_file = os.path.join(self.db_path, "plates.pkl")
        try:
            with open(db_file, 'wb') as f:
                pickle.dump(self.known_plates, f)
        except Exception as e:
            logger.error(f"Error saving plate database: {e}")
    
    def add_known_plate(self, plate_number: str, 
                       vehicle_type: str = None,
                       metadata: dict = None):
        """Add a known plate to database"""
        plate_number = plate_number.upper().replace(" ", "")
        self.known_plates[plate_number] = {
            'vehicle_type': vehicle_type,
            'metadata': metadata or {},
            'first_seen': datetime.now().isoformat(),
            'last_seen': datetime.now().isoformat(),
            'seen_count': 1
        }
        self._save_database()
        
    def is_known(self, plate_number: str) -> bool:
        """Check if plate is known"""
        return plate_number.upper().replace(" ", "") in self.known_plates
    
    def update_plate(self, plate_number: str):
        """Update plate last seen time"""
        plate_number = plate_number.upper().replace(" ", "")
        if plate_number in self.known_plates:
            self.known_plates[plate_number]['last_seen'] = datetime.now().isoformat()
            self.known_plates[plate_number]['seen_count'] += 1
            self._save_database()
    
    def process(self, frame: np.ndarray) -> dict:
        """Process frame and detect license plates"""
        # Detect plates
        detections = self.detector.detect(frame)
        
        plates = []
        now = datetime.now()
        
        for detection in detections:
            # Get plate image
            plate_image = detection.get('roi')
            if plate_image is None:
                continue
                
            # Read plate text
            plate_text, confidence = self.ocr.read(plate_image)
            
            if not plate_text or confidence < 0.3:
                continue
                
            # Clean plate text
            plate_text = self._clean_plate(plate_text)
            
            # Skip if too short
            if len(plate_text) < 4:
                continue
                
            # Classify vehicle
            vehicle_type = self.classifier.classify(plate_image, detection)
            
            # Check for duplicates
            is_duplicate = False
            for recent in self.recent_detections:
                if (recent['plate_number'] == plate_text and 
                    (now - recent['timestamp']).total_seconds() < self.detection_ttl):
                    is_duplicate = True
                    break
                    
            plate = LicensePlate(
                plate_number=plate_text,
                confidence=confidence,
                bbox=detection['bbox'],
                plate_image=plate_image,
                timestamp=now,
                vehicle_type=vehicle_type
            )
            
            plates.append({
                'plate': plate,
                'is_duplicate': is_duplicate,
                'is_known': self.is_known(plate_text)
            })
            
            if not is_duplicate:
                self.recent_detections.append({
                    'plate_number': plate_text,
                    'timestamp': now
                })
                
                # Update database
                self.update_plate(plate_text)
        
        # Clean old detections
        self.recent_detections = [
            d for d in self.recent_detections
            if (now - d['timestamp']).total_seconds() < self.detection_ttl
        ]
        
        return {
            'plates': plates,
            'detection_count': len([p for p in plates if not p['is_duplicate']]),
            'known_count': sum(1 for p in plates if p['is_known'] and not p['is_duplicate'])
        }
    
    def _clean_plate(self, plate: str) -> str:
        """Clean and normalize plate text"""
        # Keep only alphanumeric
        cleaned = ''.join(c for c in plate.upper() if c.isalnum())
        
        # Common character substitutions
        replacements = {
            '0': 'O',  # Sometimes confused
            '1': 'I',
            '5': 'S',
            '8': 'B'
        }
        
        # Apply only for certain positions (not at start for plates)
        if len(cleaned) > 1:
            for i in range(1, len(cleaned)):
                if cleaned[i] in replacements:
                    cleaned = cleaned[:i] + replacements[cleaned[i]] + cleaned[i+1:]
                    
        return cleaned
    
    def draw_plates(self, frame: np.ndarray, 
                   plates: List[dict]) -> np.ndarray:
        """Draw detected plates on frame"""
        for plate_data in plates:
            plate = plate_data['plate']
            x1, y1, x2, y2 = map(int, plate.bbox)
            
            # Color based on known/unknown
            if plate_data['is_known']:
                color = (0, 255, 0)  # Green for known
            else:
                color = (0, 165, 255)  # Orange for unknown
                
            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{plate.plate_number} ({plate.confidence:.0%})"
            cv2.rectangle(frame, (x1, y1 - 30), (x2, y1), color, -1)
            cv2.putText(frame, label, (x1 + 5, y1 - 7),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Draw vehicle type
            cv2.putText(frame, plate.vehicle_type, (x1 + 5, y2 + 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
        return frame


def create_anpr_demo() -> ANPRSystem:
    """Create ANPR system for demo purposes"""
    return ANPRSystem()