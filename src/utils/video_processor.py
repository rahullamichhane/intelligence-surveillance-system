import cv2
import time
import logging

from src.utils.headless import is_headless

logger = logging.getLogger(__name__)

class VideoProcessor:
    def __init__(self, source=0, api_preference=None):
        """
        Initialize video processor
        
        Args:
            source: Camera index (0, 1, 2), video file path, or RTSP URL
            api_preference: cv2.CAP_ANY, cv2.CAP_AVFOUNDATION (macOS), etc.
        """
        self.source = source
        self.cap = None
        self.api_preference = api_preference
        
        # macOS specific - try different backends
        self.backends_to_try = [
            cv2.CAP_AVFOUNDATION,  # Best for macOS
            cv2.CAP_ANY,           # Auto-select
        ]
    
    def open_stream(self, max_attempts=3):
        """Open video stream with multiple attempts"""
        for attempt in range(max_attempts):
            try:
                if self.api_preference:
                    self.cap = cv2.VideoCapture(self.source, self.api_preference)
                else:
                    # Try different backends
                    for backend in self.backends_to_try:
                        self.cap = cv2.VideoCapture(self.source, backend)
                        if self.cap.isOpened():
                            logger.info(f"Opened with backend: {backend}")
                            break
                        else:
                            self.cap.release() if self.cap else None
                
                if not self.cap.isOpened():
                    raise ValueError(f"Camera failed to open after {attempt+1} attempts")
                
                # Get stream properties
                self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                self.fps = self.cap.get(cv2.CAP_PROP_FPS)
                
                # If FPS is 0 (common with cameras), set a default
                if self.fps <= 0:
                    self.fps = 30.0
                
                logger.info(f"✅ Stream opened: {self.width}x{self.height} @ {self.fps:.1f}FPS")
                return self.width, self.height, self.fps
                
            except Exception as e:
                logger.warning(f"Attempt {attempt+1} failed: {e}")
                if self.cap:
                    self.cap.release()
                self.cap = None
                
                # Wait before retry
                if attempt < max_attempts - 1:
                    time.sleep(1)
        
        # If all attempts failed
        raise ValueError(f"Cannot open video source: {self.source}. Check permissions or try a different source.")
    
    def read_frame(self):
        """Read next frame with error handling"""
        if self.cap is None or not self.cap.isOpened():
            self.open_stream()
        
        ret, frame = self.cap.read()
        if not ret:
            # Try to reopen the stream
            logger.warning("Frame read failed, attempting to reopen stream...")
            self.release()
            self.open_stream()
            ret, frame = self.cap.read()
        
        return ret, frame
    
    def release(self):
        """Release resources"""
        if self.cap:
            self.cap.release()
        self.cap = None
        if not is_headless():
            cv2.destroyAllWindows()
    
    def __del__(self):
        """Destructor to ensure proper cleanup"""
        self.release()