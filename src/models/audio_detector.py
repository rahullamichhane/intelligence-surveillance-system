"""
Audio Analytics Module
Detects audio events like gunshots, glass breaks, and screams
"""
import numpy as np
import threading
import time
import logging
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass
from datetime import datetime
import queue

logger = logging.getLogger(__name__)

# Try to import audio libraries
try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
except ImportError:
    PYAUDIO_AVAILABLE = False
    logger.info("PyAudio not available, audio analytics disabled")


@dataclass
class AudioEvent:
    """Detected audio event"""
    event_type: str
    confidence: float
    timestamp: datetime
    amplitude: float
    duration: float
    
    def to_dict(self) -> dict:
        return {
            'event_type': self.event_type,
            'confidence': self.confidence,
            'timestamp': self.timestamp.isoformat(),
            'amplitude': self.amplitude,
            'duration': self.duration
        }


class AudioDetector:
    """Base class for audio event detection"""
    
    def __init__(self, sample_rate: int = 44100, 
                 chunk_size: int = 2048):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.enabled = True
        
    def detect(self, audio_data: np.ndarray) -> Optional[AudioEvent]:
        """Detect events in audio data - to be overridden"""
        raise NotImplementedError


class gunshotDetector(AudioDetector):
    """Detect gunshot sounds"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Gunshot characteristics: short, loud, broadband impulse
        self.energy_threshold = 0.8
        self.duration_range = (0.01, 0.15)  # Very short (10-150ms)
        self.frequency_range = (100, 5000)  # Broad frequency
        self.min_amplitude = 0.5
        
    def detect(self, audio_data: np.ndarray) -> Optional[AudioEvent]:
        """Detect gunshot in audio data"""
        if not self.enabled or len(audio_data) < self.chunk_size:
            return None
            
        # Calculate RMS energy
        rms = np.sqrt(np.mean(audio_data ** 2))
        
        if rms < self.min_amplitude:
            return None
            
        # Check duration (estimate from samples)
        duration = len(audio_data) / self.sample_rate
        
        if not (self.duration_range[0] <= duration <= self.duration_range[1]):
            return None
            
        # Check frequency content (simplified - check for broadband energy)
        fft = np.fft.fft(audio_data)
        freqs = np.fft.fftfreq(len(fft), 1/self.sample_rate)
        
        # Check energy in relevant frequencies
        mask = (freqs > self.frequency_range[0]) & (freqs < self.frequency_range[1])
        energy_in_range = np.mean(np.abs(fft[mask]) ** 2)
        total_energy = np.mean(np.abs(fft) ** 2)
        
        if total_energy > 0:
            broadband_ratio = energy_in_range / total_energy
            
            if broadband_ratio > 0.5 and rms > self.min_amplitude:
                confidence = min(1.0, broadband_ratio * rms)
                
                return AudioEvent(
                    event_type="gunshot",
                    confidence=confidence,
                    timestamp=datetime.now(),
                    amplitude=float(rms),
                    duration=duration
                )
                
        return None


class GlassBreakDetector(AudioDetector):
    """Detect glass breaking sounds"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Glass break: high frequency, slightly longer than gunshot
        self.energy_threshold = 0.4
        self.duration_range = (0.05, 0.3)
        self.frequency_range = (2000, 8000)  # High frequency
        self.min_amplitude = 0.3
        
    def detect(self, audio_data: np.ndarray) -> Optional[AudioEvent]:
        """Detect glass break in audio data"""
        if not self.enabled or len(audio_data) < self.chunk_size:
            return None
            
        rms = np.sqrt(np.mean(audio_data ** 2))
        
        if rms < self.min_amplitude:
            return None
            
        duration = len(audio_data) / self.sample_rate
        
        if not (self.duration_range[0] <= duration <= self.duration_range[1]):
            return None
            
        # Check for high frequency content
        fft = np.fft.fft(audio_data)
        freqs = np.fft.fftfreq(len(fft), 1/self.sample_rate)
        
        mask = (freqs > self.frequency_range[0]) & (freqs < self.frequency_range[1])
        energy_in_range = np.mean(np.abs(fft[mask]) ** 2)
        total_energy = np.mean(np.abs(fft) ** 2)
        
        if total_energy > 0:
            hf_ratio = energy_in_range / total_energy
            
            # Also check for characteristic "crack" pattern
            # (multiple rapid energy bursts)
            window_size = 256
            energies = []
            for i in range(0, len(audio_data) - window_size, window_size):
                window = audio_data[i:i+window_size]
                energies.append(np.sqrt(np.mean(window ** 2)))
            
            # Check for spiky pattern
            if len(energies) > 2:
                energy_variance = np.var(energies)
                if energy_variance > 0.01:
                    confidence = min(1.0, hf_ratio * 0.7 + energy_variance * 10)
                    
                    return AudioEvent(
                        event_type="glass_break",
                        confidence=confidence,
                        timestamp=datetime.now(),
                        amplitude=float(rms),
                        duration=duration
                    )
                    
        return None


class ScreamDetector(AudioDetector):
    """Detect screaming/shouting sounds"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Scream: sustained high amplitude, specific frequency range
        self.energy_threshold = 0.3
        self.duration_range = (0.3, 3.0)  # Longer duration
        self.frequency_range = (500, 3000)  # Voice frequency range
        self.min_amplitude = 0.25
        self.min_sustained_frames = 3
        
    def detect(self, audio_data: np.ndarray) -> Optional[AudioEvent]:
        """Detect scream in audio data"""
        if not self.enabled or len(audio_data) < self.chunk_size:
            return None
            
        rms = np.sqrt(np.mean(audio_data ** 2))
        
        if rms < self.min_amplitude:
            return None
            
        duration = len(audio_data) / self.sample_rate
        
        # Screams are usually longer
        if duration < self.duration_range[0]:
            return None
            
        # Check for voice frequency content
        fft = np.fft.fft(audio_data)
        freqs = np.fft.fftfreq(len(fft), 1/self.sample_rate)
        
        mask = (freqs > self.frequency_range[0]) & (freqs < self.frequency_range[1])
        energy_in_range = np.mean(np.abs(fft[mask]) ** 2)
        total_energy = np.mean(np.abs(fft) ** 2)
        
        if total_energy > 0:
            voice_ratio = energy_in_range / total_energy
            
            # Check for sustained loudness (multiple chunks)
            window_size = self.chunk_size // 4
            sustained_loud = 0
            required_windows = self.min_sustained_frames
            
            for i in range(0, len(audio_data) - window_size, window_size):
                window = audio_data[i:i+window_size]
                if np.sqrt(np.mean(window ** 2)) > self.min_amplitude:
                    sustained_loud += 1
                    
            if sustained_loud >= required_windows and voice_ratio > 0.3:
                confidence = min(1.0, voice_ratio * rms * 2)
                
                return AudioEvent(
                    event_type="scream",
                    confidence=confidence,
                    timestamp=datetime.now(),
                    amplitude=float(rms),
                    duration=duration
                )
                
        return None


class AudioAnalytics:
    """Complete audio analytics system with multiple detectors"""
    
    def __init__(self, sample_rate: int = 44100,
                 chunk_size: int = 4096,
                 callback: Callable[[AudioEvent], None] = None):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.callback = callback
        
        # Initialize detectors
        self.detectors = {
            'gunshot': gunshotDetector(sample_rate, chunk_size),
            'glass_break': GlassBreakDetector(sample_rate, chunk_size),
            'scream': ScreamDetector(sample_rate, chunk_size)
        }
        
        # Event history
        self.event_history: List[AudioEvent] = []
        self.max_history = 100
        
        # Audio stream
        self.stream = None
        self.pyaudio = None
        self.listening = False
        self.audio_thread = None
        
        # Alert cooldown
        self.cooldown_seconds = 5
        self.last_alert_times: Dict[str, datetime] = {}
        
        # Stats
        self.stats = {
            'gunshot': 0,
            'glass_break': 0,
            'scream': 0,
            'total_events': 0
        }
        
    def _init_pyaudio(self) -> bool:
        """Initialize PyAudio"""
        if not PYAUDIO_AVAILABLE:
            return False
            
        try:
            self.pyaudio = pyaudio.PyAudio()
            return True
        except Exception as e:
            logger.error(f"Failed to initialize PyAudio: {e}")
            return False
    
    def _audio_callback(self, in_data, frame_count, time_info, status):
        """Callback for audio stream"""
        if status:
            logger.warning(f"Audio callback status: {status}")
            
        if in_data:
            # Convert to numpy array
            audio_data = np.frombuffer(in_data, dtype=np.float32)
            
            # Process with all detectors
            self._process_audio_chunk(audio_data)
            
        return (in_data, pyaudio.paContinue)
    
    def _process_audio_chunk(self, audio_data: np.ndarray):
        """Process audio chunk with all detectors"""
        for detector_name, detector in self.detectors.items():
            if not detector.enabled:
                continue
                
            event = detector.detect(audio_data)
            
            if event:
                # Check cooldown
                last_time = self.last_alert_times.get(detector_name)
                if last_time:
                    elapsed = (datetime.now() - last_time).total_seconds()
                    if elapsed < self.cooldown_seconds:
                        continue
                        
                self.last_alert_times[detector_name] = event.timestamp
                
                # Add to history
                self.event_history.append(event)
                if len(self.event_history) > self.max_history:
                    self.event_history.pop(0)
                    
                # Update stats
                self.stats[detector_name] += 1
                self.stats['total_events'] += 1
                
                # Call callback
                if self.callback:
                    self.callback(event)
                    
                logger.warning(f"Audio event detected: {event.event_type} "
                             f"(confidence: {event.confidence:.2f})")
    
    def start_listening(self) -> bool:
        """Start audio monitoring"""
        if not self._init_pyaudio():
            logger.error("Cannot start audio listening - PyAudio not available")
            return False
            
        try:
            self.stream = self.pyaudio.open(
                format=pyaudio.paFloat32,
                channels=1,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size,
                stream_callback=self._audio_callback
            )
            
            self.listening = True
            self.stream.start_stream()
            logger.info("Audio monitoring started")
            return True
            
        except Exception as e:
            logger.error(f"Failed to start audio stream: {e}")
            return False
    
    def stop_listening(self):
        """Stop audio monitoring"""
        self.listening = False
        
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None
            
        if self.pyaudio:
            self.pyaudio.terminate()
            self.pyaudio = None
            
        logger.info("Audio monitoring stopped")
    
    def process_frame(self, audio_data: np.ndarray) -> List[AudioEvent]:
        """Process audio data from file or other source"""
        events = []
        
        for detector_name, detector in self.detectors.items():
            if not detector.enabled:
                continue
                
            event = detector.detect(audio_data)
            if event:
                events.append(event)
                
        return events
    
    def enable_detector(self, detector_name: str):
        """Enable a specific detector"""
        if detector_name in self.detectors:
            self.detectors[detector_name].enabled = True
            
    def disable_detector(self, detector_name: str):
        """Disable a specific detector"""
        if detector_name in self.detectors:
            self.detectors[detector_name].enabled = False
    
    def get_stats(self) -> dict:
        """Get audio analytics statistics"""
        return self.stats.copy()
    
    def get_recent_events(self, seconds: int = 60) -> List[AudioEvent]:
        """Get events from the last N seconds"""
        cutoff = datetime.now().timestamp() - seconds
        return [e for e in self.event_history 
                if e.timestamp.timestamp() > cutoff]
    
    def get_event_summary(self) -> dict:
        """Get summary of events"""
        return {
            'total_events': len(self.event_history),
            'by_type': {
                'gunshot': self.stats['gunshot'],
                'glass_break': self.stats['glass_break'],
                'scream': self.stats['scream']
            },
            'recent_events': len(self.get_recent_events())
        }


class SimulatedAudioSource:
    """Simulate audio input for testing"""
    
    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        self.enabled = False
        
    def generate_silence(self, duration: float) -> np.ndarray:
        """Generate silent audio"""
        samples = int(duration * self.sample_rate)
        return np.zeros(samples, dtype=np.float32)
    
    def generate_gunshot(self) -> np.ndarray:
        """Generate synthetic gunshot sound"""
        duration = 0.05
        samples = int(duration * self.sample_rate)
        
        # Impulse with decay
        t = np.linspace(0, duration, samples)
        envelope = np.exp(-t * 50)
        signal = np.random.randn(samples) * envelope
        
        # Add some low frequency
        signal += 0.3 * np.sin(2 * np.pi * 100 * t) * envelope
        
        return signal.astype(np.float32)
    
    def generate_glass_break(self) -> np.ndarray:
        """Generate synthetic glass break"""
        duration = 0.15
        samples = int(duration * self.sample_rate)
        
        t = np.linspace(0, duration, samples)
        
        # Multiple impulses
        impulses = np.zeros(samples)
        for i in range(5):
            t0 = np.random.uniform(0.01, 0.05)
            impulse = np.exp(-(t - t0) * 30) * np.random.randn(samples)
            impulse = np.where(t >= t0, impulse, 0)
            impulses += impulse
            
        return impulses.astype(np.float32)
    
    def generate_scream(self) -> np.ndarray:
        """Generate synthetic scream"""
        duration = 0.8
        samples = int(duration * self.sample_rate)
        
        t = np.linspace(0, duration, samples)
        
        # Oscillating tone
        freq = np.random.uniform(800, 1200)
        signal = 0.5 * np.sin(2 * np.pi * freq * t)
        
        # Add harmonics
        signal += 0.3 * np.sin(2 * np.pi * freq * 2 * t)
        signal += 0.2 * np.sin(2 * np.pi * freq * 3 * t)
        
        # Add some noise
        signal += 0.1 * np.random.randn(samples)
        
        # Amplitude envelope
        envelope = np.where(t < 0.1, t * 10, 
                          np.where(t > 0.6, (0.8 - t) * 5, 1.0))
        signal *= envelope
        
        return signal.astype(np.float32)


def create_audio_analytics(callback: Callable[[AudioEvent], None] = None) -> AudioAnalytics:
    """Create audio analytics system"""
    return AudioAnalytics(callback=callback)