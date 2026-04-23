"""
Enhanced Recognition Techniques
Few-shot, One-shot, Open-set, Continual Learning
"""
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from collections import defaultdict, deque
import time
import logging

logger = logging.getLogger(__name__)


@dataclass
class RecognitionConfig:
    """Configuration for enhanced recognition"""
    enable_fewshot: bool = True
    enable_oneshot: bool = True
    enable_openset: bool = True
    enable_continual: bool = True
    
    # Few-shot parameters
    way: int = 5  # N-way
    shot: int = 5  # K-shot
    support_threshold: float = 0.7
    
    # One-shot parameters
    similarity_threshold: float = 0.75
    
    # Open-set parameters
    unknown_threshold: float = 0.6
    
    # Continual learning
    memory_size: int = 100
    replay_ratio: float = 0.2
    
    @classmethod
    def from_config(cls, config_path: str = "config/recognition_config.yaml"):
        try:
            import yaml
            with open(config_path, 'r') as f:
                data = yaml.safe_load(f)
            if data:
                return cls(**data)
        except Exception:
            pass
        return cls()


@dataclass
class RecognitionResult:
    """Recognition result"""
    label: str
    confidence: float
    is_known: bool
    is_novel: bool
    method: str  # fewshot, oneshot, openset, continual
    
    def to_dict(self) -> dict:
        return {
            'label': self.label,
            'confidence': self.confidence,
            'is_known': self.is_known,
            'is_novel': self.is_novel,
            'method': self.method
        }


class FewShotLearner:
    """Few-shot learning for new classes"""
    
    def __init__(self, config: RecognitionConfig):
        self.config = config
        self.way = config.way
        self.shot = config.shot
        
        # Support set: class -> [embeddings]
        self.support_set: Dict[str, List[np.ndarray]] = {}
        self.classes: List[str] = []
        
    def add_class(self, class_name: str, embeddings: List[np.ndarray]):
        """Add class to support set"""
        self.support_set[class_name] = embeddings
        if class_name not in self.classes:
            self.classes.append(class_name)
            
    def add_sample(self, class_name: str, embedding: np.ndarray):
        """Add single sample to class"""
        if class_name not in self.support_set:
            self.support_set[class_name] = []
        self.support_set[class_name].append(embedding)
        if class_name not in self.classes:
            self.classes.append(class_name)
            
    def predict(self, query_embedding: np.ndarray) -> List[Tuple[str, float]]:
        """Few-shot prediction using prototypical networks"""
        if not self.support_set:
            return []
            
        # Calculate prototypes (mean of support set)
        prototypes = {}
        
        for class_name, embeddings in self.support_set.items():
            if embeddings:
                prototypes[class_name] = np.mean(embeddings, axis=0)
                
        # Calculate distances to prototypes
        distances = []
        
        for class_name, prototype in prototypes.items():
            dist = self._cosine_distance(query_embedding, prototype)
            distances.append((class_name, 1.0 - dist))  # Similarity
            
        distances.sort(key=lambda x: x[1], reverse=True)
        return distances[:self.way]
        
    def _cosine_distance(self, a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine distance"""
        if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
            return 1.0
        return 1.0 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        
    def get_support_stats(self) -> Dict:
        """Get support set statistics"""
        return {
            'num_classes': len(self.classes),
            'samples_per_class': {
                c: len(self.support_set.get(c, [])) 
                for c in self.classes
            }
        }


class OneShotRecognizer:
    """One-shot face recognition"""
    
    def __init__(self, config: RecognitionConfig):
        self.config = config
        self.threshold = config.similarity_threshold
        
        # Known identities: identity -> embedding
        self.known_faces: Dict[str, np.ndarray] = {}
        self.memory: Dict[str, deque] = {}  # For temporal smoothing
        
    def add_identity(self, identity: str, embedding: np.ndarray):
        """Add new identity with single sample"""
        self.known_faces[identity] = embedding
        self.memory[identity] = deque(maxlen=10)
        self.memory[identity].append(embedding)
        
    def recognize(self, query_embedding: np.ndarray) -> Optional[RecognitionResult]:
        """Recognize face from single sample"""
        if not self.known_faces:
            return RecognitionResult(
                label='unknown',
                confidence=1.0,
                is_known=False,
                is_novel=True,
                method='oneshot'
            )
            
        # Calculate similarities
        similarities = []
        
        for identity, embedding in self.known_faces.items():
            sim = self._cosine_similarity(query_embedding, embedding)
            similarities.append((identity, sim))
            
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        best_identity, best_sim = similarities[0]
        
        if best_sim >= self.threshold:
            return RecognitionResult(
                label=best_identity,
                confidence=best_sim,
                is_known=True,
                is_novel=False,
                method='oneshot'
            )
            
        return RecognitionResult(
            label='unknown',
            confidence=best_sim,
            is_known=False,
            is_novel=True,
            method='oneshot'
        )
        
    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity"""
        if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
            return 0.0
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        
    def get_identity_count(self) -> int:
        """Get number of known identities"""
        return len(self.known_faces)


class OpenSetRecognizer:
    """Open-set recognition - detects unknown classes"""
    
    def __init__(self, config: RecognitionConfig):
        self.config = config
        self.threshold = config.unknown_threshold
        
        # Known class centroids
        self.class_centroids: Dict[str, np.ndarray] = {}
        self.unknown_history: deque = deque(maxlen=50)
        
    def add_class(self, class_name: str, embeddings: List[np.ndarray]):
        """Add known class"""
        if embeddings:
            self.class_centroids[class_name] = np.mean(embeddings, axis=0)
            
    def predict(self, query_embedding: np.ndarray) -> RecognitionResult:
        """Predict with open-set detection"""
        if not self.class_centroids:
            return RecognitionResult(
                label='novel',
                confidence=1.0,
                is_known=False,
                is_novel=True,
                method='openset'
            )
            
        # Calculate distance to all known classes
        distances = []
        
        for class_name, centroid in self.class_centroids.items():
            dist = self._cosine_distance(query_embedding, centroid)
            distances.append((class_name, dist))
            
        distances.sort(key=lambda x: x[1])
        
        best_class, best_dist = distances[0]
        
        # If distance > threshold, it's unknown
        if best_dist > (1.0 - self.threshold):
            self.unknown_history.append(query_embedding)
            return RecognitionResult(
                label='novel',
                confidence=1.0 - best_dist,
                is_known=False,
                is_novel=True,
                method='openset'
            )
            
        return RecognitionResult(
            label=best_class,
            confidence=self.threshold,
            is_known=True,
            is_novel=False,
            method='openset'
        )
        
    def _cosine_distance(self, a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine distance"""
        if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
            return 1.0
        return 1.0 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        
    def get_novelty_rate(self) -> float:
        """Get rate of novel detections"""
        if not self.unknown_history:
            return 0.0
        return len(self.unknown_history) / 50.0


class ContinualLearner:
    """Continual learning - incremental without forgetting"""
    
    def __init__(self, config: RecognitionConfig):
        self.config = config
        self.memory_size = config.memory_size
        self.replay_ratio = config.replay_ratio
        
        # Class buffers for exemplar replay
        self.class_buffers: Dict[str, deque] = {}
        
        # All embeddings stored
        self.all_embeddings: deque = deque(maxlen=self.memory_size)
        
        # Statistics
        self.update_count = 0
        self.class_added: Dict[str, int] = defaultdict(int)
        
    def add_class(self, class_name: str, embeddings: List[np.ndarray]):
        """Add new class incrementally"""
        if class_name not in self.class_buffers:
            self.class_buffers[class_name] = deque(maxlen=self.memory_size // 10)
            
        for emb in embeddings:
            self.class_buffers[class_name].append(emb)
            
        self.class_added[class_name] = len(embeddings)
        self.update_count += 1
        
    def add_sample(self, class_name: str, embedding: np.ndarray):
        """Add single sample"""
        if class_name not in self.class_buffers:
            self.class_buffers[class_name] = deque(maxlen=self.memory_size // 10)
            
        self.class_buffers[class_name].append(embedding)
        self.all_embeddings.append(embedding)
        self.class_added[class_name] += 1
        self.update_count += 1
        
    def get_replay_samples(self, num_samples: int = None) -> List[np.ndarray]:
        """Get samples for replay (balanced across classes)"""
        if num_samples is None:
            num_samples = int(self.memory_size * self.replay_ratio)
            
        samples_per_class = max(1, num_samples // max(1, len(self.class_buffers)))
        
        replay_samples = []
        
        for class_name, buffer in self.class_buffers.items():
            buffer_list = list(buffer)
            n = min(samples_per_class, len(buffer_list))
            replay_samples.extend(buffer_list[:n])
            
        return replay_samples
        
    def train(self, model, epochs: int = 1):
        """Continual training step"""
        # Get replay samples
        replay_samples = self.get_replay_samples()
        
        # In practice, would train model here
        # For now, just update stats
        return {
            'replay_samples': len(replay_samples),
            'update_count': self.update_count
        }
        
    def get_stats(self) -> Dict:
        """Get continual learning stats"""
        return {
            'update_count': self.update_count,
            'num_classes': len(self.class_buffers),
            'class_added': dict(self.class_added),
            'memory_usage': len(self.all_embeddings)
        }


class EnhancedRecognition:
    """
    Enhanced Recognition System
    Combines Few-shot, One-shot, Open-set, Continual Learning
    """
    
    def __init__(self, config: RecognitionConfig = None):
        self.config = config or RecognitionConfig()
        self.enabled = True
        
        # Recognition components
        self.fewshot = FewShotLearner(self.config) if self.config.enable_fewshot else None
        self.oneshot = OneShotRecognizer(self.config) if self.config.enable_oneshot else None
        self.openset = OpenSetRecognizer(self.config) if self.config.enable_openset else None
        self.continual = ContinualLearner(self.config) if self.config.enable_continual else None
        
        # State
        self.recognition_count = 0
        self.unknown_count = 0
        self.novel_count = 0
        
        logger.info("Enhanced Recognition initialized")
        
    def recognize(self, embedding: np.ndarray, class_name: str = None) -> Dict:
        """Enhanced recognition"""
        results = {
            'methods': {},
            'final_label': 'unknown',
            'confidence': 0.0,
            'is_known': False,
            'is_novel': False,
            'method_used': 'unknown'
        }
        
        # Use hierarchical recognition
        # 1. First try One-shot (fastest)
        if self.oneshot:
            oneshot_result = self.oneshot.recognize(embedding)
            results['methods']['oneshot'] = oneshot_result.to_dict()
            
            if oneshot_result.is_known:
                results['final_label'] = oneshot_result.label
                results['confidence'] = oneshot_result.confidence
                results['is_known'] = True
                results['is_novel'] = False
                results['method_used'] = 'oneshot'
                return results
                
        # 2. Try Few-shot if available
        if self.fewshot and class_name:
            fewshot_results = self.fewshot.predict(embedding)
            if fewshot_results:
                label, conf = fewshot_results[0]
                results['methods']['fewshot'] = {'label': label, 'confidence': conf}
                
                if conf >= self.config.support_threshold:
                    results['final_label'] = label
                    results['confidence'] = conf
                    results['is_known'] = True
                    results['method_used'] = 'fewshot'
                    return results
                    
        # 3. Try Open-set
        if self.openset:
            openset_result = self.openset.predict(embedding)
            results['methods']['openset'] = openset_result.to_dict()
            
            if openset_result.is_novel:
                self.novel_count += 1
                results['is_novel'] = True
                
        # 4. Update continual learning
        if self.continual and class_name:
            self.continual.add_sample(class_name, embedding)
            
        # Use best available result
        if not results['is_known']:
            self.unknown_count += 1
            
        results['recognition_count'] = self.recognition_count
        self.recognition_count += 1
        
        return results
        
    def add_known_identity(self, identity: str, embedding: np.ndarray):
        """Add known identity"""
        if self.oneshot:
            self.oneshot.add_identity(identity, embedding)
        if self.continual:
            self.continual.add_sample(identity, embedding)
            
    def add_support_class(self, class_name: str, embeddings: List[np.ndarray]):
        """Add few-shot support class"""
        if self.fewshot:
            self.fewshot.add_class(class_name, embeddings)
        if self.openset:
            self.openset.add_class(class_name, embeddings)
        if self.continual:
            self.continual.add_class(class_name, embeddings)
            
    def get_status(self) -> str:
        """Get status"""
        if self.novel_count > self.recognition_count * 0.3:
            return 'high_novelty'
        elif self.unknown_count > 0:
            return 'active'
        return 'idle'
        
    def get_health_report(self) -> dict:
        """Get report"""
        return {
            'status': self.get_status(),
            'recognition_count': self.recognition_count,
            'unknown_count': self.unknown_count,
            'novel_count': self.novel_count,
            'config': {
                'enable_fewshot': self.config.enable_fewshot,
                'enable_oneshot': self.config.enable_oneshot,
                'enable_openset': self.config.enable_openset,
                'enable_continual': self.config.enable_continual
            }
        }
        
    def get_recommendations(self) -> List[str]:
        """Get recommendations"""
        recs = []
        
        if self.novel_count > 10:
            recs.append("High novelty detected - consider adding new classes")
            
        if self.oneshot:
            identities = self.oneshot.get_identity_count()
            recs.append(f"Known identities: {identities}")
            
        if self.continual:
            stats = self.continual.get_stats()
            recs.append(f"Classes learned: {stats['num_classes']}")
            
        return recs


def create_enhanced_recognition(config: RecognitionConfig = None) -> EnhancedRecognition:
    """Factory function"""
    return EnhancedRecognition(config)