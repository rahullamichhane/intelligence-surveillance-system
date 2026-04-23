"""
Edge Analytics Module
Ultra-low latency, bandwidth-efficient distributed processing.
"""

from .edge_processor import EdgeProcessor, EdgeConfig, MultiEdgeManager, ProcessingResult
from .stream_manager import StreamManager, StreamConfig, AdaptiveStreamManager, StreamHealth
from .bandwidth_optimizer import BandwidthOptimizer, BandwidthConfig, ResultTransmitter, DeltaFrameEncoder
from .distributed_tracker import DistributedTracker, PersonTrack, ReIDFeatureExtractor

__all__ = [
    "EdgeProcessor",
    "EdgeConfig", 
    "MultiEdgeManager",
    "ProcessingResult",
    "StreamManager",
    "StreamConfig",
    "AdaptiveStreamManager",
    "StreamHealth",
    "BandwidthOptimizer",
    "BandwidthConfig",
    "ResultTransmitter",
    "DeltaFrameEncoder",
    "DistributedTracker",
    "PersonTrack",
    "ReIDFeatureExtractor",
]