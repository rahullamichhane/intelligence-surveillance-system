"""
Vehicle Intelligence Module
Multi-view LPR, Vehicle classification, Re-ID, Damage detection, Cargo detection
"""
from src.vehicle.vehicle_intelligence import VehicleIntelligence, VehicleConfig
from src.vehicle.vehicle_classifier import VehicleClassifier
from src.vehicle.damage_detector import DamageDetector
from src.vehicle.cargo_detector import CargoDetector

__all__ = [
    'VehicleIntelligence',
    'VehicleConfig',
    'VehicleClassifier',
    'DamageDetector', 
    'CargoDetector',
]