import os
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent

# Paths
MODELS_DIR = BASE_DIR / "data" / "models"
VIDEOS_DIR = BASE_DIR / "data" / "videos"
LOGS_DIR = BASE_DIR / "data" / "logs"

# Create directories
MODELS_DIR.mkdir(parents=True, exist_ok=True)
VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Model paths
YOLO_MODEL_PATH = MODELS_DIR / "yolov8n.pt"

# Database
DATABASE_URL = "sqlite:///data/surveillance.db"