"""
Synthetic Data Generation Module
Generates synthetic training data to avoid using real people's images.
"""

import random
import time
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable, Generator
from pathlib import Path
import numpy as np
import cv2
import yaml


@dataclass
class SyntheticConfig:
    """Configuration for synthetic data generation"""
    # Output
    output_dir: str = "data/synthetic"
    image_format: str = "jpg"
    
    # Person generation
    num_unique_persons: int = 100
    height_range: Tuple[int, int] = (150, 200)  # cm
    clothing_variations: int = 50
    
    # Background
    background_sources: List[str] = field(default_factory=list)
    generate_backgrounds: bool = True
    num_backgrounds: int = 100
    
    # Augmentation
    lighting_variations: bool = True
    angle_variations: bool = True
    occlusion_ratio: float = 0.1
    
    # Privacy
    generate_anonymized: bool = True
    
    @classmethod
    def from_config(cls, config_path: str = "config/privacy_config.yaml"):
        """Load from config file"""
        path = Path(config_path)
        if not path.exists():
            return cls()
        
        with path.open("r") as f:
            config = yaml.safe_load(f) or {}
        
        synth = config.get("synthetic_data", {})
        return cls(
            output_dir=synth.get("output_dir", "data/synthetic"),
            num_unique_persons=synth.get("num_unique_persons", 100),
            height_range=tuple(synth.get("height_range", [150, 200])),
            clothing_variations=synth.get("clothing_variations", 50),
            generate_backgrounds=synth.get("generate_backgrounds", True),
            num_backgrounds=synth.get("num_backgrounds", 100),
            lighting_variations=synth.get("lighting_variations", True),
            angle_variations=synth.get("angle_variations", True),
            occlusion_ratio=synth.get("occlusion_ratio", 0.1)
        )


class SyntheticPersonGenerator:
    """
    Generates synthetic person images for training.
    No real faces or identifying features.
    """
    
    def __init__(self, config: Optional[SyntheticConfig] = None):
        self.config = config or SyntheticConfig()
        
        # Colors for clothing (randomized)
        self.skin_tones = [
            (180, 134, 98),   # Light
            (141, 85, 36),    # Medium
            (93, 64, 55),     # Dark
            (198, 134, 66),   # Tan
        ]
        
        self.clothing_colors = [
            (200, 200, 200),  # White/Gray
            (50, 50, 150),    # Blue
            (150, 50, 50),    # Red/Brown
            (50, 100, 50),    # Green
            (30, 30, 30),     # Black
            (100, 100, 50),   # Khaki
            (70, 70, 130),    # Navy
            (150, 100, 50),   # Orange
        ]
        
        self.hair_colors = [
            (20, 20, 20),     # Black
            (100, 80, 60),    # Brown
            (180, 160, 140),  # Blonde
            (80, 50, 30),     # Red
            (150, 150, 150),  # Gray
        ]
        
        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def generate_person_image(self, height: int = 170) -> np.ndarray:
        """
        Generate a synthetic person image.
        Creates abstract/privacy-preserving person representation.
        """
        # Image dimensions (person-centric)
        width = int(height * 0.4)
        img = np.ones((height, width, 3), dtype=np.uint8) * 240  # Light gray background
        
        # Generate body proportions
        head_size = int(height * 0.15)
        torso_length = int(height * 0.35)
        leg_length = int(height * 0.45)
        
        # Random skin tone
        skin_color = random.choice(self.skin_tones)
        
        # Draw head (simple oval, no facial features for privacy)
        head_x = width // 2
        head_y = head_size // 2 + 10
        cv2.ellipse(img, (head_x, head_y), (head_size//2, int(head_size*0.6)), 
                   0, 0, 360, skin_color, -1)
        
        # Draw hair (abstract, no face details)
        hair_color = random.choice(self.hair_colors)
        cv2.ellipse(img, (head_x, head_y - 5), (head_size//2 + 2, int(head_size*0.5)), 
                   0, 180, 360, hair_color, -1)
        
        # Draw torso (rectangle with clothing color)
        torso_color = random.choice(self.clothing_colors)
        torso_top = head_y + head_size // 2
        torso_bottom = torso_top + torso_length
        cv2.rectangle(img, (width//3, torso_top), (2*width//3, torso_bottom), 
                     torso_color, -1)
        
        # Arms
        arm_width = int(width * 0.08)
        arm_color = random.choice([skin_color, torso_color])
        
        # Left arm
        cv2.rectangle(img, (width//3 - arm_width, torso_top), 
                     (width//3, torso_top + int(torso_length * 0.7)), arm_color, -1)
        
        # Right arm  
        cv2.rectangle(img, (2*width//3, torso_top),
                     (2*width//3 + arm_width, torso_top + int(torso_length * 0.7)), arm_color, -1)
        
        # Legs
        leg_width = int(width * 0.12)
        leg_color = random.choice(self.clothing_colors + [(30, 30, 50)])  # Pants colors
        
        # Left leg
        cv2.rectangle(img, (width//3 + 5, torso_bottom),
                     (width//3 + leg_width, torso_bottom + leg_length), leg_color, -1)
        
        # Right leg
        cv2.rectangle(img, (2*width//3 - leg_width - 5, torso_bottom),
                     (2*width//3 - 5, torso_bottom + leg_length), leg_color, -1)
        
        # Apply augmentations
        if self.config.lighting_variations:
            img = self._apply_lighting_variation(img)
            
        if self.config.angle_variations:
            img = self._apply_angle_variation(img)
            
        if self.config.occlusion_ratio > 0:
            img = self._apply_occlusion(img)
            
        return img
    
    def _apply_lighting_variation(self, img: np.ndarray) -> np.ndarray:
        """Apply random lighting"""
        # Brightness
        brightness = random.uniform(0.7, 1.3)
        img = np.clip(img * brightness, 0, 255).astype(np.uint8)
        
        # Contrast
        contrast = random.uniform(0.8, 1.2)
        img = np.clip((img - 128) * contrast + 128, 0, 255).astype(np.uint8)
        
        # Color tint
        if random.random() > 0.5:
            tint = random.choice([(1.1, 1.0, 0.9), (0.9, 1.0, 1.1), (1.0, 1.1, 0.9)])
            for i in range(3):
                img[:,:,i] = np.clip(img[:,:,i] * tint[i], 0, 255).astype(np.uint8)
                
        return img
    
    def _apply_angle_variation(self, img: np.ndarray) -> np.ndarray:
        """Apply perspective/angle variation"""
        angle = random.uniform(-15, 15)
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        
        # Rotation
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        
        return img
    
    def _apply_occlusion(self, img: np.ndarray) -> np.ndarray:
        """Apply random occlusion"""
        h, w = img.shape[:2]
        
        num_occlusions = random.randint(1, 3)
        for _ in range(num_occlusions):
            if random.random() < self.config.occlusion_ratio:
                ox = random.randint(0, w - 20)
                oy = random.randint(0, h - 20)
                ow = random.randint(10, min(50, w - ox))
                oh = random.randint(10, min(50, h - oy))
                
                color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
                cv2.rectangle(img, (ox, oy), (ox + ow, oy + oh), color, -1)
                
        return img
    
    def generate_dataset(self, num_samples: int = 1000) -> List[Path]:
        """
        Generate a synthetic dataset.
        Returns list of generated image paths.
        """
        output_paths = []
        
        for i in range(num_samples):
            # Random height
            height = random.randint(*self.config.height_range)
            
            # Generate person
            person_img = self.generate_person_image(height)
            
            # Add to background
            if self.config.generate_backgrounds:
                bg = self._generate_background()
                person_img = self._composite_on_background(person_img, bg)
                
            # Save
            filename = f"person_{i:05d}.{self.config.image_format}"
            filepath = self.output_dir / filename
            cv2.imwrite(str(filepath), person_img)
            output_paths.append(filepath)
            
            if (i + 1) % 100 == 0:
                print(f"Generated {i + 1}/{num_samples} images...")
                
        return output_paths
    
    def _generate_background(self) -> np.ndarray:
        """Generate a synthetic background"""
        # Random indoor/outdoor scene
        bg = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Floor
        floor_color = random.choice([(100, 80, 60), (150, 150, 150), (80, 100, 80)])
        bg[240:] = floor_color
        
        # Wall
        wall_color = random.choice([(220, 220, 220), (200, 190, 180), (180, 200, 190)])
        bg[:240] = wall_color
        
        # Add some random elements
        for _ in range(random.randint(2, 5)):
            x = random.randint(50, 590)
            y = random.randint(50, 430)
            r = random.randint(5, 20)
            color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
            cv2.circle(bg, (x, y), r, color, -1)
            
        return bg
    
    def _composite_on_background(self, person: np.ndarray, bg: np.ndarray) -> np.ndarray:
        """Composite person on background"""
        h, w = person.shape[:2]
        bh, bw = bg.shape[:2]
        
        # Resize to fit
        scale = min(bw / w, bh / h) * 0.8
        new_w = int(w * scale)
        new_h = int(h * scale)
        person_resized = cv2.resize(person, (new_w, new_h))
        
        # Random position
        x = random.randint(0, bw - new_w)
        y = random.randint(bh // 2, bh - new_h)
        
        # Create mask
        gray = cv2.cvtColor(person_resized, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
        
        # Composite
        roi = bg[y:y+new_h, x:x+new_w]
        person_fg = cv2.bitwise_and(person_resized, person_resized, mask=mask)
        bg_roi = cv2.bitwise_and(roi, roi, mask=cv2.bitwise_not(mask))
        bg[y:y+new_h, x:x+new_w] = cv2.add(person_fg, bg_roi)
        
        return bg


class SyntheticDatasetGenerator:
    """
    Generates various types of synthetic data for training.
    """
    
    def __init__(self, config: Optional[SyntheticConfig] = None):
        self.config = config or SyntheticConfig()
        self.person_gen = SyntheticPersonGenerator(config)
        
    def generate_vehicle_data(self, num_samples: int = 500) -> List[Path]:
        """Generate synthetic vehicle images"""
        output_dir = self.config.output_dir / "vehicles"
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        
        for i in range(num_samples):
            # Simple vehicle shapes
            vehicle = self._generate_vehicle()
            
            filename = f"vehicle_{i:05d}.jpg"
            filepath = output_dir / filename
            cv2.imwrite(str(filepath), vehicle)
            paths.append(filepath)
            
        return paths
    
    def _generate_vehicle(self) -> np.ndarray:
        """Generate simple vehicle shape"""
        img = np.ones((200, 300, 3), dtype=np.uint8) * 200
        
        # Car body
        color = random.choice([(50, 50, 150), (150, 50, 50), (50, 50, 50)])
        cv2.rectangle(img, (30, 100), (270, 170), color, -1)
        
        # Roof
        cv2.rectangle(img, (80, 50), (220, 100), color, -1)
        
        # Wheels
        cv2.circle(img, (80, 170), 25, (30, 30, 30), -1)
        cv2.circle(img, (220, 170), 25, (30, 30, 30), -1)
        
        return img
    
    def generate_anomaly_data(self, num_samples: int = 200) -> List[Path]:
        """Generate anomaly scenarios"""
        output_dir = self.config.output_dir / "anomalies"
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        
        anomaly_types = ["fire", "weapon", "falling", "loitering"]
        
        for i in range(num_samples):
            anomaly_type = random.choice(anomaly_types)
            img = self._generate_anomaly_scenario(anomaly_type)
            
            filename = f"anomaly_{anomaly_type}_{i:05d}.jpg"
            filepath = output_dir / filename
            cv2.imwrite(str(filepath), img)
            paths.append(filepath)
            
        return paths
    
    def _generate_anomaly_scenario(self, anomaly_type: str) -> np.ndarray:
        """Generate specific anomaly scenario"""
        img = np.ones((480, 640, 3), dtype=np.uint8) * 200
        
        # Add person
        person = self.person_gen.generate_person_image(160)
        x, y = 250, 200
        h, w = person.shape[:2]
        img[y:y+h, x:x+w] = person
        
        if anomaly_type == "fire":
            # Add fire
            cv2.circle(img, (x + w//2, y + h), 40, (0, 50, 255), -1)
            cv2.circle(img, (x + w//2, y + h), 30, (0, 100, 255), -1)
            
        elif anomaly_type == "weapon":
            # Add weapon (simple rectangle)
            cv2.rectangle(img, (x + w + 20, y + 50), (x + w + 40, y + 100), (80, 80, 80), -1)
            
        elif anomaly_type == "falling":
            # Tilt person
            M = cv2.getRotationMatrix2D((x + w//2, y + h//2), 45, 1)
            img[y:y+h, x:x+w] = cv2.warpAffine(person, M, (w, h))
            
        return img
    
    def generate_full_dataset(self) -> Dict[str, List[Path]]:
        """Generate complete synthetic dataset"""
        print("Generating synthetic dataset...")
        
        results = {
            "persons": self.person_gen.generate_dataset(self.config.num_unique_persons),
            "vehicles": self.generate_vehicle_data(500),
            "anomalies": self.generate_anomaly_data(200)
        }
        
        print(f"Dataset generated: {sum(len(v) for v in results.values())} total images")
        return results


def generate_training_data(config_path: str = "config/privacy_config.yaml"):
    """Main function to generate training data"""
    config = SyntheticConfig.from_config(config_path)
    generator = SyntheticDatasetGenerator(config)
    return generator.generate_full_dataset()