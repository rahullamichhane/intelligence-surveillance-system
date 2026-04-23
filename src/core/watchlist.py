import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

try:
    import face_recognition
except ImportError:  # pragma: no cover
    face_recognition = None


@dataclass
class WatchlistEntry:
    person_id: str
    name: str
    embedding: np.ndarray
    tolerance: float


class WatchlistManager:
    """
    Loads known face embeddings and scans detections for watchlist hits
    or recurring visitors. Requires the face_recognition package.
    """

    def __init__(self, config_path: str = "config/watchlist.yaml"):
        self.config_path = Path(config_path)
        self.defaults: Dict = {
            "tolerance": 0.45,
            "repeat_tolerance": 0.5,
            "repeat_cooldown_seconds": 300,
            "snapshot_dir": "data/watchlist/sightings",
        }
        self.entries: List[WatchlistEntry] = []
        self.recent_visitors: List[Dict] = []
        self.enabled = face_recognition is not None

        if not self.enabled:
            print("⚠️ face_recognition not installed; watchlist checks disabled.")
            return

        self._load_config()
        Path(self.defaults["snapshot_dir"]).mkdir(parents=True, exist_ok=True)
        Path("data/logs").mkdir(parents=True, exist_ok=True)
        self.log_path = Path("data/logs/watchlist_hits.jsonl")

    def _load_config(self):
        if not self.config_path.exists():
            return
        with self.config_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        defaults = cfg.get("defaults", {}) or {}
        self.defaults.update(defaults)

        people = cfg.get("people", []) or []
        for person in people:
            embedding_path = Path(person.get("embedding", ""))
            if not embedding_path.exists():
                continue
            embedding = np.load(embedding_path)
            tolerance = float(person.get("tolerance", self.defaults["tolerance"]))
            self.entries.append(
                WatchlistEntry(
                    person_id=person.get("id", embedding_path.stem),
                    name=person.get("name", embedding_path.stem),
                    embedding=embedding,
                    tolerance=tolerance,
                )
            )

    def _extract_face_region(self, det: Dict, frame) -> Optional[np.ndarray]:
        bbox = det.get("bbox")
        if not bbox:
            return None
        x1, y1, x2, y2 = map(int, bbox)

        pose = det.get("pose")
        if pose:
            keypoints = pose.get("keypoints", [])
            face_indices = [0, 1, 2, 3, 4]  # nose + eyes + ears
            xs = []
            ys = []
            for idx in face_indices:
                if idx < len(keypoints):
                    xs.append(keypoints[idx][0])
                    ys.append(keypoints[idx][1])
            if xs and ys:
                min_x = max(int(min(xs)) - 10, x1)
                max_x = min(int(max(xs)) + 10, x2)
                min_y = max(int(min(ys)) - 10, y1)
                max_y = min(int(max(ys)) + 30, y2)
                face_img = frame[min_y:max_y, min_x:max_x]
                if face_img.size > 0:
                    return face_img

        face_height = int((y2 - y1) * 0.4)
        face_img = frame[y1 : y1 + face_height, x1:x2]
        if face_img.size == 0:
            return None
        return face_img

    def _encode_face(self, face_img: np.ndarray) -> Optional[np.ndarray]:
        rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        encodings = face_recognition.face_encodings(rgb)
        if not encodings:
            return None
        return np.array(encodings[0])

    def evaluate(self, detections: List[Dict], frame, timestamp: Optional[float] = None) -> List[Dict]:
        if not self.enabled or not self.entries:
            return []

        ts = timestamp if timestamp is not None else time.time()
        hits: List[Dict] = []
        for det in detections:
            if det.get("class_name") != "person":
                continue
            track_id = det.get("track_id")
            face_img = self._extract_face_region(det, frame)
            if face_img is None:
                continue
            encoding = self._encode_face(face_img)
            if encoding is None:
                continue

            match = self._match_watchlist(encoding)
            if match:
                entry, distance = match
                snapshot_path = self._save_snapshot(face_img, entry.person_id, ts, track_id)
                record = {
                    "type": "watchlist",
                    "person_id": entry.person_id,
                    "name": entry.name,
                    "distance": float(distance),
                    "track_id": track_id,
                    "snapshot": snapshot_path,
                    "timestamp": ts,
                }
                hits.append(record)
                self._log_event(record)
                continue

            recurrence = self._check_recurrence(encoding, ts, track_id)
            if recurrence:
                hits.append(recurrence)

        return hits

    def _match_watchlist(self, encoding: np.ndarray) -> Optional[Tuple[WatchlistEntry, float]]:
        best_match = None
        best_distance = 1e9
        for entry in self.entries:
            distance = np.linalg.norm(entry.embedding - encoding)
            if distance <= entry.tolerance and distance < best_distance:
                best_distance = distance
                best_match = entry
        if best_match is None:
            return None
        return best_match, float(best_distance)

    def _check_recurrence(self, encoding: np.ndarray, timestamp: float, track_id: Optional[int]):
        tolerance = self.defaults["repeat_tolerance"]
        cooldown = self.defaults["repeat_cooldown_seconds"]

        for visitor in self.recent_visitors:
            distance = np.linalg.norm(visitor["embedding"] - encoding)
            if distance <= tolerance and timestamp - visitor["last_seen"] >= cooldown:
                visitor["last_seen"] = timestamp
                record = {
                    "type": "recurrence",
                    "distance": float(distance),
                    "track_id": track_id,
                    "timestamp": timestamp,
                }
                self._log_event(record)
                return record

        self.recent_visitors.append({"embedding": encoding, "last_seen": timestamp})
        if len(self.recent_visitors) > 200:
            self.recent_visitors = self.recent_visitors[-200:]
        return None

    def _save_snapshot(self, face_img: np.ndarray, person_id: str, timestamp: float, track_id: Optional[int]):
        snapshot_dir = Path(self.defaults["snapshot_dir"])
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        filename = snapshot_dir / f"{person_id}_{int(timestamp)}_{track_id or 'na'}.jpg"
        cv2.imwrite(str(filename), face_img)
        return str(filename)

    def _log_event(self, record: Dict):
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

