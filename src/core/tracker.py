from typing import Dict, List

try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
except ImportError:  # pragma: no cover
    DeepSort = None


class MultiObjectTracker:
    """
    Wrapper around deep-sort-realtime that assigns persistent track IDs to
    detections. Falls back to a no-op tracker if DeepSort is unavailable.
    """

    def __init__(
        self,
        max_age: int = 30,
        n_init: int = 3,
        max_cosine_distance: float = 0.3,
        iou_threshold: float = 0.4,
    ):
        self.iou_threshold = iou_threshold
        if DeepSort is None:
            print("Warning: DeepSort not installed; tracking disabled until requirements are installed.")
            self.tracker = None
        else:
            self.tracker = DeepSort(
                max_age=max_age,
                n_init=n_init,
                max_cosine_distance=max_cosine_distance,
                nms_max_overlap=1.0,
            )

    @staticmethod
    def _bbox_to_xywh(bbox: List[float]) -> List[float]:
        x1, y1, x2, y2 = bbox
        return [x1, y1, x2 - x1, y2 - y1]

    @staticmethod
    def _bbox_iou(box_a: List[float], box_b: List[float]) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter_w = max(0.0, inter_x2 - inter_x1)
        inter_h = max(0.0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h
        if inter_area <= 0:
            return 0.0
        area_a = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
        area_b = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
        union = max(area_a + area_b - inter_area, 1e-6)
        return inter_area / union

    def update_tracks(self, detections: List[Dict], frame) -> List:
        if not self.tracker:
            return []

        tracker_dets = []
        for det in detections:
            bbox = det.get("bbox")
            if not bbox:
                continue
            tracker_dets.append(
                (
                    self._bbox_to_xywh(bbox),
                    float(det.get("confidence", 1.0)),
                    det.get("class_name", "object"),
                )
            )
        tracks = self.tracker.update_tracks(tracker_dets, frame=frame)
        return tracks

    def attach_ids(self, detections: List[Dict], frame) -> List[Dict]:
        """
        Assign a track_id to each detection in-place based on IoU with DeepSort tracks.
        """
        if not self.tracker:
            return detections

        tracks = self.update_tracks(detections, frame)
        track_boxes = []
        for track in tracks:
            if not track.is_confirmed():
                continue
            ltrb = track.to_ltrb()
            track_boxes.append((track.track_id, ltrb))

        for det in detections:
            bbox = det.get("bbox")
            if not bbox:
                continue
            best_track = None
            best_iou = self.iou_threshold
            for track_id, track_box in track_boxes:
                iou = self._bbox_iou(bbox, track_box)
                if iou > best_iou:
                    best_iou = iou
                    best_track = track_id
            if best_track is not None:
                det["track_id"] = int(best_track)

        return detections

