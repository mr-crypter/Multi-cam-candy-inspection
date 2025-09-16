from typing import Dict, List, Tuple


Box = Tuple[int, int, int, int]


class Tracker:
    def __init__(self, max_age: int = 15, min_hits: int = 1, iou_threshold: float = 0.3) -> None:
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.next_id = 1
        # track_id -> {box, age, hits}
        self.tracks: Dict[int, Dict[str, int | Box]] = {}

    @staticmethod
    def _iou(a: Box, b: Box) -> float:
        ax1, ay1, aw, ah = a
        bx1, by1, bw, bh = b
        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh
        inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
        inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
        inter_w, inter_h = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
        inter = inter_w * inter_h
        area_a, area_b = aw * ah, bw * bh
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def update(self, detections: List[Box]) -> List[Tuple[int, Box]]:
        # Age existing tracks
        for tid in list(self.tracks.keys()):
            self.tracks[tid]["age"] = int(self.tracks[tid]["age"]) + 1

        # Greedy match by IOU
        unmatched_dets = set(range(len(detections)))
        for tid, t in self.tracks.items():
            best_j = -1
            best_iou = 0.0
            for j in list(unmatched_dets):
                iou = self._iou(t["box"], detections[j])  # type: ignore[arg-type]
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_j >= 0 and best_iou >= self.iou_threshold:
                t["box"] = detections[best_j]
                t["age"] = 0
                t["hits"] = int(t["hits"]) + 1
                unmatched_dets.remove(best_j)

        # Create new tracks for unmatched detections
        for j in unmatched_dets:
            self.tracks[self.next_id] = {"box": detections[j], "age": 0, "hits": 1}
            self.next_id += 1

        # Remove stale tracks
        to_remove = [tid for tid, t in self.tracks.items() if int(t["age"]) > self.max_age]
        for tid in to_remove:
            del self.tracks[tid]

        # Return active tracks with sufficient hits
        return [(tid, t["box"]) for tid, t in self.tracks.items() if int(t["hits"]) >= self.min_hits]
