from typing import List, Tuple

import cv2
import numpy as np


Box = Tuple[int, int, int, int]


class YoloDetector:
    def __init__(self, conf_threshold: float = 0.25, iou_threshold: float = 0.45) -> None:
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

    def detect(self, image) -> List[Box]:
        """Contour-based placeholder detector returning (x, y, w, h) boxes.

        - Converts to gray, blurs, simple threshold, finds contours.
        - Filters small areas, returns bounding boxes.
        """
        if image is None:
            return []
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        # Otsu or fixed threshold fallback
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: List[Box] = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            area = w * h
            if area < 25:  # suppress noise
                continue
            boxes.append((x, y, w, h))
        # Optionally NMS by IOU
        if not boxes:
            return boxes
        return self._nms(boxes, self.iou_threshold)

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

    def _nms(self, boxes: List[Box], iou_thr: float) -> List[Box]:
        if not boxes:
            return []
        # Use area as proxy for score (desc)
        scores = np.array([w * h for (_, _, w, h) in boxes])
        order = np.argsort(-scores)
        keep: List[Box] = []
        suppressed = np.zeros(len(boxes), dtype=bool)
        for idx in order:
            if suppressed[idx]:
                continue
            keep.append(boxes[idx])
            for j in order:
                if suppressed[j]:
                    continue
                if j == idx:
                    continue
                if self._iou(boxes[idx], boxes[j]) > iou_thr:
                    suppressed[j] = True
        return keep
