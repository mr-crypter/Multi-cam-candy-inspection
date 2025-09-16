from typing import List, Tuple
import cv2


def overlay_detections(image, detections: List[Tuple[int, int, int, int]], show_ids: bool = True):
    img = image.copy()
    for i, (x, y, w, h) in enumerate(detections):
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        if show_ids:
            cv2.putText(img, str(i), (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return img
