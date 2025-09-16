from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import csv
import numpy as np
import cv2

from src.sync.frame_sync import sync_frames
from src.detector.yolo_detector import YoloDetector
from src.tracker.tracker import Tracker
from src.association.global_association import associate_across_cameras


def _dummy_video(num_frames: int = 180, img_size: Tuple[int, int] = (240, 320), seed: int = 0) -> Iterable[Tuple[np.ndarray, int]]:
    rng = np.random.default_rng(seed)
    h, w = img_size
    ts = 0
    for _ in range(num_frames):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        for _k in range(rng.integers(2, 5)):
            cy = int(rng.integers(20, h - 20))
            cx = int(rng.integers(20, w - 20))
            r = int(rng.integers(8, 14))
            color = (
                int(rng.integers(0, 255)),
                int(rng.integers(0, 255)),
                int(rng.integers(0, 255)),
            )
            cv2.circle(img, (cx, cy), r, color, -1)
        yield img, ts
        ts += 33  # ~30 FPS


def _classify_patch(img: np.ndarray, box: Tuple[int, int, int, int]) -> str:
    """Heuristic demo classifier: edges => Cracked, color variance => Discolored, else Normal."""
    x, y, w, h = box
    crop = img[max(0, y): y + h, max(0, x): x + w]
    if crop.size == 0:
        return "Normal"
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    edges = cv2.Canny(gray, 100, 200)
    edge_density = float(np.count_nonzero(edges)) / max(1, w * h)
    if edge_density > 0.12:
        return "Cracked"
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sat_std = float(np.std(hsv[..., 1]) / 255.0)
    if sat_std > 0.18:
        return "Discolored"
    return "Normal"


def _draw_translucent_box(vis: np.ndarray, box: Tuple[int, int, int, int], color: Tuple[int, int, int], alpha: float = 0.25, thickness: int = 1) -> None:
    x, y, w, h = box
    overlay = vis.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
    cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0, vis)
    cv2.rectangle(vis, (x, y), (x + w, y + h), color, thickness)


def overlay_tracks(
    img: np.ndarray,
    boxes: List[Tuple[int, int, int, int]],
    tids: List[int],
    gid_map: Dict[Tuple[int, int], int],
    cam_idx: int,
    class_per_gid: Dict[int, str],
) -> np.ndarray:
    vis = img.copy()
    color_for_class = {
        "Normal": (0, 200, 0),      # green
        "Cracked": (0, 0, 220),     # red (BGR)
        "Discolored": (0, 200, 200) # yellow-ish
    }
    for (x, y, w, h), tid in zip(boxes, tids):
        gid = gid_map.get((cam_idx, tid), None)
        if gid is None:
            label = f"Candy ?"
            color = (180, 180, 180)
        else:
            cls = class_per_gid.get(gid, "Normal")
            color = color_for_class.get(cls, (0, 200, 0))
            label = f"Candy {gid}  {cls}"
        _draw_translucent_box(vis, (x, y, w, h), color, alpha=0.22, thickness=1)
        cv2.putText(vis, label, (x, max(12, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return vis


def main() -> None:
    base = list(_dummy_video())
    cam1 = base
    cam2 = [(img, ts + 2) for img, ts in base]
    cam3 = [(img, ts - 3) for img, ts in base]

    synced = sync_frames([cam1, cam2, cam3], tolerance_ms=20)
    det = YoloDetector()
    trackers = {0: Tracker(), 1: Tracker(), 2: Tracker()}

    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = base[0][0].shape[:2]
    writer = cv2.VideoWriter(str(out_dir / "demo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w * 3, h))

    global_map: Dict[Tuple[int, int], int] = {}
    next_gid = 1
    class_per_gid: Dict[int, str] = {}

    for f1, f2, f3, ts in synced:
        frames = [f1, f2, f3]
        dets = {}
        boxes_per_cam: Dict[int, List[Tuple[int, int, int, int]]] = {}
        tids_per_cam: Dict[int, List[int]] = {}
        for ci, fr in enumerate(frames):
            boxes = det.detect(fr) if fr is not None else []
            tracks = trackers[ci].update(boxes)
            boxes_per_cam[ci] = [b for _, b in tracks]
            tids_per_cam[ci] = [t for t, _ in tracks]
            emb = []
            for tid, (x, y, w2, h2) in tracks:
                v = np.array([x, y, w2, h2], np.float32)
                v /= (np.linalg.norm(v) + 1e-6)
                emb.append((tid, (x, y, w2, h2), v))
            dets[ci] = emb

        global_map, next_gid = associate_across_cameras(dets, next_global_id_start=next_gid)

        # Simple multi-view classification fusion per global ID
        frame_classes: Dict[int, List[str]] = {}
        for ci, fr in enumerate(frames):
            if fr is None:
                continue
            for tid, box in zip(tids_per_cam[ci], boxes_per_cam[ci]):
                gid = global_map.get((ci, tid))
                if gid is None:
                    continue
                cls = _classify_patch(fr, box)
                frame_classes.setdefault(gid, []).append(cls)

        for gid, cls_list in frame_classes.items():
            if "Cracked" in cls_list:
                class_per_gid[gid] = "Cracked"
            elif "Discolored" in cls_list:
                class_per_gid[gid] = "Discolored"
            else:
                class_per_gid[gid] = "Normal"

        vis = []
        for ci in range(3):
            img = frames[ci] if frames[ci] is not None else np.zeros_like(base[0][0])
            vi = overlay_tracks(img, boxes_per_cam[ci], tids_per_cam[ci], global_map, ci, class_per_gid)
            cv2.putText(vi, f"Cam{ci+1}  t={ts}ms", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
            vis.append(vi)

        panel = np.hstack(vis)
        writer.write(panel)

    writer.release()
    # Append a CSV preview as a short clip if available
    csv_path = Path("outputs") / "tracks.csv"
    if csv_path.exists():
        # Create preview image
        preview = np.full((240, 960, 3), 255, dtype=np.uint8)
        header = "CandyID, Class, Timestamp(ms), CamerasUsed"
        cv2.putText(preview, "CSV Preview: outputs/tracks.csv", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(preview, header, (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        rows_shown = 0
        with csv_path.open("r") as f:
            reader = csv.reader(f)
            y = 90
            for row in reader:
                line = ", ".join(row)
                cv2.putText(preview, line[:1000], (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
                y += 24
                rows_shown += 1
                if rows_shown >= 8:
                    break
        # write 60 frames (~2s)
        writer2 = cv2.VideoWriter(str(Path("outputs") / "demo_with_csv.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (preview.shape[1], preview.shape[0]))
        for _ in range(60):
            writer2.write(preview)
        writer2.release()
        print("Demo written to outputs/demo.mp4 and outputs/demo_with_csv.mp4")
    else:
        print("Demo written to outputs/demo.mp4")


if __name__ == "__main__":
    main()


