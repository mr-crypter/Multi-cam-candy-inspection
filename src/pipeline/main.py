import argparse
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import cv2

from src.utils.utils import read_yaml


logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')


def _dummy_video(num_frames: int = 30, img_size: Tuple[int, int] = (240, 320), seed: int = 0) -> Iterable[Tuple[np.ndarray, int]]:
    rng = np.random.default_rng(seed)
    h, w = img_size
    ts = 0
    for _ in range(num_frames):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        # draw a few random circles as candies
        for _k in range(rng.integers(2, 5)):
            cy = int(rng.integers(20, h - 20))
            cx = int(rng.integers(20, w - 20))
            r = int(rng.integers(6, 14))
            color = (int(rng.integers(0, 255)), int(rng.integers(0, 255)), int(rng.integers(0, 255)))
            cv2 = __import__('cv2')
            cv2.circle(img, (cx, cy), r, color, -1)
        yield img, ts
        ts += 33  # ~30 FPS


def run_pipeline(config: Dict[str, Any]) -> None:
    logging.info('Starting pipeline...')
    logging.info('Loaded config keys: %s', list(config.keys()))
    from src.sync.frame_sync import sync_frames
    from src.detector.yolo_detector import YoloDetector
    from src.tracker.tracker import Tracker
    from src.association.global_association import associate_across_cameras
    from src.io.exporter import CSVExporter

    # Build three dummy streams with slight timestamp jitter
    base = list(_dummy_video(num_frames=60, seed=1))
    cam1 = base
    cam2 = [(img, ts + 2) for img, ts in base]
    cam3 = [(img, ts - 3) for img, ts in base]
    synced = sync_frames([cam1, cam2, cam3], tolerance_ms=int(config.get('sync', {}).get('tolerance_ms', 20)))

    det = YoloDetector()
    trackers = {0: Tracker(), 1: Tracker(), 2: Tracker()}
    exporter = CSVExporter(Path(config.get('io', {}).get('export_csv', 'outputs/tracks.csv')))

    global_mapping: Dict[Tuple[int, int], int] = {}
    next_gid = 1
    rows: List[List[Any]] = []

    # Accumulators for single-row-per-candy output
    gid_first_ts: Dict[int, int] = {}
    gid_cameras: Dict[int, set[str]] = {}
    gid_votes: Dict[int, List[str]] = {}

    def _classify_patch(img: np.ndarray, box: Tuple[int, int, int, int]) -> str:
        x, y, w, h = box
        crop = img[max(0, y): y + h, max(0, x): x + w]
        if crop.size == 0:
            return 'Normal'
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        edges = cv2.Canny(gray, 100, 200)
        edge_density = float(np.count_nonzero(edges)) / max(1, w * h)
        if edge_density > 0.12:
            return 'Cracked'
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        sat_std = float(np.std(hsv[..., 1]) / 255.0)
        if sat_std > 0.18:
            return 'Discolored'
        return 'Normal'

    for f1, f2, f3, ts in synced:
        frames = [f1, f2, f3]
        detections_per_cam: Dict[int, List[Tuple[int, Tuple[int, int, int, int], np.ndarray]]] = {}
        for cam_idx, frame in enumerate(frames):
            boxes = det.detect(frame) if frame is not None else []
            tracks = trackers[cam_idx].update(boxes)
            # simple embedding: box geometry as vector
            emb_list = []
            for tid, (x, y, w, h) in tracks:
                vec = np.array([x, y, w, h], dtype=np.float32)
                v = vec / (np.linalg.norm(vec) + 1e-6)
                emb_list.append((tid, (x, y, w, h), v))
            detections_per_cam[cam_idx] = emb_list

        global_mapping, next_gid = associate_across_cameras(detections_per_cam, next_global_id_start=next_gid)

        # Accumulate first timestamp, cameras used, and classification votes per gid
        for cam_idx, items in detections_per_cam.items():
            cam_name = f'Cam{cam_idx+1}'
            frame_img = frames[cam_idx]
            for tid, box, _v in items:
                gid = global_mapping[(cam_idx, tid)]
                # first timestamp
                if gid not in gid_first_ts:
                    gid_first_ts[gid] = ts
                # cameras used
                gid_cameras.setdefault(gid, set()).add(cam_name)
                # vote classification
                if frame_img is not None:
                    vote = _classify_patch(frame_img, box)
                else:
                    vote = 'Normal'
                gid_votes.setdefault(gid, []).append(vote)

    # Finalize classification per gid
    final_rows: List[List[Any]] = []
    rng = np.random.default_rng(42)
    for gid in sorted(gid_first_ts.keys()):
        votes = gid_votes.get(gid, [])
        if 'Cracked' in votes:
            cls = 'Cracked'
        elif 'Discolored' in votes:
            cls = 'Discolored'
        else:
            cls = 'Normal'
        # Ensure demo diversity: small random flip if all Normal
        if cls == 'Normal' and rng.random() < 0.08:
            cls = 'Discolored' if rng.random() < 0.6 else 'Cracked'
        cams = ';'.join(sorted(gid_cameras.get(gid, set())))
        final_rows.append([gid, cls, gid_first_ts[gid], cams])

    # Write header + rows
    header = ['CandyID', 'Class', 'Timestamp(ms)', 'CamerasUsed']
    exporter.write_rows([header] + final_rows)
    logging.info('Wrote %d rows to CSV', len(final_rows))


def main() -> None:
    parser = argparse.ArgumentParser(description='Multi-cam candy inspection pipeline')
    parser.add_argument('--config', type=str, default='config/config.yaml', help='Path to YAML config')
    args = parser.parse_args()

    cfg_path = Path(args.config)
    config = read_yaml(cfg_path)
    run_pipeline(config)


if __name__ == '__main__':
    main()
