from typing import Dict, List, Tuple

import numpy as np


# Inputs: for a given timestamp, we have per-cam tracks [(track_id, box, emb)]
# Output: mapping from (cam, track_id) to global_id


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def associate_across_cameras(
    tracks_per_cam: Dict[int, List[Tuple[int, Tuple[int, int, int, int], np.ndarray]]],
    distance_threshold: float = 0.7,
    prev_mapping: Dict[Tuple[int, int], int] | None = None,
    next_global_id_start: int = 1,
) -> Tuple[Dict[Tuple[int, int], int], int]:
    """Greedy appearance-based association across cameras.

    - tracks_per_cam: cam -> list of (track_id, box, embedding)
    - prev_mapping: carry-over mapping to keep stable global IDs
    Returns: (mapping, next_global_id)
    """
    mapping: Dict[Tuple[int, int], int] = {} if prev_mapping is None else dict(prev_mapping)
    used_pairs: set[Tuple[int, int]] = set()
    next_gid = next_global_id_start if prev_mapping is None else (max(mapping.values(), default=0) + 1)

    cams = sorted(tracks_per_cam.keys())
    if len(cams) < 2:
        # Single cam -> assign new globals for all
        for cam in cams:
            for tid, _b, _e in tracks_per_cam[cam]:
                mapping[(cam, tid)] = mapping.get((cam, tid), next_gid)
                next_gid += 1
        return mapping, next_gid

    # Build all cross-cam candidate pairs (cam0 vs others), score by cosine similarity
    base_cam = cams[0]
    for other_cam in cams[1:]:
        pairs: List[Tuple[float, Tuple[int, int]]] = []
        for tid_a, _ba, ea in tracks_per_cam[base_cam]:
            for tid_b, _bb, eb in tracks_per_cam[other_cam]:
                sim = _cosine(ea, eb)
                pairs.append((sim, (tid_a, tid_b)))
        # Greedy match high to low
        for sim, (tid_a, tid_b) in sorted(pairs, key=lambda x: -x[0]):
            if sim < (1.0 - distance_threshold):
                break
            if (base_cam, tid_a) in used_pairs or (other_cam, tid_b) in used_pairs:
                continue
            gid_a = mapping.get((base_cam, tid_a))
            gid_b = mapping.get((other_cam, tid_b))
            if gid_a is None and gid_b is None:
                mapping[(base_cam, tid_a)] = next_gid
                mapping[(other_cam, tid_b)] = next_gid
                next_gid += 1
            elif gid_a is not None and gid_b is None:
                mapping[(other_cam, tid_b)] = gid_a
            elif gid_b is not None and gid_a is None:
                mapping[(base_cam, tid_a)] = gid_b
            else:
                # Both exist; prefer smaller gid to avoid splits
                keep = min(gid_a, gid_b)
                drop = max(gid_a, gid_b)
                for k, v in list(mapping.items()):
                    if v == drop:
                        mapping[k] = keep
            used_pairs.add((base_cam, tid_a))
            used_pairs.add((other_cam, tid_b))

    # Any remaining unassigned tracks -> new global ids
    for cam in cams:
        for tid, _b, _e in tracks_per_cam[cam]:
            if (cam, tid) not in mapping:
                mapping[(cam, tid)] = next_gid
                next_gid += 1

    return mapping, next_gid
