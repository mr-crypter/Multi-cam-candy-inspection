from typing import List
import numpy as np


def triangulate_points(points_2d: List[np.ndarray], camera_matrices: List[np.ndarray]) -> np.ndarray:
    """Triangulate corresponding 2D points into 3D (stub)."""
    n = len(points_2d[0]) if points_2d else 0
    return np.zeros((n, 3), dtype=np.float32)
