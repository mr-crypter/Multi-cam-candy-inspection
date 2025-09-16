from pathlib import Path
from typing import Any, Dict


def load_camera_params(path: Path) -> Dict[str, Any]:
    """Load camera intrinsics/extrinsics (stub)."""
    return {"K": None, "dist": None, "R": None, "t": None}
