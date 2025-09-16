from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator
import random
import time

import numpy as np
import yaml


def read_yaml(path: Path) -> Dict[str, Any]:
    with path.open('r') as f:
        return yaml.safe_load(f) or {}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)


@contextmanager
def timer(name: str) -> Iterator[None]:
    start = time.time()
    yield
    dur = (time.time() - start) * 1000
    print(f"[{name}] {dur:.2f} ms")
