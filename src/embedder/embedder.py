from typing import Iterable
import numpy as np


class Embedder:
    def __init__(self, embedding_dim: int = 128) -> None:
        self.embedding_dim = embedding_dim

    def embed(self, crops: Iterable) -> np.ndarray:
        n = len(list(crops))
        return np.zeros((n, self.embedding_dim), dtype=np.float32)
