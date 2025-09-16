from typing import Iterable
import numpy as np
from sklearn.ensemble import RandomForestClassifier


class PatchClassifier:
    def __init__(self, n_estimators: int = 200, random_state: int = 42) -> None:
        self.model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)

    def fit(self, X: np.ndarray, y: Iterable[int]) -> None:
        self.model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)
