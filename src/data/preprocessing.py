"""The fitted statistics come exclusively from training history windows."""

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import StandardScaler


@dataclass
class Normalizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, history):
        scaler = StandardScaler().fit(history.reshape(-1, history.shape[-1]))
        return cls(scaler.mean_.astype("float32"), scaler.scale_.astype("float32"))

    def transform(self, history):
        return ((history - self.mean) / self.scale).astype("float32")
