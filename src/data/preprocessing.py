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


class NeighborNormalizer(Normalizer):
    """Share five training-set scales across slots, preserving binary occupancy."""

    @classmethod
    def fit(cls, context):
        observed = context[..., :-1][context[..., -1] == 1]
        if len(observed) == 0:
            raise ValueError("No neighbors in the training recordings")
        return super().fit(observed)

    def transform(self, context):
        mask = context[..., -1:]
        values = super().transform(context[..., :-1])
        return np.concatenate([np.where(mask == 1, values, 0.0), mask], axis=-1).astype(
            np.float32
        )
