"""Load weights + normalization, then forecast using observed vehicle histories."""

import numpy as np
import torch

from src.config import ROOT
from src.data.features import (
    FEATURES,
    NEIGHBOR_FEATURES,
    SLOTS,
    globalize,
    localize,
    track_features,
)
from src.data.preprocessing import NeighborNormalizer, Normalizer
from src.models.interaction_lstm import InteractionLSTM
from src.models.lstm import TrajectoryLSTM

CHECKPOINT = ROOT / "checkpoints/lstm.pt"


def device_for(request):
    if request == "auto":
        request = "cuda" if torch.cuda.is_available() else "cpu"
    if request not in ("cpu", "cuda") or (request == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Device unavailable: {request}. Choose cpu or auto.")
    return torch.device(request)


class NeuralForecast:
    def __init__(self, path, cfg, device="auto"):
        self.device = device_for(device)
        torch.set_num_threads(cfg.training["cpu_threads"])
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if (ckpt["hz"], ckpt["past"], ckpt["future"], ckpt["features"]) != (
            cfg.hz,
            cfg.past,
            cfg.future,
            list(FEATURES),
        ):
            raise ValueError("Incompatible sampling or features. Retrain the model.")
        name = ckpt.get("architecture", "ego")
        if name not in ("ego", "interaction"):
            raise ValueError(f"Unknown architecture: {name}")
        self.interaction = name == "interaction"
        if self.interaction:
            if ckpt["slots"] != list(SLOTS) or ckpt["neighbor_features"] != list(
                NEIGHBOR_FEATURES
            ):
                raise ValueError("Incompatible neighbor features. Retrain the model.")
            self.neighbor_norm = NeighborNormalizer(
                ckpt["neighbor_mean"].numpy(), ckpt["neighbor_scale"].numpy()
            )
        architecture = InteractionLSTM if self.interaction else TrajectoryLSTM
        self.model = architecture(cfg.future, cfg.hz, **ckpt["model"])
        self.model.load_state_dict(ckpt["weights"])
        self.model.to(self.device).eval()
        self.normalizer = Normalizer(ckpt["mean"].numpy(), ckpt["scale"].numpy())
        self.past = cfg.past
        self.seed = ckpt["seed"]

    @torch.inference_mode()
    def batch(self, history, context=None):
        """Raw [B,H,F] and optional [B,H,6,6] -> local [B,T,2]."""
        if history.ndim != 3 or history.shape[1:] != (self.past, len(FEATURES)):
            raise ValueError("Expected complete ego histories [B,H,F]")
        if self.interaction != (context is not None):
            raise ValueError("Provide neighbor histories only for Interaction LSTM")
        x = self.normalizer.transform(history)
        v = np.ascontiguousarray(history[:, -1, 2:4], dtype=np.float32)
        inputs = [x, v]
        if self.interaction:
            inputs.append(self.neighbor_norm.transform(context))
        return self.model(*(torch.from_numpy(a).to(self.device) for a in inputs)).cpu().numpy()

    def __call__(self, history, context=None):
        if len(history) != self.past:
            raise ValueError("History does not match checkpoint")
        local, origin = localize(track_features(history))
        batch_context = None if context is None else context[None]
        return globalize(self.batch(local[None], batch_context)[0], origin)
