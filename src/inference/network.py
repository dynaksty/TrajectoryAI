"""Load weights + normalization, then forecast using only a single observed track."""

import numpy as np
import torch

from src.config import ROOT
from src.data.features import FEATURES, globalize, localize, track_features
from src.data.preprocessing import Normalizer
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
        self.model = TrajectoryLSTM(cfg.future, cfg.hz, **ckpt["model"])
        self.model.load_state_dict(ckpt["weights"])
        self.model.to(self.device).eval()
        self.normalizer = Normalizer(ckpt["mean"].numpy(), ckpt["scale"].numpy())
        self.past = cfg.past
        self.seed = ckpt["seed"]

    @torch.inference_mode()
    def batch(self, history):
        """Unscaled local histories [N,H,F] -> local trajectories [N,T,2]."""
        x = self.normalizer.transform(history)
        v = np.ascontiguousarray(history[:, -1, 2:4], dtype=np.float32)
        return (
            self.model(torch.from_numpy(x).to(self.device), torch.from_numpy(v).to(self.device))
            .cpu()
            .numpy()
        )

    def __call__(self, history):
        if len(history) != self.past:
            raise ValueError("History does not match checkpoint")
        local, origin = localize(track_features(history))
        return globalize(self.batch(local[None])[0], origin)
