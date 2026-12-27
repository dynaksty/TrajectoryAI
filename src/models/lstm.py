"""Learn residual velocities relative to a constant-velocity reference."""

import torch
from torch import nn

from src.data.features import FEATURES


class TrajectoryLSTM(nn.Module):
    def __init__(self, future, hz, hidden_size, num_layers, dropout):
        super().__init__()
        self.hz, self.future = hz, future
        self.encoder = nn.LSTM(
            input_size=len(FEATURES),
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, future * 2)
        # At initialization the forecast is exactly CV.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, history, velocity):
        # history [B,H,F] is normalized, velocity [B,2] is still in m/s.
        sequence, _ = self.encoder(history)
        correction = self.head(sequence[:, -1]).reshape(-1, self.future, 2)
        delta_xy = (velocity[:, None, :] + correction) / self.hz
        return torch.cumsum(delta_xy, dim=1)  # [B,T,2] in meters, relative to t0
