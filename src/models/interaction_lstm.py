"""Inject observed traffic context into the same backbone used by the ego-only LSTM."""

import torch
from torch import nn
from torch.nn import functional as F

from src.data.features import FEATURES, NEIGHBOR_FEATURES, SLOTS
from src.models.lstm import TrajectoryLSTM


class InteractionLSTM(TrajectoryLSTM):
    def __init__(self, future, hz, hidden_size, num_layers, dropout):
        super().__init__(future, hz, hidden_size, num_layers, dropout)
        # Zeros preserve the baseline initialization and consume no random draws.
        width = len(SLOTS) * len(NEIGHBOR_FEATURES)
        self.context_weight = nn.Parameter(torch.zeros(len(FEATURES), width))

    def forward(self, history, velocity, context):
        """[B,H,14], [B,2], [B,H,6,6] -> [B,T,2] in local meters."""
        if context.shape != (*history.shape[:2], len(SLOTS), len(NEIGHBOR_FEATURES)):
            raise ValueError("Expected [batch, history, six slots, six features]")
        # Presence is an input in its own right. Missing slots contribute exactly zero.
        masked = torch.where(context[..., -1:] == 1, context, 0.0)
        delta = F.linear(masked.flatten(start_dim=2), self.context_weight)
        return super().forward(history + delta, velocity)
