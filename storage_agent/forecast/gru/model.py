"""The GRU network: one hidden state per target step, mapped to a price."""

from __future__ import annotations

import torch
from torch import nn


class PriceGRU(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.price_head = nn.Linear(hidden_size, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """(batch, H, input_size) -> (batch, H) scaled prices."""
        hidden_states, _ = self.gru(inputs)
        return self.price_head(hidden_states).squeeze(-1)
