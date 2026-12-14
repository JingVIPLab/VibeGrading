from __future__ import annotations

import torch
from torch import Tensor, nn


class ExpertGateHead(nn.Module):
    """Predict bounded independent WB/Tone/Color/NILUT gates."""

    def __init__(self, hidden_dim: int, gate_count: int = 4) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_dim, gate_count)
        nn.init.zeros_(self.linear.weight)
        nn.init.constant_(self.linear.bias, -2.0)

    def forward(self, condition: Tensor, *, force_identity: bool = False) -> Tensor:
        if force_identity:
            return condition.new_zeros((condition.shape[0], self.linear.out_features))
        return torch.sigmoid(self.linear(condition))
