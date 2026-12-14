from __future__ import annotations

from torch import Tensor, nn


class PlanCodec(nn.Module):
    """Project the seven-field plan embedding into the renderer condition space."""

    def __init__(self, plan_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(plan_dim),
            nn.Linear(plan_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, plan_embedding: Tensor) -> Tensor:
        if plan_embedding.ndim != 2:
            raise ValueError("plan_embedding must have shape [N,D]")
        return self.network(plan_embedding)
