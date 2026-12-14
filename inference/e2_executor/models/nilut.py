from __future__ import annotations

import torch
from torch import Tensor, nn


class BoundedNILUT(nn.Module):
    """Small condition-aware bounded residual color MLP."""

    def __init__(
        self,
        condition_dim: int,
        width: int = 16,
        layers: int = 3,
        max_residual: float = 0.08,
    ) -> None:
        super().__init__()
        if layers < 2:
            raise ValueError("NILUT needs at least two linear layers")
        modules: list[nn.Module] = [nn.Linear(condition_dim + 3, width), nn.SiLU()]
        for _ in range(layers - 2):
            modules.extend((nn.Linear(width, width), nn.SiLU()))
        modules.extend((nn.Linear(width, 3), nn.Tanh()))
        self.network = nn.Sequential(*modules)
        self.max_residual = float(max_residual)
        nn.init.zeros_(self.network[-2].weight)
        nn.init.zeros_(self.network[-2].bias)

    def forward(self, values: Tensor, condition: Tensor, gate: Tensor) -> Tensor:
        if values.shape[0] != condition.shape[0] or values.shape[-1] != 3:
            raise ValueError("NILUT expects values [N,...,3] and condition [N,D]")
        if gate.ndim == 1:
            gate = gate[:, None]
        spatial = values.shape[1:-1]
        expanded = condition.reshape(
            condition.shape[0], *([1] * len(spatial)), condition.shape[1]
        )
        expanded = expanded.expand(condition.shape[0], *spatial, condition.shape[1])
        residual = self.network(torch.cat((values, expanded), dim=-1))
        gate_shape = [gate.shape[0]] + [1] * len(spatial) + [1]
        return (
            values
            + self.max_residual * gate.reshape(gate_shape).clamp(0.0, 1.0) * residual
        )
