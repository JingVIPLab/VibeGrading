from __future__ import annotations

import torch
from torch import Tensor, nn


def default_wb_log_gains(size: int, *, dtype: torch.dtype = torch.float32) -> Tensor:
    if size < 2:
        raise ValueError("WB dictionary needs at least identity plus one entry")
    presets = [
        (1.0, 1.0, 1.0),
        (1.10, 1.00, 0.91),
        (0.91, 1.00, 1.10),
        (1.05, 0.97, 1.02),
        (0.97, 1.04, 0.99),
        (1.08, 0.98, 0.96),
        (0.96, 0.99, 1.08),
        (1.03, 1.02, 0.95),
    ]
    values = [presets[index % len(presets)] for index in range(size)]
    values[0] = (1.0, 1.0, 1.0)
    return torch.tensor(values, dtype=dtype).log()


class WhiteBalanceDictionary(nn.Module):
    def __init__(self, size: int = 8) -> None:
        super().__init__()
        initial = default_wb_log_gains(size)
        self.register_buffer("identity", initial[:1].clone())
        self.trainable_log_gains = nn.Parameter(initial[1:].clone())

    @property
    def log_gains(self) -> Tensor:
        return torch.cat((self.identity, self.trainable_log_gains), dim=0)

    def effective_gain(self, weights: Tensor, gate: Tensor) -> Tensor:
        if weights.ndim != 2 or weights.shape[1] != self.log_gains.shape[0]:
            raise ValueError("WB weights must have shape [N,dictionary_size]")
        if gate.ndim == 1:
            gate = gate[:, None]
        log_gain = torch.softmax(weights, dim=-1) @ self.log_gains
        return torch.exp(gate.clamp(0.0, 1.0) * log_gain)

    def forward(self, image: Tensor, weights: Tensor, gate: Tensor) -> Tensor:
        gain = self.effective_gain(weights, gate)
        if image.ndim == 4:
            return image * gain[:, :, None, None]
        if image.ndim >= 2 and image.shape[-1] == 3:
            shape = [gain.shape[0]] + [1] * (image.ndim - 2) + [3]
            return image * gain.reshape(shape)
        raise ValueError("WB input must be [N,3,H,W] or [N,...,3]")
