"""LUT prototypes are embedded in the released renderer checkpoint."""

import torch
from torch import Tensor, nn

from .renderer import trilinear_lut


class PretrainedAiLUTBank(nn.Module):
    def __init__(self, prototypes: Tensor, identity: Tensor):
        super().__init__()
        if (
            prototypes.ndim != 5
            or identity.ndim != 4
            or prototypes.shape[1:] != identity.shape
        ):
            raise ValueError("Invalid embedded LUT dimensions")
        self.register_buffer("prototypes", prototypes.detach().float().clone())
        self.register_buffer("identity", identity.detach().float().clone())

    @property
    def num_prototypes(self) -> int:
        return int(self.prototypes.shape[0])

    def fused_lut(self, weights: Tensor, gate: Tensor) -> Tensor:
        if weights.ndim != 2 or weights.shape[1] != self.num_prototypes:
            raise ValueError("AiLUT weights must have shape [N,num_prototypes]")
        if gate.ndim == 1:
            gate = gate[:, None]
        probabilities = torch.softmax(weights, dim=-1)
        mixed = torch.einsum("nk,k...c->n...c", probabilities, self.prototypes)
        identity = self.identity.unsqueeze(0)
        strength = gate.clamp(0.0, 1.0).reshape(-1, 1, 1, 1, 1)
        return identity + strength * (mixed - identity)

    def forward(self, values: Tensor, weights: Tensor, gate: Tensor) -> Tensor:
        lut = self.fused_lut(weights, gate).to(device=values.device, dtype=values.dtype)
        if values.ndim == 4 and values.shape[1] == 3:
            return trilinear_lut(values, lut)
        if values.ndim >= 2 and values.shape[-1] == 3:
            batch = values.shape[0]
            spatial = values.shape[1:-1]
            image = values.reshape(batch, -1, 3).transpose(1, 2).unsqueeze(-1)
            rendered = trilinear_lut(image, lut)
            return rendered.squeeze(-1).transpose(1, 2).reshape(batch, *spatial, 3)
        raise ValueError("AiLUT input must be [N,3,H,W] or [N,...,3]")


__all__ = ["PretrainedAiLUTBank"]
