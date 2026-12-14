from __future__ import annotations

import torch
from torch import Tensor, nn


def default_ccm_dictionary(size: int, *, dtype: torch.dtype = torch.float32) -> Tensor:
    if size < 2:
        raise ValueError("CCM dictionary needs at least identity plus one entry")
    identity = torch.eye(3, dtype=dtype)
    matrices = [identity]
    generator = torch.Generator().manual_seed(731)
    for _ in range(size - 1):
        residual = 0.035 * torch.randn(3, 3, generator=generator, dtype=dtype)
        residual = residual - residual.mean(dim=1, keepdim=True)
        matrices.append(identity + residual)
    return torch.stack(matrices)


class CCMDictionary(nn.Module):
    def __init__(self, size: int = 16) -> None:
        super().__init__()
        initial = default_ccm_dictionary(size)
        self.register_buffer("identity", initial[:1].clone())
        self.trainable_matrices = nn.Parameter(initial[1:].clone())

    @property
    def matrices(self) -> Tensor:
        return torch.cat((self.identity, self.trainable_matrices), dim=0)

    def effective_matrix(self, weights: Tensor, gate: Tensor) -> Tensor:
        if gate.ndim == 1:
            gate = gate[:, None]
        probabilities = torch.softmax(weights, dim=-1)
        mixed = torch.einsum("nd,dij->nij", probabilities, self.matrices)
        identity = torch.eye(3, device=mixed.device, dtype=mixed.dtype).unsqueeze(0)
        return identity + gate[:, :, None].clamp(0.0, 1.0) * (mixed - identity)

    def forward(self, image: Tensor, weights: Tensor, gate: Tensor) -> Tensor:
        matrix = self.effective_matrix(weights, gate)
        if image.ndim == 4 and image.shape[1] == 3:
            return torch.einsum("nij,njhw->nihw", matrix, image)
        if image.shape[-1] == 3:
            return torch.einsum("nij,n...j->n...i", matrix, image)
        raise ValueError("CCM input must be [N,3,H,W] or [N,...,3]")
