from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def luminance_edges(image: Tensor) -> Tensor:
    luma = 0.2126 * image[:, 0:1] + 0.7152 * image[:, 1:2] + 0.0722 * image[:, 2:3]
    dx = F.pad(luma[..., 1:] - luma[..., :-1], (0, 1, 0, 0))
    dy = F.pad(luma[..., 1:, :] - luma[..., :-1, :], (0, 0, 0, 1))
    return torch.sqrt(dx.square() + dy.square() + 1e-8)


class SceneAwareRouter(nn.Module):
    """Dense router with plan/scene FiLM and post-upsample edge refinement."""

    def __init__(
        self, hidden_dim: int, scene_dim: int, num_experts: int, width: int = 24
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.encoder = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
        )
        self.film = nn.Linear(hidden_dim + scene_dim, width * 2)
        self.logits = nn.Conv2d(width, num_experts, 1)
        self.refine = nn.Sequential(
            nn.Conv2d(num_experts + 4, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, num_experts, 3, padding=1),
        )
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)
        with torch.no_grad():
            self.logits.bias[0] = 1.5
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(
        self,
        control_image: Tensor,
        condition: Tensor,
        scene_embedding: Tensor,
        *,
        output_image: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        features = self.encoder(control_image)
        film = self.film(torch.cat((condition, scene_embedding), dim=-1))
        scale, bias = film.chunk(2, dim=-1)
        features = (
            features * (1.0 + 0.1 * scale[:, :, None, None])
            + 0.1 * bias[:, :, None, None]
        )
        control_logits = self.logits(features)
        source = control_image if output_image is None else output_image
        upsampled = F.interpolate(
            control_logits, size=source.shape[-2:], mode="bilinear", align_corners=False
        )
        refinement_input = torch.cat(
            (upsampled, source, luminance_edges(source)), dim=1
        )
        refined = upsampled + self.refine(refinement_input)
        return control_logits, torch.softmax(refined, dim=1)
