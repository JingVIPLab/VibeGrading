"""Learn continuous local exposure and chromatic gain without light categories.

This is an image-conditioned appearance residual, not an identified physical
light source. No hue templates, style IDs, or category classifier are used.
"""

import torch
import torch.nn.functional as F
from torch import nn


class ContinuousLightingHead(nn.Module):
    def __init__(self, plan_dim=96, width=24, grid_size=8, depth=8, max_ev=2.0):
        super().__init__()
        self.grid_size, self.depth, self.max_ev = grid_size, depth, max_ev
        self.encoder = nn.Sequential(
            nn.Conv2d(6, 16, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(16, width, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, 2, 1),
            nn.SiLU(),
        )
        self.film = nn.Linear(plan_dim, 2 * width)
        self.output = nn.Conv2d(width, 4 * depth, 1)
        # Begin with zero residual, including zero chromatic gain.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def predict_fields(self, source, base, plan):
        features = self.encoder(torch.cat([source, base], 1))
        scale, bias = self.film(plan).chunk(2, 1)
        features = (
            features * (1 + 0.1 * scale[:, :, None, None])
            + 0.1 * bias[:, :, None, None]
        )
        raw = self.output(F.adaptive_avg_pool2d(features, (self.grid_size,) * 2))
        raw = raw.reshape(-1, 4, self.depth, self.grid_size, self.grid_size)
        exposure, chroma = raw[:, :1], raw[:, 1:]
        # This separates common exposure from channel differences; it does not
        # constrain the sign or hue of any learned channel difference.
        chroma = chroma - chroma.mean(1, keepdim=True)
        return exposure, chroma

    def compose_grid(self, fields):
        exposure, chroma = fields
        return self.max_ev * torch.tanh((exposure + chroma) / self.max_ev)
