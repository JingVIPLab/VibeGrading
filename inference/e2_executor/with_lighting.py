"""Load the released seven-token color and continuous-lighting renderer."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..lighting.continuous import ContinuousLightingHead
from ..lighting.control import apply_lighting, luminance, slice_lighting_grid

from .models.e2_model import E2Model
from .models.pretrained_lut import PretrainedAiLUTBank
from .models.renderer import render_mixture_luts
from .native_inference import render_native


def scene_statistics(source: Tensor) -> Tensor:
    pixels = source.flatten(2)
    weights = pixels.new_tensor([0.2126, 0.7152, 0.0722])[None, :, None]
    light = (pixels * weights).sum(1)
    return torch.cat(
        (
            pixels.mean(2),
            pixels.std(2),
            light.mean(1, keepdim=True),
            light.std(1, keepdim=True),
        ),
        dim=1,
    )


class DiscretePlanEncoder(nn.Module):
    def __init__(self, vocab_sizes):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(size, 24) for size in vocab_sizes)
        self.network = nn.Sequential(
            nn.Linear(len(vocab_sizes) * 24, 192),
            nn.SiLU(),
            nn.Linear(192, 96),
            nn.LayerNorm(96),
        )

    def forward(self, tokens):
        fields = [
            embedding(tokens[:, i]) for i, embedding in enumerate(self.embeddings)
        ]
        return self.network(torch.cat(fields, dim=-1))


class E2WithLighting(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.schema = checkpoint["schema"]
        self.analysis_size = int(checkpoint["analysis_size"])
        fields = self.schema["ordered_output_dimensions"]
        self.vocabulary = {
            field: self.schema["field_contract"][field]["enum"] for field in fields
        }
        self.token_encoder = DiscretePlanEncoder(
            [len(v) for v in self.vocabulary.values()]
        )
        state = checkpoint["model"]
        bank = PretrainedAiLUTBank(
            state["executor.compiler.pretrained_lut.prototypes"],
            state["executor.compiler.pretrained_lut.identity"],
        )
        self.executor = E2Model(lut_bank=bank, **checkpoint["base_config"])
        self.lighting = ContinuousLightingHead(
            plan_dim=checkpoint["base_config"]["plan_dim"]
        )
        self.load_state_dict(state, strict=True)

    @classmethod
    def load_checkpoint(cls, path: Path, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (
            checkpoint.get("format") != "vibegrading.e2_with_lighting.v2"
            or checkpoint.get("lighting_mode") != "continuous"
            or checkpoint.get("bypass_color", False)
        ):
            raise ValueError(
                "Expected the VibeGrading full renderer with continuous lighting"
            )
        return cls(checkpoint).to(device).float().eval()

    def encode(self, plan: dict[str, str], device):
        if set(plan) != set(self.vocabulary):
            raise ValueError(
                "Expected seven grading fields: " + ", ".join(self.vocabulary)
            )
        indices = []
        for field, values in self.vocabulary.items():
            token = plan[field]
            if token not in values:
                raise ValueError(f"Invalid token for {field}: {token!r}")
            indices.append(values.index(token))
        return self.token_encoder(torch.tensor([indices], device=device))

    @torch.inference_mode()
    def forward(
        self, source, analysis, plan, *, strength=1.0, region=None, tile_size=512
    ):
        embedding = self.encode(plan, source.device)
        scene = scene_statistics(analysis)
        condition, params = self.executor.predict_parameters(embedding)
        luts = self.executor.compiler(params).to(analysis)
        small = F.interpolate(
            analysis,
            size=(self.executor.router_control_size,) * 2,
            mode="bilinear",
            align_corners=False,
        )
        _, weights = self.executor.router(
            small, condition, scene, output_image=analysis
        )
        preview = render_mixture_luts(analysis, luts, weights).clamp(0, 1)
        fields = self.lighting.predict_fields(analysis, preview, embedding)
        grid = self.lighting.compose_grid(fields)
        native = render_native(
            self.executor,
            source,
            embedding,
            scene,
            analysis_source=analysis,
            tile_size=tile_size,
        )
        exposure = slice_lighting_grid(grid, luminance(source))
        return apply_lighting(
            native.image.clamp(0, 1), exposure, strength=strength, region=region
        )
