"""Apply predicted LUTs to untouched full-resolution source pixels."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .models.e2_model import E2Model
from .models.renderer import render_mixture_luts
from .models.scene_router import luminance_edges


@dataclass
class NativeRenderResult:
    image: Tensor
    luts: Tensor
    control_logits: Tensor
    mixture_mean: Tensor


def _control_region(
    logits: Tensor,
    height: int,
    width: int,
    top: int,
    bottom: int,
    left: int,
    right: int,
) -> Tensor:
    # Global pixel-center coordinates, including each tile's convolution halo.
    # Border padding matches interpolate(..., align_corners=False).
    y = (torch.arange(top, bottom, device=logits.device, dtype=logits.dtype) + 0.5) * (
        2.0 / height
    ) - 1.0
    x = (torch.arange(left, right, device=logits.device, dtype=logits.dtype) + 0.5) * (
        2.0 / width
    ) - 1.0
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    grid = torch.stack((xx, yy), dim=-1)[None].expand(logits.shape[0], -1, -1, -1)
    return F.grid_sample(
        logits, grid, mode="bilinear", padding_mode="border", align_corners=False
    )


@torch.inference_mode()
def render_native(
    executor: E2Model,
    source: Tensor,
    plan_embedding: Tensor,
    scene_embedding: Tensor,
    *,
    analysis_source: Tensor,
    tile_size: int = 512,
    force_identity: bool = False,
) -> NativeRenderResult:
    """Analyze a separate proxy, refine weights against original edges, render natively.

    ``source`` is never resized: each output pixel is a mixture of LUT values
    evaluated at that exact source pixel. Tiling only bounds temporary memory.
    ``analysis_source`` may be the training-resolution proxy; it never supplies
    the RGB pixels used by the renderer.
    """
    if source.ndim != 4 or source.shape[1] != 3 or source.dtype != torch.float32:
        raise ValueError("source must be original-resolution float32 [N,3,H,W]")
    if analysis_source.ndim != 4 or analysis_source.shape[:2] != source.shape[:2]:
        raise ValueError("analysis_source must have matching batch/channels")
    if analysis_source.device != source.device or analysis_source.dtype != source.dtype:
        raise ValueError(
            "source and analysis_source must share device and float32 dtype"
        )
    if not isinstance(tile_size, int) or tile_size < 1:
        raise ValueError("tile_size must be a positive integer")
    if next(executor.parameters()).dtype != torch.float32:
        raise ValueError("native rendering requires a float32 executor")
    # Preserve color interpolation precision even if the caller uses AMP.
    with torch.autocast(device_type=source.device.type, enabled=False):
        condition, parameters = executor.predict_parameters(
            plan_embedding.float(), force_identity=force_identity
        )
        luts = executor.compiler(parameters).to(
            device=source.device, dtype=source.dtype
        )
        control = F.interpolate(
            analysis_source,
            size=(executor.router_control_size, executor.router_control_size),
            mode="bilinear",
            align_corners=False,
        )
        logits, _ = executor.router(
            control, condition, scene_embedding.float(), output_image=analysis_source
        )
        logits = logits.to(dtype=source.dtype)
        height, width = source.shape[-2:]
        output = torch.empty_like(source)
        weights_sum = source.new_zeros(
            (source.shape[0], luts.shape[1]), dtype=torch.float64
        )
        # Two 3x3 refinement convolutions plus a forward-difference edge operator.
        halo = 3
        for top in range(0, height, tile_size):
            bottom = min(height, top + tile_size)
            for left in range(0, width, tile_size):
                right = min(width, left + tile_size)
                y0, y1 = max(0, top - halo), min(height, bottom + halo)
                x0, x1 = max(0, left - halo), min(width, right + halo)
                original_crop = source[..., y0:y1, x0:x1]
                up = _control_region(logits, height, width, y0, y1, x0, x1)
                refinement_input = torch.cat(
                    (up, original_crop, luminance_edges(original_crop)), dim=1
                )
                mixture = torch.softmax(
                    up + executor.router.refine(refinement_input), dim=1
                )
                mixture = mixture[..., top - y0 : bottom - y0, left - x0 : right - x0]
                if force_identity:
                    mixture = torch.zeros_like(mixture)
                    mixture[:, 0] = 1.0
                # Only original source pixels enter LUT interpolation. No RGB resize.
                original_pixels = source[..., top:bottom, left:right]
                output[..., top:bottom, left:right] = render_mixture_luts(
                    original_pixels, luts, mixture
                )
                weights_sum += mixture.double().sum(dim=(-2, -1))
        return NativeRenderResult(output, luts, logits, weights_sum / (height * width))
