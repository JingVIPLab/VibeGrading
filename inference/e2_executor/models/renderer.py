from __future__ import annotations

import torch
from torch import Tensor


def _validate_image_lut(image: Tensor, lut: Tensor) -> tuple[Tensor, Tensor]:
    if image.ndim != 4 or image.shape[1] != 3 or not image.is_floating_point():
        raise ValueError("image must be floating [N,3,H,W]")
    if lut.ndim == 4:
        lut = lut.unsqueeze(0)
    if lut.ndim != 5 or lut.shape[-1] != 3:
        raise ValueError("lut must be [N,S,S,S,3] or [S,S,S,3]")
    if lut.shape[0] == 1 and image.shape[0] > 1:
        lut = lut.expand(image.shape[0], -1, -1, -1, -1)
    if lut.shape[0] != image.shape[0] or len(set(lut.shape[1:4])) != 1:
        raise ValueError("LUT batch must match and RGB axes must be equal")
    if lut.device != image.device or lut.dtype != image.dtype:
        raise ValueError("image and LUT must share device and dtype")
    return image, lut


def trilinear_lut(image: Tensor, lut: Tensor) -> Tensor:
    image, lut = _validate_image_lut(image, lut)
    batch, _, height, width = image.shape
    size = lut.shape[1]
    pixels = image.permute(0, 2, 3, 1).clamp(0.0, 1.0)
    coordinate = pixels * (size - 1)
    low = coordinate.floor().long()
    high = (low + 1).clamp(max=size - 1)
    fraction = coordinate - low.to(coordinate.dtype)
    flat = lut.reshape(batch, size**3, 3)
    output = image.new_zeros((batch, height, width, 3))
    for corner in range(8):
        indices = []
        weight = image.new_ones((batch, height, width))
        for axis in range(3):
            use_high = (corner >> axis) & 1
            indices.append(high[..., axis] if use_high else low[..., axis])
            weight = weight * (
                fraction[..., axis] if use_high else 1.0 - fraction[..., axis]
            )
        flat_index = (indices[0] * size + indices[1]) * size + indices[2]
        values = torch.gather(
            flat, 1, flat_index.reshape(batch, -1, 1).expand(-1, -1, 3)
        )
        output = output + weight[..., None] * values.reshape(batch, height, width, 3)
    return output.permute(0, 3, 1, 2).contiguous()


def render_mixture_luts(
    image: Tensor,
    luts: Tensor,
    mixture: Tensor,
    *,
    tile_size: int | None = None,
) -> Tensor:
    if luts.ndim != 6 or luts.shape[-1] != 3:
        raise ValueError("luts must have shape [N,K,S,S,S,3]")
    if (
        mixture.ndim != 4
        or mixture.shape[:2] != luts.shape[:2]
        or mixture.shape[2:] != image.shape[2:]
    ):
        raise ValueError("mixture must have shape [N,K,H,W]")
    if not torch.allclose(
        mixture.sum(dim=1), torch.ones_like(mixture[:, 0]), atol=2e-4, rtol=2e-4
    ):
        raise ValueError("mixture maps must sum to one")
    if tile_size is not None and (
        image.shape[-2] > tile_size or image.shape[-1] > tile_size
    ):
        output = torch.empty_like(image)
        for top in range(0, image.shape[-2], tile_size):
            for left in range(0, image.shape[-1], tile_size):
                bottom = min(top + tile_size, image.shape[-2])
                right = min(left + tile_size, image.shape[-1])
                output[..., top:bottom, left:right] = render_mixture_luts(
                    image[..., top:bottom, left:right],
                    luts,
                    mixture[..., top:bottom, left:right],
                )
        return output
    rendered = []
    for expert in range(luts.shape[1]):
        rendered.append(trilinear_lut(image, luts[:, expert]))
    stack = torch.stack(rendered, dim=1)
    return (stack * mixture[:, :, None]).sum(dim=1)
