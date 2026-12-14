from __future__ import annotations

import torch
from torch import Tensor


def luminance(image: Tensor) -> Tensor:
    weights = image.new_tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)
    return (image * weights).sum(1, keepdim=True)


def _decode(image: Tensor) -> Tensor:
    return torch.where(
        image <= 0.04045, image / 12.92, ((image + 0.055) / 1.055).clamp_min(0).pow(2.4)
    )


def _encode(image: Tensor) -> Tensor:
    return torch.where(
        image <= 0.0031308,
        12.92 * image,
        1.055 * image.clamp_min(1e-8).pow(1 / 2.4) - 0.055,
    )


def slice_lighting_grid(grid: Tensor, guide: Tensor) -> Tensor:
    """Trilinear slicing of [N,3,D,H,W] using position and a [N,1,h,w] guide."""
    if (
        grid.ndim != 5
        or grid.shape[1] != 3
        or guide.ndim != 4
        or guide.shape[:2] != (grid.shape[0], 1)
    ):
        raise ValueError("expected grid [N,3,D,H,W], guide [N,1,h,w]")
    n, c, d, h, w = grid.shape
    oh, ow = guide.shape[-2:]
    if min(d, h, w) < 2:
        raise ValueError("all grid axes must have at least two nodes")
    xx = (
        (torch.arange(ow, device=grid.device, dtype=grid.dtype) + 0.5) * w / ow - 0.5
    ).clamp(0, w - 1)
    yy = (
        (torch.arange(oh, device=grid.device, dtype=grid.dtype) + 0.5) * h / oh - 0.5
    ).clamp(0, h - 1)
    x = xx[None, None, :].expand(n, oh, ow)
    y = yy[None, :, None].expand(n, oh, ow)
    z = guide[:, 0].clamp(0, 1) * (d - 1)
    values = [x, y, z]
    sizes = [w, h, d]
    low = [v.floor().long() for v in values]
    high = [(v + 1).clamp(max=s - 1) for v, s in zip(low, sizes)]
    fractions = [v - lo.to(v.dtype) for v, lo in zip(values, low)]
    flat = grid.reshape(n, c, -1)
    out = grid.new_zeros((n, c, oh * ow))
    for corner in range(8):
        ix, iy, iz = [high[j] if (corner >> j) & 1 else low[j] for j in range(3)]
        weight = torch.ones_like(x)
        for j in range(3):
            weight = weight * (fractions[j] if (corner >> j) & 1 else 1 - fractions[j])
        address = ((iz * h + iy) * w + ix).reshape(n, 1, -1).expand(-1, c, -1)
        out = out + torch.gather(flat, 2, address) * weight.reshape(n, 1, -1)
    return out.reshape(n, c, oh, ow)


def apply_lighting(
    base: Tensor,
    ev: Tensor,
    *,
    strength: float | Tensor = 1.0,
    region: Tensor | None = None,
) -> Tensor:
    """Apply exposure to display RGB, with optional per-pixel control."""
    if base.ndim != 4 or base.shape[1] != 3:
        raise ValueError("base must be [N,3,H,W]")
    n = base.shape[0]
    amount = torch.as_tensor(strength, device=base.device, dtype=base.dtype)
    if amount.ndim == 0:
        amount = amount.expand(n)
    if (
        amount.shape != (n,)
        or not bool(torch.isfinite(amount).all())
        or bool(((amount < 0) | (amount > 1)).any())
    ):
        raise ValueError("strength must be scalar or [N], between zero and one")
    amount = amount.view(n, 1, 1, 1)
    if region is not None:
        if (
            region.shape != (n, 1, *base.shape[-2:])
            or not bool(torch.isfinite(region).all())
            or bool(((region < 0) | (region > 1)).any())
        ):
            raise ValueError("region must match [N,1,H,W] with values in [0,1]")
        amount = amount * region.to(base)
    effective = ev * amount
    linear = _decode(base) * torch.exp2(effective)
    image = _encode(linear.clamp(0, 1)).clamp(0, 1)
    return torch.where((amount == 0).expand_as(base), base, image)
