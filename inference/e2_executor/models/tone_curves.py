from __future__ import annotations

import torch
from torch import Tensor, nn


def interval_logits_to_curve(logits: Tensor, gate: Tensor | None = None) -> Tensor:
    if logits.ndim != 3 or logits.shape[1] not in (1, 3) or logits.shape[2] < 2:
        raise ValueError("tone logits must have shape [N,1|3,K-1]")
    intervals = torch.softmax(logits, dim=-1)
    curve = torch.cat(
        (logits.new_zeros((*logits.shape[:2], 1)), intervals.cumsum(dim=-1)), dim=-1
    )
    curve[..., -1] = 1.0
    if gate is not None:
        if gate.ndim == 1:
            gate = gate[:, None]
        identity = torch.linspace(
            0.0, 1.0, curve.shape[-1], device=curve.device, dtype=curve.dtype
        )
        identity = identity.view(1, 1, -1)
        curve = identity + gate[:, :, None].clamp(0.0, 1.0) * (curve - identity)
    return curve


def _apply_curves_last(values: Tensor, curves: Tensor) -> Tensor:
    batch, channels, knots = curves.shape
    if channels == 1:
        curves = curves.expand(-1, 3, -1)
    flat = values.clamp(0.0, 1.0).reshape(batch, -1, 3)
    outputs = []
    for channel in range(3):
        coordinate = flat[..., channel] * (knots - 1)
        low = coordinate.floor().long().clamp(max=knots - 2)
        fraction = coordinate - low.to(coordinate.dtype)
        axis_curve = curves[:, channel]
        low_value = torch.gather(axis_curve, 1, low)
        high_value = torch.gather(axis_curve, 1, low + 1)
        outputs.append(low_value + fraction * (high_value - low_value))
    return torch.stack(outputs, dim=-1).reshape_as(values)


class MonotonicToneCurve(nn.Module):
    def __init__(self, knot_count: int = 16) -> None:
        super().__init__()
        if knot_count < 4:
            raise ValueError("tone curve requires at least four knots")
        self.knot_count = knot_count

    def curves(self, interval_logits: Tensor, gate: Tensor) -> Tensor:
        if interval_logits.shape[-1] != self.knot_count - 1:
            raise ValueError("tone interval count does not match knot_count")
        return interval_logits_to_curve(interval_logits, gate)

    def forward(self, image: Tensor, interval_logits: Tensor, gate: Tensor) -> Tensor:
        curves = self.curves(interval_logits, gate)
        if image.ndim == 4 and image.shape[1] == 3:
            values = image.permute(0, 2, 3, 1)
            return _apply_curves_last(values, curves).permute(0, 3, 1, 2).contiguous()
        if image.shape[-1] == 3:
            return _apply_curves_last(image, curves)
        raise ValueError("tone input must be [N,3,H,W] or [N,...,3]")
