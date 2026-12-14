from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .color_ccm import CCMDictionary
from .nilut import BoundedNILUT
from .pretrained_lut import PretrainedAiLUTBank
from .tone_curves import MonotonicToneCurve
from .wb_dictionary import WhiteBalanceDictionary


@dataclass
class CompiledParameters:
    wb_weights: Tensor
    tone_interval_logits: Tensor
    ccm_weights: Tensor
    gates: Tensor
    nilut_condition: Tensor
    ailut_weights: Tensor | None = None

    def validate(self) -> None:
        batch = self.gates.shape[0]
        tensors = (
            self.wb_weights,
            self.tone_interval_logits,
            self.ccm_weights,
            self.nilut_condition,
        )
        if self.gates.ndim != 2 or self.gates.shape[1] != 4:
            raise ValueError("gates must have shape [N,4]")
        if any(value.shape[0] != batch for value in tensors):
            raise ValueError("all compiled parameters must share a batch dimension")
        if self.ailut_weights is not None and self.ailut_weights.shape[0] != batch:
            raise ValueError("AiLUT weights must share the compiled batch dimension")


def identity_grid(size: int, batch_size: int, *, device, dtype) -> Tensor:
    axis = torch.linspace(0.0, 1.0, size, device=device, dtype=dtype)
    red, green, blue = torch.meshgrid(axis, axis, axis, indexing="ij")
    return (
        torch.stack((red, green, blue), dim=-1)
        .unsqueeze(0)
        .expand(batch_size, -1, -1, -1, -1)
        .clone()
    )


class TransformCompiler(nn.Module):
    """Compile parallel parameters with the fixed WB -> Tone -> Color order."""

    expert_names = ("identity", "global", "local_wb_color", "local_tone_color")

    def __init__(
        self,
        *,
        lut_size: int = 17,
        wb_dictionary_size: int = 8,
        tone_knots: int = 16,
        ccm_dictionary_size: int = 16,
        condition_dim: int = 64,
        nilut_enabled: bool = True,
        nilut_width: int = 16,
        nilut_layers: int = 3,
        nilut_max_residual: float = 0.08,
        lut_bank: PretrainedAiLUTBank,
    ) -> None:
        super().__init__()
        self.lut_size = int(lut_size)
        self.wb = WhiteBalanceDictionary(wb_dictionary_size)
        self.tone = MonotonicToneCurve(tone_knots)
        self.ccm = CCMDictionary(ccm_dictionary_size)
        self.nilut = (
            BoundedNILUT(condition_dim, nilut_width, nilut_layers, nilut_max_residual)
            if nilut_enabled
            else None
        )
        self.pretrained_lut = lut_bank

    def apply_direct(
        self,
        values: Tensor,
        parameters: CompiledParameters,
        *,
        gate_mask: Tensor | None = None,
    ) -> Tensor:
        parameters.validate()
        gates = parameters.gates
        if gate_mask is not None:
            gates = gates * gate_mask.to(device=gates.device, dtype=gates.dtype)
        output = self.wb(values, parameters.wb_weights, gates[:, 0])
        output = self.tone(output, parameters.tone_interval_logits, gates[:, 1])
        output = self.ccm(output, parameters.ccm_weights, gates[:, 2])
        if self.pretrained_lut is not None:
            if parameters.ailut_weights is None:
                raise ValueError("pretrained AiLUT is enabled but weights are missing")
            output = self.pretrained_lut(output, parameters.ailut_weights, gates[:, 3])
        if self.nilut is not None:
            if output.ndim == 4 and output.shape[1] == 3:
                last = output.permute(0, 2, 3, 1)
                last = self.nilut(last, parameters.nilut_condition, gates[:, 3])
                output = last.permute(0, 3, 1, 2).contiguous()
            else:
                output = self.nilut(output, parameters.nilut_condition, gates[:, 3])
        return output

    def forward(self, parameters: CompiledParameters) -> Tensor:
        parameters.validate()
        batch = parameters.gates.shape[0]
        grid = identity_grid(
            self.lut_size,
            batch,
            device=parameters.gates.device,
            dtype=parameters.gates.dtype,
        )
        masks = grid.new_tensor(
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 1.0],
                [1.0, 0.0, 1.0, 1.0],
                [0.0, 1.0, 1.0, 1.0],
            ]
        )
        luts = []
        for mask in masks:
            if not mask.any():
                luts.append(grid)
            else:
                luts.append(self.apply_direct(grid, parameters, gate_mask=mask[None]))
        return torch.stack(luts, dim=1)
