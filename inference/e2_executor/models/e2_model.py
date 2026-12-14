from __future__ import annotations

from torch import Tensor, nn

from .expert_gates import ExpertGateHead
from .plan_codec import PlanCodec
from .pretrained_lut import PretrainedAiLUTBank
from .scene_router import SceneAwareRouter
from .transform_compiler import CompiledParameters, TransformCompiler


class E2Model(nn.Module):
    def __init__(
        self,
        *,
        plan_dim: int = 96,
        hidden_dim: int = 64,
        scene_dim: int = 8,
        lut_size: int = 17,
        wb_dictionary_size: int = 8,
        tone_knots: int = 16,
        ccm_dictionary_size: int = 16,
        num_lut_experts: int = 4,
        router_control_size: int = 16,
        nilut_enabled: bool = True,
        nilut_width: int = 16,
        nilut_layers: int = 3,
        nilut_max_residual: float = 0.08,
        lut_bank: PretrainedAiLUTBank,
    ) -> None:
        super().__init__()
        self.plan_codec = PlanCodec(plan_dim, hidden_dim)
        self.gates = ExpertGateHead(hidden_dim, 4)
        self.wb_head = nn.Linear(hidden_dim, wb_dictionary_size)
        self.tone_head = nn.Linear(hidden_dim, 3 * (tone_knots - 1))
        self.ccm_head = nn.Linear(hidden_dim, ccm_dictionary_size)
        self.nilut_condition = nn.Linear(hidden_dim, hidden_dim)
        self.compiler = TransformCompiler(
            lut_size=lut_size,
            wb_dictionary_size=wb_dictionary_size,
            tone_knots=tone_knots,
            ccm_dictionary_size=ccm_dictionary_size,
            condition_dim=hidden_dim,
            nilut_enabled=nilut_enabled,
            nilut_width=nilut_width,
            nilut_layers=nilut_layers,
            nilut_max_residual=nilut_max_residual,
            lut_bank=lut_bank,
        )
        self.ailut_head = (
            nn.Linear(hidden_dim, self.compiler.pretrained_lut.num_prototypes)
            if self.compiler.pretrained_lut is not None
            else None
        )
        self.router = SceneAwareRouter(hidden_dim, scene_dim, num_lut_experts)
        self.tone_knots = tone_knots
        self.router_control_size = int(router_control_size)

    def predict_parameters(
        self, plan_embedding: Tensor, *, force_identity: bool = False
    ) -> tuple[Tensor, CompiledParameters]:
        condition = self.plan_codec(plan_embedding)
        parameters = CompiledParameters(
            wb_weights=self.wb_head(condition),
            tone_interval_logits=self.tone_head(condition).reshape(
                -1, 3, self.tone_knots - 1
            ),
            ccm_weights=self.ccm_head(condition),
            gates=self.gates(condition, force_identity=force_identity),
            nilut_condition=self.nilut_condition(condition),
            ailut_weights=self.ailut_head(condition)
            if self.ailut_head is not None
            else None,
        )
        return condition, parameters
