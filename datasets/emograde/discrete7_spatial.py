"""Seven-field grading labels and planner response serialization."""

import json
from collections.abc import Mapping
from pathlib import Path

SCHEMA_PATH = (
    Path(__file__).resolve().parents[1]
    / "resources/schema/discrete7_spatial_schema.json"
)
SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
OUTPUT_DIMENSIONS = tuple(SCHEMA["ordered_output_dimensions"])
OUTPUT_TOKENS = {
    field: tuple(SCHEMA["field_contract"][field]["enum"]) for field in OUTPUT_DIMENSIONS
}


def _three_way(
    value: float, lower: float, upper: float, tokens: tuple[str, str, str]
) -> str:
    if value < lower:
        return tokens[0]
    if value >= upper:
        return tokens[2]
    return tokens[1]


def build_output_blocks(
    emotion_group: int,
    grade_direction: int,
    diagnostics: Mapping[str, float],
    spatial_token: str,
) -> dict[str, str]:
    """Map zero-based fitted cluster indices and measured color changes to the planner vocabulary."""
    if not 0 <= emotion_group < len(OUTPUT_TOKENS["emotion_group"]):
        raise ValueError("Invalid emotion cluster index")
    if not 0 <= grade_direction < len(OUTPUT_TOKENS["grade_direction"]):
        raise ValueError("Invalid direction cluster index")
    blocks = {
        "emotion_group": OUTPUT_TOKENS["emotion_group"][emotion_group],
        "grade_direction": OUTPUT_TOKENS["grade_direction"][grade_direction],
        "strength": _three_way(
            diagnostics["delta_e_mean"], 14.951, 20.569, OUTPUT_TOKENS["strength"]
        ),
        "brightness": _three_way(
            diagnostics["delta_L_mean"], -3.0, 3.0, OUTPUT_TOKENS["brightness"]
        ),
        "contrast": _three_way(
            diagnostics["delta_L_contrast"], -2.0, 2.0, OUTPUT_TOKENS["contrast"]
        ),
        "chroma": _three_way(
            diagnostics["delta_C_mean"], -3.0, 3.0, OUTPUT_TOKENS["chroma"]
        ),
        "spatial": spatial_token,
    }
    validate_output_blocks(blocks)
    return blocks


def validate_output_blocks(blocks: Mapping[str, str]) -> None:
    if tuple(blocks) != OUTPUT_DIMENSIONS:
        raise ValueError(f"blocks must use ordered dimensions {OUTPUT_DIMENSIONS}")
    for field in OUTPUT_DIMENSIONS:
        if blocks[field] not in OUTPUT_TOKENS[field]:
            raise ValueError(f"{field} must contain one allowed token")


def render_target(blocks: Mapping[str, str]) -> str:
    validate_output_blocks(blocks)
    return "\n".join(
        f"<|{name}_start|>{blocks[name]}<|{name}_end|>" for name in OUTPUT_DIMENSIONS
    )
