from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .color_shift import srgb_to_lab

SPATIAL_TOKENS = (
    "<SPATIAL_GLOBAL>",
    "<SPATIAL_CENTER>",
    "<SPATIAL_UPPER>",
    "<SPATIAL_LOWER>",
    "<SPATIAL_PERIPHERY>",
    "<SPATIAL_MIXED>",
)

SPATIAL_POLICY_VERSION = "balanced_a_v2"
GLOBAL_ENTROPY_MIN = 0.97
GLOBAL_COVERAGE_MIN = 0.75
GLOBAL_MAX_REGION_ENRICHMENT = 1.40
LOCAL_MIN_REGION_ENRICHMENT = 1.22
LOCAL_MIN_REGION_MARGIN = 0.08


@dataclass(frozen=True)
class SpatialDeltaResult:
    token: str
    heatmap: np.ndarray
    valid_mask: np.ndarray
    alignment_dx: int
    alignment_dy: int
    diagnostics: dict[str, float | str | bool]


def _gradient(values: np.ndarray) -> np.ndarray:
    dx = np.zeros_like(values, dtype=np.float32)
    dy = np.zeros_like(values, dtype=np.float32)
    dx[:, 1:] = np.abs(values[:, 1:] - values[:, :-1])
    dy[1:, :] = np.abs(values[1:, :] - values[:-1, :])
    return np.hypot(dx, dy)


def _overlap_slices(height: int, width: int, dx: int, dy: int):
    if dx >= 0:
        source_x, target_x = slice(0, width - dx), slice(dx, width)
    else:
        source_x, target_x = slice(-dx, width), slice(0, width + dx)
    if dy >= 0:
        source_y, target_y = slice(0, height - dy), slice(dy, height)
    else:
        source_y, target_y = slice(-dy, height), slice(0, height + dy)
    return (source_y, source_x), (target_y, target_x)


def estimate_global_alignment(
    source_l: np.ndarray, target_l: np.ndarray, max_shift: int = 3
) -> tuple[int, int]:
    source_edge = _gradient(source_l)
    target_edge = _gradient(target_l)
    source_edge = (source_edge - source_edge.mean()) / max(
        float(source_edge.std()), 1.0e-6
    )
    target_edge = (target_edge - target_edge.mean()) / max(
        float(target_edge.std()), 1.0e-6
    )
    height, width = source_l.shape
    best = (float("inf"), 0, 0)
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            source_slice, target_slice = _overlap_slices(height, width, dx, dy)
            left = source_edge[source_slice]
            right = target_edge[target_slice]
            margin = max_shift + 1
            if min(left.shape) > 2 * margin:
                left = left[margin:-margin, margin:-margin]
                right = right[margin:-margin, margin:-margin]
            score = float(np.mean(np.abs(left - right)))
            candidate = (score, abs(dx) + abs(dy), dx, dy)
            if candidate < (best[0], abs(best[1]) + abs(best[2]), best[1], best[2]):
                best = (score, dx, dy)
    return best[1], best[2]


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    output = mask.copy()
    height, width = mask.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            source_y = slice(max(0, -dy), min(height, height - dy))
            source_x = slice(max(0, -dx), min(width, width - dx))
            target_y = slice(max(0, dy), min(height, height + dy))
            target_x = slice(max(0, dx), min(width, width + dx))
            output[target_y, target_x] |= mask[source_y, source_x]
    return output


def _grid_entropy(weights: np.ndarray, valid: np.ndarray, grid: int = 4) -> float:
    height, width = weights.shape
    densities = []
    for row in range(grid):
        y0, y1 = round(row * height / grid), round((row + 1) * height / grid)
        for column in range(grid):
            x0, x1 = round(column * width / grid), round((column + 1) * width / grid)
            cell_valid = valid[y0:y1, x0:x1]
            if np.any(cell_valid):
                densities.append(float(weights[y0:y1, x0:x1][cell_valid].mean()))
            else:
                densities.append(0.0)
    probability = np.asarray(densities, dtype=np.float64)
    probability /= max(float(probability.sum()), 1.0e-12)
    return float(
        -(probability * np.log(probability + 1.0e-12)).sum() / np.log(grid * grid)
    )


def _region_masks(height: int, width: int) -> dict[str, np.ndarray]:
    y, x = np.mgrid[0:height, 0:width]
    xn = (x + 0.5) / width
    yn = (y + 0.5) / height
    center = (xn >= 0.25) & (xn <= 0.75) & (yn >= 0.25) & (yn <= 0.75)
    upper = (yn < 0.33) & (xn >= 0.15) & (xn <= 0.85)
    lower = (yn > 0.67) & (xn >= 0.15) & (xn <= 0.85)
    periphery = ~(center | upper | lower)
    return {
        "center": center,
        "upper": upper,
        "lower": lower,
        "periphery": periphery,
    }


def analyze_spatial_delta(
    source_rgb: np.ndarray,
    target_rgb: np.ndarray,
    *,
    max_shift: int = 3,
    edge_percentile: float = 82.0,
) -> SpatialDeltaResult:
    source = np.asarray(source_rgb, dtype=np.float32)
    target = np.asarray(target_rgb, dtype=np.float32)
    if source.shape != target.shape or source.ndim != 3 or source.shape[-1] != 3:
        raise ValueError("source and target must have the same HxWx3 shape")
    source_lab_full = srgb_to_lab(source)
    target_lab_full = srgb_to_lab(target)
    dx, dy = estimate_global_alignment(
        source_lab_full[..., 0], target_lab_full[..., 0], max_shift
    )
    source_slice, target_slice = _overlap_slices(
        source.shape[0], source.shape[1], dx, dy
    )
    source_lab = source_lab_full[source_slice]
    target_lab = target_lab_full[target_slice]
    delta_e = np.linalg.norm(target_lab - source_lab, axis=-1).astype(np.float32)

    source_gradient = _gradient(source_lab[..., 0])
    target_gradient = _gradient(target_lab[..., 0])
    source_threshold = float(np.percentile(source_gradient, edge_percentile))
    target_threshold = float(np.percentile(target_gradient, edge_percentile))
    edge_mask = _dilate(
        (source_gradient >= source_threshold) | (target_gradient >= target_threshold),
        radius=1,
    )
    valid = ~edge_mask
    border = max(2, round(min(valid.shape) * 0.02))
    valid[:border, :] = False
    valid[-border:, :] = False
    valid[:, :border] = False
    valid[:, -border:] = False
    if float(valid.mean()) < 0.25:
        valid = np.ones_like(valid, dtype=bool)
        valid[:border, :] = False
        valid[-border:, :] = False
        valid[:, :border] = False
        valid[:, -border:] = False

    valid_values = delta_e[valid]
    clip_value = max(float(np.percentile(valid_values, 97)), 1.0e-6)
    weights = np.minimum(delta_e, clip_value)
    weights[~valid] = 0.0
    heatmap = np.clip(weights / clip_value, 0.0, 1.0)
    entropy = _grid_entropy(weights, valid)
    perceptible_threshold = max(2.3, 0.25 * float(np.percentile(valid_values, 90)))
    coverage = float(np.mean(valid_values >= perceptible_threshold))

    masks = _region_masks(*weights.shape)
    global_density = float(weights[valid].mean())
    region_rows: dict[str, dict[str, float]] = {}
    for name, mask in masks.items():
        selected = mask & valid
        density = float(weights[selected].mean()) if np.any(selected) else 0.0
        region_rows[name] = {
            "area_fraction": float(selected.sum() / max(valid.sum(), 1)),
            "energy_fraction": float(
                weights[selected].sum() / max(weights[valid].sum(), 1.0e-8)
            ),
            "density_enrichment": density / max(global_density, 1.0e-8),
        }
    ranked = sorted(
        region_rows,
        key=lambda name: (
            region_rows[name]["density_enrichment"],
            region_rows[name]["energy_fraction"],
        ),
        reverse=True,
    )
    top = ranked[0]
    top_enrichment = region_rows[top]["density_enrichment"]
    second_enrichment = region_rows[ranked[1]]["density_enrichment"]
    if (
        entropy >= GLOBAL_ENTROPY_MIN
        and coverage >= GLOBAL_COVERAGE_MIN
        and top_enrichment < GLOBAL_MAX_REGION_ENRICHMENT
    ):
        token = "<SPATIAL_GLOBAL>"
    elif (
        top_enrichment >= LOCAL_MIN_REGION_ENRICHMENT
        and top_enrichment - second_enrichment >= LOCAL_MIN_REGION_MARGIN
    ):
        token = {
            "center": "<SPATIAL_CENTER>",
            "upper": "<SPATIAL_UPPER>",
            "lower": "<SPATIAL_LOWER>",
            "periphery": "<SPATIAL_PERIPHERY>",
        }[top]
    else:
        token = "<SPATIAL_MIXED>"

    heat_gradient = _gradient(heatmap)
    diagnostics: dict[str, float | str | bool] = {
        "alignment_dx": float(dx),
        "alignment_dy": float(dy),
        "excluded_edge_fraction": float(1.0 - valid.mean()),
        "delta_e_mean_valid": float(valid_values.mean()),
        "delta_e_p90_valid": float(np.percentile(valid_values, 90)),
        "perceptible_coverage": coverage,
        "grid_entropy": entropy,
        "top_region": top,
        "top_region_enrichment": float(top_enrichment),
        "region_margin": float(top_enrichment - second_enrichment),
        "heatmap_total_variation": float(heat_gradient[valid].mean()),
        "semantic_mask_available": False,
        "spatial_policy_version": SPATIAL_POLICY_VERSION,
    }
    for name, row in region_rows.items():
        for metric, value in row.items():
            diagnostics[f"{name}_{metric}"] = float(value)
    return SpatialDeltaResult(
        token=token,
        heatmap=heatmap,
        valid_mask=valid,
        alignment_dx=dx,
        alignment_dy=dy,
        diagnostics=diagnostics,
    )


__all__ = [
    "GLOBAL_COVERAGE_MIN",
    "GLOBAL_ENTROPY_MIN",
    "GLOBAL_MAX_REGION_ENRICHMENT",
    "LOCAL_MIN_REGION_ENRICHMENT",
    "LOCAL_MIN_REGION_MARGIN",
    "SPATIAL_POLICY_VERSION",
    "SPATIAL_TOKENS",
    "SpatialDeltaResult",
    "analyze_spatial_delta",
    "estimate_global_alignment",
]
