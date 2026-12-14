"""Pair diagnostics from the FiveK / PPR10K expert-retouch annotation pipeline."""

import math
from pathlib import Path

import numpy as np
from PIL import Image


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    matrix = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    )
    xyz = linear @ matrix.T / np.array([0.95047, 1.0, 1.08883])
    delta = 6 / 29
    f = np.where(
        xyz > delta**3,
        np.maximum(xyz, delta**3) ** (1 / 3),
        xyz / (3 * delta**2) + 4 / 29,
    )
    return np.stack(
        (
            116 * f[..., 1] - 16,
            500 * (f[..., 0] - f[..., 1]),
            200 * (f[..., 1] - f[..., 2]),
        ),
        axis=-1,
    )


def load(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as opened:
        image = opened.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
    return np.asarray(image, dtype=np.float32) / 255.0


def scalar_token(
    value: float, low: float, high: float, names: tuple[str, str, str]
) -> str:
    return names[0] if value < low else names[2] if value > high else names[1]


def diagnostics(source: np.ndarray, target: np.ndarray) -> tuple[dict, dict]:
    sl, tl = rgb_to_lab(source), rgb_to_lab(target)
    delta = tl - sl
    delta_e = np.linalg.norm(delta, axis=-1)
    sc = np.sqrt(sl[..., 1] ** 2 + sl[..., 2] ** 2)
    tc = np.sqrt(tl[..., 1] ** 2 + tl[..., 2] ** 2)
    identity_rmse = float(np.sqrt(np.mean((target - source) ** 2)))
    flat_s = source.reshape(-1, 3)
    flat_t = target.reshape(-1, 3)
    sample = np.linspace(0, len(flat_s) - 1, min(4096, len(flat_s))).astype(int)
    x = np.concatenate(
        (flat_s[sample], np.ones((len(sample), 1), dtype=np.float32)), axis=1
    )
    beta, *_ = np.linalg.lstsq(x, flat_t[sample], rcond=None)
    predicted = np.clip(x @ beta, 0, 1)
    affine_rmse = float(np.sqrt(np.mean((predicted - flat_t[sample]) ** 2)))
    continuous = {
        "delta_e_mean": float(delta_e.mean()),
        "delta_e_median": float(np.median(delta_e)),
        "delta_e_p90": float(np.percentile(delta_e, 90)),
        "delta_L_mean": float(delta[..., 0].mean()),
        "delta_a_mean": float(delta[..., 1].mean()),
        "delta_b_mean": float(delta[..., 2].mean()),
        "delta_C_mean": float((tc - sc).mean()),
        "delta_L_contrast": float(tl[..., 0].std() - sl[..., 0].std()),
        "identity_rgb_rmse": identity_rmse,
        "affine_rgb_rmse": affine_rmse,
        "affine_explained_fraction": float(
            np.clip(1 - affine_rmse / max(identity_rmse, 1e-6), 0, 1)
        ),
    }
    h, w = delta_e.shape
    yy, xx = np.mgrid[:h, :w]
    xn, yn = (xx + 0.5) / w, (yy + 0.5) / h
    masks = {
        "center": ((xn - 0.5) ** 2 + (yn - 0.5) ** 2 <= 0.31**2),
        "upper": yn < 0.33,
        "lower": yn > 0.67,
        "periphery": ((xn - 0.5) ** 2 + (yn - 0.5) ** 2 >= 0.42**2),
    }
    total = float(delta_e.sum()) + 1e-8
    densities, energy = {}, {}
    for name, mask in masks.items():
        energy[name] = float(delta_e[mask].sum() / total)
        densities[name] = energy[name] / max(float(mask.mean()), 1e-8)
    ordered = sorted(densities.items(), key=lambda x: x[1], reverse=True)
    grid = []
    for gy in range(4):
        for gx in range(4):
            patch = delta_e[
                gy * h // 4 : (gy + 1) * h // 4, gx * w // 4 : (gx + 1) * w // 4
            ]
            grid.append(float(patch.sum()))
    probability = np.asarray(grid) / (sum(grid) + 1e-8)
    entropy = float(
        -(probability * np.log(probability + 1e-8)).sum() / math.log(len(probability))
    )
    spatial = {
        "grid_entropy": entropy,
        "top_region": ordered[0][0],
        "top_region_enrichment": ordered[0][1],
        "region_margin": ordered[0][1] - ordered[1][1],
        **{f"{name}_energy_fraction": value for name, value in energy.items()},
        "semantic_mask_available": 0.0,
    }
    return continuous, spatial


def spatial_token(value: dict) -> str:
    if value["grid_entropy"] >= 0.985 and value["top_region_enrichment"] < 1.35:
        return "<SPATIAL_GLOBAL>"
    if value["region_margin"] < 0.12:
        return "<SPATIAL_MIXED>"
    return f"<SPATIAL_{value['top_region'].upper()}>"
