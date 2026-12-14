from __future__ import annotations

from dataclasses import dataclass

import numpy as np

L_BINS = np.asarray((0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0, 101.0))
C_BINS = np.asarray((0.0, 8.0, 16.0, 24.0, 34.0, 48.0, 68.0, 96.0, 180.0))
HUE_BINS = np.linspace(-np.pi, np.pi, 13)


@dataclass(frozen=True)
class PairSignature:
    shift: np.ndarray
    shift_names: tuple[str, ...]
    target: np.ndarray
    target_names: tuple[str, ...]
    diagnostics: dict[str, float]


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert an sRGB array in [0, 1] to CIE Lab using a D65 white point."""

    values = np.asarray(rgb, dtype=np.float32)
    linear = np.where(
        values <= 0.04045,
        values / 12.92,
        ((values + 0.055) / 1.055) ** 2.4,
    )
    matrix = np.asarray(
        (
            (0.4124564, 0.3575761, 0.1804375),
            (0.2126729, 0.7151522, 0.0721750),
            (0.0193339, 0.1191920, 0.9503041),
        ),
        dtype=np.float32,
    )
    xyz = linear @ matrix.T
    xyz = xyz / np.asarray((0.95047, 1.0, 1.08883), dtype=np.float32)
    epsilon = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    transformed = np.where(
        xyz > epsilon,
        np.cbrt(xyz),
        (kappa * xyz + 16.0) / 116.0,
    )
    lightness = 116.0 * transformed[..., 1] - 16.0
    a_axis = 500.0 * (transformed[..., 0] - transformed[..., 1])
    b_axis = 200.0 * (transformed[..., 1] - transformed[..., 2])
    return np.stack((lightness, a_axis, b_axis), axis=-1).astype(np.float32)


def _normalized_histogram(
    values: np.ndarray, bins: np.ndarray, weights=None
) -> np.ndarray:
    histogram = np.histogram(values, bins=bins, weights=weights)[0].astype(np.float32)
    return histogram / max(float(histogram.sum()), 1.0e-8)


def distribution_features(rgb: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    lab = srgb_to_lab(rgb).reshape(-1, 3)
    lightness, a_axis, b_axis = lab.T
    chroma = np.hypot(a_axis, b_axis)
    hue = np.arctan2(b_axis, a_axis)

    values: list[float] = []
    names: list[str] = []
    for label, channel in (
        ("L", lightness),
        ("a", a_axis),
        ("b", b_axis),
        ("C", chroma),
    ):
        values.extend((float(channel.mean()), float(channel.std())))
        names.extend((f"{label}_mean", f"{label}_std"))
    for quantile, value in zip((10, 50, 90), np.percentile(lightness, (10, 50, 90))):
        values.append(float(value))
        names.append(f"L_q{quantile}")
    for quantile, value in zip((25, 50, 75), np.percentile(chroma, (25, 50, 75))):
        values.append(float(value))
        names.append(f"C_q{quantile}")

    l_hist = _normalized_histogram(lightness, L_BINS)
    c_hist = _normalized_histogram(chroma, C_BINS)
    hue_hist = _normalized_histogram(hue, HUE_BINS, weights=np.clip(chroma, 0.0, 60.0))
    for prefix, histogram in (
        ("L_hist", l_hist),
        ("C_hist", c_hist),
        ("hue_hist", hue_hist),
    ):
        values.extend(float(item) for item in histogram)
        names.extend(f"{prefix}_{index:02d}" for index in range(len(histogram)))
    return np.asarray(values, dtype=np.float32), tuple(names)


def _tone_delta_features(
    source_lab: np.ndarray, target_lab: np.ndarray
) -> tuple[list[float], list[str]]:
    source_flat = source_lab.reshape(-1, 3)
    target_flat = target_lab.reshape(-1, 3)
    source_chroma = np.hypot(source_flat[:, 1], source_flat[:, 2])
    target_chroma = np.hypot(target_flat[:, 1], target_flat[:, 2])
    delta = np.column_stack((target_flat - source_flat, target_chroma - source_chroma))
    masks = {
        "shadow": source_flat[:, 0] < 33.0,
        "midtone": (source_flat[:, 0] >= 33.0) & (source_flat[:, 0] < 67.0),
        "highlight": source_flat[:, 0] >= 67.0,
    }
    values: list[float] = []
    names: list[str] = []
    for tone, mask in masks.items():
        selected = delta[mask] if np.any(mask) else delta
        values.extend(float(item) for item in selected.mean(axis=0))
        names.extend(f"{tone}_delta_{axis}" for axis in ("L", "a", "b", "C"))
        values.append(float(mask.mean()))
        names.append(f"{tone}_source_fraction")
    return values, names


def _affine_diagnostics(
    source_rgb: np.ndarray, target_rgb: np.ndarray
) -> tuple[np.ndarray, dict[str, float]]:
    source = source_rgb.reshape(-1, 3).astype(np.float64)
    target = target_rgb.reshape(-1, 3).astype(np.float64)
    design = np.column_stack((source, np.ones(len(source))))
    coefficients, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    predicted = np.clip(design @ coefficients, 0.0, 1.0)
    identity_mse = float(np.mean((target - source) ** 2))
    affine_mse = float(np.mean((target - predicted) ** 2))
    explained = 1.0 - affine_mse / max(identity_mse, 1.0e-12)
    identity = np.vstack((np.eye(3), np.zeros((1, 3))))
    coefficient_delta = (coefficients - identity).reshape(-1).astype(np.float32)
    return coefficient_delta, {
        "identity_rgb_rmse": float(np.sqrt(identity_mse)),
        "affine_rgb_rmse": float(np.sqrt(affine_mse)),
        "affine_explained_fraction": float(explained),
    }


def extract_pair_signature(
    source_rgb: np.ndarray, target_rgb: np.ndarray
) -> PairSignature:
    source = np.asarray(source_rgb, dtype=np.float32)
    target = np.asarray(target_rgb, dtype=np.float32)
    if source.shape != target.shape or source.ndim != 3 or source.shape[-1] != 3:
        raise ValueError("source and target must have the same HxWx3 shape")

    source_lab = srgb_to_lab(source)
    target_lab = srgb_to_lab(target)
    source_flat = source_lab.reshape(-1, 3)
    target_flat = target_lab.reshape(-1, 3)
    source_chroma = np.hypot(source_flat[:, 1], source_flat[:, 2])
    target_chroma = np.hypot(target_flat[:, 1], target_flat[:, 2])
    delta = np.column_stack((target_flat - source_flat, target_chroma - source_chroma))

    shift_values: list[float] = []
    shift_names: list[str] = []
    for axis, values in zip(("L", "a", "b", "C"), delta.T):
        for statistic, value in (
            ("mean", values.mean()),
            ("median", np.median(values)),
            ("q10", np.percentile(values, 10)),
            ("q90", np.percentile(values, 90)),
        ):
            shift_values.append(float(value))
            shift_names.append(f"delta_{axis}_{statistic}")
    tone_values, tone_names = _tone_delta_features(source_lab, target_lab)
    shift_values.extend(tone_values)
    shift_names.extend(tone_names)
    shift_values.append(float(target_flat[:, 0].std() - source_flat[:, 0].std()))
    shift_names.append("delta_L_contrast")

    source_distribution, distribution_names = distribution_features(source)
    target_distribution, target_names = distribution_features(target)
    histogram_start = 14
    histogram_delta = (
        target_distribution[histogram_start:] - source_distribution[histogram_start:]
    )
    shift_values.extend(float(item) for item in histogram_delta)
    shift_names.extend(f"delta_{name}" for name in distribution_names[histogram_start:])

    affine_delta, affine_metrics = _affine_diagnostics(source, target)
    shift_values.extend(float(item) for item in affine_delta)
    shift_names.extend(
        f"affine_delta_{row}_{channel}"
        for row in ("r", "g", "b", "bias")
        for channel in ("r", "g", "b")
    )

    delta_e = np.linalg.norm(target_flat - source_flat, axis=1)
    diagnostics = {
        "delta_e_mean": float(delta_e.mean()),
        "delta_e_median": float(np.median(delta_e)),
        "delta_e_p90": float(np.percentile(delta_e, 90)),
        "delta_L_mean": float(delta[:, 0].mean()),
        "delta_a_mean": float(delta[:, 1].mean()),
        "delta_b_mean": float(delta[:, 2].mean()),
        "delta_C_mean": float(delta[:, 3].mean()),
        "delta_L_contrast": float(target_flat[:, 0].std() - source_flat[:, 0].std()),
        **affine_metrics,
    }
    return PairSignature(
        shift=np.asarray(shift_values, dtype=np.float32),
        shift_names=tuple(shift_names),
        target=target_distribution,
        target_names=target_names,
        diagnostics=diagnostics,
    )


__all__ = [
    "PairSignature",
    "distribution_features",
    "extract_pair_signature",
    "srgb_to_lab",
]
