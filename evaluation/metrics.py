"""Target-referenced metrics and aggregation for photographic grading."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, sobel
from scipy.special import log_softmax
from skimage.color import deltaE_ciede2000, rgb2gray, rgb2lab
from skimage.metrics import structural_similarity
from skimage.registration import phase_cross_correlation

METRICS = (
    "EmoKL",
    "EmoJS",
    "SG-adapt",
    "DeltaE00",
    "SSIM",
    "LPIPS",
    "DISTS",
    "GMSD",
    "LAION",
)
PIXEL_METRICS = {"SSIM", "DeltaE00"}


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        rgb = image.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)
        return np.asarray(rgb, dtype=np.float32) / 255.0


def is_aligned(source: np.ndarray, target: np.ndarray) -> bool:
    """Determine eligibility from the source and target before scoring predictions."""

    def edges(image):
        gray = gaussian_filter(rgb2gray(image), 0.5)
        return np.hypot(sobel(gray, axis=0), sobel(gray, axis=1)).astype(np.float64)

    a, b = edges(source), edges(target)
    if a.std() <= 1e-12 or b.std() <= 1e-12:
        return False
    correlation = np.corrcoef(a.ravel(), b.ravel())[0, 1]
    if correlation < 0.90:
        return False
    shift, _, _ = phase_cross_correlation(
        a - a.mean(), b - b.mean(), upsample_factor=1, normalization=None
    )
    return bool(np.max(np.abs(shift)) <= 1)


def emotion_divergence(target_logits, output_logits):
    """Compute KL(target || output) and Jensen–Shannon divergence in nats."""
    target_logits = np.asarray(target_logits, dtype=np.float64)
    output_logits = np.asarray(output_logits, dtype=np.float64)
    if (
        target_logits.shape != output_logits.shape
        or target_logits.ndim < 1
        or target_logits.shape[-1] != 9
    ):
        raise ValueError("Expected matching logits with nine classes")
    if not np.isfinite(target_logits).all() or not np.isfinite(output_logits).all():
        raise ValueError("Non-finite emotion logits")
    log_t = log_softmax(target_logits, axis=-1)
    log_p = log_softmax(output_logits, axis=-1)
    t, p = np.exp(log_t), np.exp(log_p)
    log_m = np.logaddexp(log_t, log_p) - np.log(2.0)
    kl = (t * (log_t - log_p)).sum(axis=-1)
    js = 0.5 * ((t * (log_t - log_m)).sum(axis=-1) + (p * (log_p - log_m)).sum(axis=-1))
    return {"EmoKL": kl, "EmoJS": js}


def pixel_scores(prediction, target, aligned, metrics):
    result = {}
    if "SSIM" in metrics:
        result["SSIM"] = float(
            structural_similarity(
                prediction,
                target,
                data_range=1.0,
                channel_axis=-1,
                gaussian_weights=True,
                sigma=1.5,
                use_sample_covariance=False,
            )
        )
    if "DeltaE00" in metrics:
        result["DeltaE00"] = (
            float(deltaE_ciede2000(rgb2lab(prediction), rgb2lab(target)).mean())
            if aligned
            else None
        )
    return result


def summarize(rows, metrics):
    if not rows:
        raise ValueError("No predictions to score")
    values, counts = {}, {}
    for name in metrics:
        scores = [r[name] for r in rows if name != "DeltaE00" or r["aligned"]]
        if any(value is None or not np.isfinite(value) for value in scores):
            raise ValueError(f"Missing or non-finite score for {name}")
        counts[name] = len(scores)
        values[name] = float(np.mean(scores, dtype=np.float64)) if scores else None
    return {"samples": len(rows), "counts": counts, "metrics": values}
