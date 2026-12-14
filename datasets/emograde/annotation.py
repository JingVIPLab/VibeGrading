"""Apply the released train-fitted grading codebook to a new, accepted image pair."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .color_shift import extract_pair_signature
from .discrete7_spatial import build_output_blocks
from .spatial_delta import analyze_spatial_delta

RESOURCES = Path(__file__).resolve().parents[1] / "resources"


class Annotator:
    def __init__(self):
        self.emotions = json.loads((RESOURCES / "emotions.json").read_text())
        with np.load(RESOURCES / "direction.npz", allow_pickle=False) as fit:
            self.fit = dict(fit)

    def measure(self, source, target, emotion, description):
        def rgb(image):
            return (
                np.asarray(
                    image.resize((96, 96), Image.Resampling.BOX), dtype=np.float32
                )
                / 255.0
            )

        x, y = rgb(source), rgb(target)
        signature = extract_pair_signature(x, y)
        fit = self.fit
        if tuple(fit["names"]) != signature.shift_names:
            raise ValueError(
                "Descriptor order differs from the frozen direction codebook"
            )
        keep = fit["keep"]
        feature = (signature.shift[keep] - fit["mean"][keep]) / fit["scale"][keep]
        distances = np.sum((fit["centroids"] - feature * fit["weights"]) ** 2, axis=1)
        d = {k: float(v) for k, v in signature.diagnostics.items()}
        if not description.strip():
            raise ValueError("A non-empty emotional description is required")
        spatial = analyze_spatial_delta(x, y, max_shift=2)
        return {
            "target_blocks": build_output_blocks(
                self.emotions[emotion], int(distances.argmin()), d, spatial.token
            ),
            "strength_delta_e76": d["delta_e_mean"],
            "continuous_diagnostics": d,
            "spatial_diagnostics": spatial.diagnostics,
        }
