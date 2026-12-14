#!/usr/bin/env python3
"""Measure existing expert pairs against the frozen EmoGrade grading codebook.

python datasets/annotate_experts.py --dataset FiveK --expert C --root FiveK \
  --train-list FiveK/train.txt --test-list FiveK/test.txt --output new/expert_annotations

For PPR10K, use --dataset PPR10K and one of --expert A, B or C.
Each split list contains one original sample ID per line, without a file extension.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from emograde.expert_measurements import diagnostics, load, scalar_token, spatial_token

FIT = Path(__file__).resolve().parent / "resources/expert-centers.json"


def fields(continuous, spatial, fit):
    values = np.asarray([continuous[key] for key in fit["features"]])
    vector = (values - fit["mean"]) / fit["scale"]
    ranks = sorted(
        (float(np.linalg.norm(vector - center)), key)
        for key, center in fit["centers"].items()
    )
    labels = {
        "grade_direction": ranks[0][1],
        "strength": scalar_token(
            continuous["delta_e_mean"],
            14.951,
            20.569,
            ("<STRENGTH_WEAK>", "<STRENGTH_MID>", "<STRENGTH_STRONG>"),
        ),
        "brightness": scalar_token(
            continuous["delta_L_mean"],
            -3,
            3,
            ("<BRIGHTNESS_DOWN>", "<BRIGHTNESS_STABLE>", "<BRIGHTNESS_UP>"),
        ),
        "contrast": scalar_token(
            continuous["delta_L_contrast"],
            -2,
            2,
            ("<CONTRAST_DOWN>", "<CONTRAST_STABLE>", "<CONTRAST_UP>"),
        ),
        "chroma": scalar_token(
            continuous["delta_C_mean"],
            -3,
            3,
            ("<CHROMA_DOWN>", "<CHROMA_STABLE>", "<CHROMA_UP>"),
        ),
        "spatial": spatial_token(spatial),
    }
    return labels, ranks[1][0] - ranks[0][0]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", required=True, choices=["FiveK", "PPR10K"])
    parser.add_argument("--expert", required=True, choices=["A", "B", "C"])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--train-list", required=True, type=Path)
    parser.add_argument("--test-list", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.dataset == "FiveK":
        if args.expert != "C":
            parser.error("The released FiveK annotation configuration uses expert C")
        collection, name = "MIT-Adobe-FiveK", "MIT_Adobe_FiveK"
        source_dir, target_dir, extension = (
            Path("input/JPG/480p"),
            Path("expertC/JPG/480p"),
            ".jpg",
        )
    else:
        collection = name = "PPR10K"
        source_dir, target_dir, extension = (
            Path("source"),
            Path("target_" + args.expert.lower()),
            ".tif",
        )
    dest = args.output / collection / ("expert_" + args.expert)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=dest.parent))
    fit = json.loads(FIT.read_text())
    ids = set()
    try:
        for split, listing in [("train", args.train_list), ("test", args.test_list)]:
            with (
                listing.open(encoding="utf-8") as src,
                (stage / (split + ".jsonl")).open("w", encoding="utf-8") as sink,
            ):
                for line in src:
                    key = line.strip()
                    if not key:
                        continue
                    if Path(key).name != key or key in {".", ".."} or key in ids:
                        raise ValueError(f"Invalid or duplicated sample ID: {key}")
                    ids.add(key)
                    source = source_dir / (key + extension)
                    target = target_dir / (key + extension)
                    continuous, spatial = diagnostics(
                        load(args.root / source, 256), load(args.root / target, 256)
                    )
                    blocks, margin = fields(continuous, spatial, fit)
                    row = {
                        "id": f"{name}__expert_{args.expert.lower()}__{key}",
                        "source_id": key,
                        "split": split,
                        "source_image": source.as_posix(),
                        "target_image": target.as_posix(),
                        "source_dataset": name,
                        "expert": args.expert,
                        "emotion_text": None,
                        "emotion_group": None,
                        "base_blocks": blocks,
                        "target_blocks": {"emotion_group": None, **blocks},
                        "continuous_diagnostics": continuous,
                        "spatial_diagnostics": spatial,
                        "strength_delta_e76": continuous["delta_e_mean"],
                        "grade_centroid_margin": margin,
                        "planner_eligible": False,
                        "executor_pretrain_eligible": True,
                        "label_source": "actual_pair_measurement",
                    }
                    sink.write(
                        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
                    )
        if not ids:
            raise ValueError("Both split lists are empty")
        stage.rename(dest)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(f"{len(ids)} pairs written to {dest}")


if __name__ == "__main__":
    main()
