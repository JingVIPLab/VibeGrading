"""Evaluate VibeGrading predictions against paired target photographs."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from .metrics import (
    METRICS,
    PIXEL_METRICS,
    is_aligned,
    pixel_scores,
    read_rgb,
    summarize,
)


def load_jobs(manifest, root, predictions, needs_alignment):
    jobs = []
    ids = set()
    with manifest.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["id"]
            if (
                not isinstance(key, str)
                or not key
                or Path(key).name != key
                or key in ids
                or key in {".", ".."}
            ):
                raise ValueError(f"Invalid or duplicate id: {key!r}")
            ids.add(key)
            output = predictions / (key + ".png")
            target = root / row["target_image"]
            aligned = row.get("aligned")
            if aligned is not None and not isinstance(aligned, bool):
                raise ValueError("Use JSON booleans for aligned")
            source = None
            if needs_alignment and aligned is None:
                source = root / row["source_image"]
            for path in (output, target, source):
                if path is not None and not path.is_file():
                    raise FileNotFoundError(path)
            jobs.append((key, output, target, source, aligned))
    if not jobs:
        raise ValueError("Empty evaluation manifest")
    return jobs


def evaluate(args):
    metrics = METRICS if args.metrics == ["all"] else tuple(dict.fromkeys(args.metrics))
    if "all" in metrics:
        raise ValueError("Use --metrics all alone")
    root = args.root or args.manifest.parent
    jobs = load_jobs(args.manifest, root, args.predictions, "DeltaE00" in metrics)
    models = None
    if set(metrics) - PIXEL_METRICS:
        from .learned import Networks

        models = Networks(metrics, args.weights, args.device, args.emotion_module)
    rows = []
    for start in range(0, len(jobs), args.batch_size):
        batch = jobs[start : start + args.batch_size]
        paths = [j[1] for j in batch]
        predictions = [read_rgb(p) for p in paths]
        targets = [read_rgb(j[2]) for j in batch]
        values = models.score(predictions, targets, paths) if models else {}
        for i, (key, _, _, source, aligned) in enumerate(batch):
            if source is not None:
                aligned = is_aligned(read_rgb(source), targets[i])
            row = {"id": key, "aligned": aligned}
            row.update(pixel_scores(predictions[i], targets[i], aligned, metrics))
            row.update({name: column[i] for name, column in values.items()})
            rows.append(row)
    return {**summarize(rows, metrics), "per_sample": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="JSONL with id and target_image, plus source_image or aligned for DeltaE00",
    )
    parser.add_argument(
        "--root",
        type=Path,
        help="Base for source and target paths (default: manifest directory)",
    )
    parser.add_argument(
        "--predictions", type=Path, required=True, help="Directory of <id>.png outputs"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New JSON file with means, counts and per-image values",
    )
    parser.add_argument(
        "--metrics", nargs="+", choices=["all", *METRICS], default=["all"]
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--weights", type=Path, default=Path("metric_weights"))
    parser.add_argument(
        "--emotion-module",
        default="EmotionCLIP_V2.EmotionCLIP",
        help="Installed Python module exposing model and tokenizer",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if args.output.exists():
        parser.error("Choose a new output file")
    report = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as folder:
        temp = Path(folder) / "metrics.json"
        temp.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.link(temp, args.output)
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
