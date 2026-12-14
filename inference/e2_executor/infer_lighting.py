"""Render a photograph at native resolution using a saved seven-field plan."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .with_lighting import E2WithLighting

ROOT = Path(__file__).resolve().parents[2]


def add_render_args(parser):
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New PNG or JPEG file"
    )
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "weights/renderer.pt")
    parser.add_argument(
        "--strength", type=float, default=1.0, help="Lighting strength from 0 to 1"
    )
    parser.add_argument(
        "--region",
        type=Path,
        help="Optional grayscale mask for local lighting, at source dimensions",
    )
    parser.add_argument("--tile-size", type=int, default=512)


def validate_output(args):
    if not 0 <= args.strength <= 1 or args.tile_size < 1:
        raise ValueError("Expected strength in [0,1] and a positive tile size")
    if args.output.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("Choose a .png, .jpg or .jpeg output")
    for path in (args.source, args.checkpoint, args.region):
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)
    for path in (args.output, args.output.with_suffix(".json")):
        if path.exists():
            raise FileExistsError(f"Choose a fresh output path: {path}")


def render(args, plan):
    model = E2WithLighting.load_checkpoint(args.checkpoint, args.device)
    with Image.open(args.source) as original:
        icc = original.info.get("icc_profile")
        image = ImageOps.exif_transpose(original).convert("RGB")

    def tensor(im):
        pixels = np.array(im, dtype=np.float32) / 255
        return (
            torch.from_numpy(pixels).permute(2, 0, 1)[None].contiguous().to(args.device)
        )

    source = tensor(image)
    proxy = tensor(image.resize((model.analysis_size,) * 2, Image.Resampling.BICUBIC))
    region = None
    if args.region:
        with Image.open(args.region) as mask:
            mask = ImageOps.exif_transpose(mask).convert("L")
            if mask.size != image.size:
                raise ValueError("Mask and source dimensions must match")
            region = torch.from_numpy(np.array(mask, dtype=np.float32) / 255)[
                None, None
            ].to(args.device)
    result = model(
        source,
        proxy,
        plan,
        strength=args.strength,
        region=region,
        tile_size=args.tile_size,
    )
    if result.shape != source.shape or not torch.isfinite(result).all():
        raise ValueError("Invalid renderer output")
    pixels = (
        (result[0].cpu().permute(1, 2, 0).clamp(0, 1).numpy() * 255)
        .round()
        .astype(np.uint8)
    )
    info = {
        "target_blocks": plan,
        "size": list(image.size),
        "lighting_mode": "continuous",
        "strength": args.strength,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        output = Path(tmp) / args.output.name
        Image.fromarray(pixels).save(output, **({"icc_profile": icc} if icc else {}))
        companion = output.with_suffix(".json")
        companion.write_text(
            json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        args.output.hardlink_to(output)
        try:
            args.output.with_suffix(".json").hardlink_to(companion)
        except BaseException:
            args.output.unlink()
            raise
    print(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_render_args(parser)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    validate_output(args)
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    render(args, plan.get("original_target_blocks", plan.get("target_blocks", plan)))


if __name__ == "__main__":
    main()
