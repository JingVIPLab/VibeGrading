#!/usr/bin/env python3
"""Build a new image-pair dataset with the official OpenAI API.

Examples (set OPENAI_API_KEY in the environment):
  python datasets/build_emograde.py build --sources photos --work-dir run --output new/EmoGrade
  python datasets/build_emograde.py generate --manifest requests.jsonl --image-root photos --work-dir run
  python datasets/build_emograde.py export --work-dir run --output new/EmoGrade --decisions reviewed.csv

Each manifest row needs source_image. Optional fields: target_emotion, user_input, split.
With neither a request nor an emotion, two scene-compatible requests are generated per photo.
After generate, copy review.csv and fill its decision column with accept or reject to curate an export.
"""

import argparse
import json
from pathlib import Path

from emograde.annotation import RESOURCES
from emograde.api import DEFAULT_VISION_MODEL
from emograde.export import export
from emograde.workflow import generate


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "generate", "export"):
        cmd = commands.add_parser(
            name,
            help={
                "build": "generate and export",
                "generate": "generate, measure and review",
                "export": "export completed tasks without API calls",
            }[name],
        )
        cmd.add_argument(
            "--work-dir",
            type=Path,
            required=True,
            help="Persistent generation and review cache",
        )
        if name != "export":
            sources = cmd.add_mutually_exclusive_group(required=True)
            sources.add_argument(
                "--manifest",
                type=Path,
                help="JSONL requests, or an existing EmoGrade split manifest",
            )
            sources.add_argument(
                "--sources", type=Path, help="Directory of source photographs"
            )
            cmd.add_argument(
                "--image-root",
                type=Path,
                help="Root for relative manifest paths (default: manifest directory)",
            )
            cmd.add_argument(
                "--knowledge",
                type=Path,
                default=RESOURCES / "knowledge.jsonl",
                help="Knowledge cards JSONL",
            )
            cmd.add_argument(
                "--quality", choices=("low", "medium", "high"), default="medium"
            )
            cmd.add_argument(
                "--vision-model",
                default=DEFAULT_VISION_MODEL,
                help="OpenAI model for scene analysis, planning and review",
            )
        if name != "generate":
            cmd.add_argument(
                "--output", type=Path, required=True, help="New dataset directory"
            )
            cmd.add_argument(
                "--decisions",
                type=Path,
                help="Completed manual review CSV; overrides automatic decisions",
            )
    args = parser.parse_args(argv)
    if args.command != "export":
        if args.image_root and not args.manifest:
            parser.error("--image-root applies only to --manifest")
        generate(args)
    if args.command != "generate":
        print(
            json.dumps(
                export(args.work_dir, args.output, args.decisions), ensure_ascii=False
            )
        )


if __name__ == "__main__":
    main()
