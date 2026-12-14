"""Grade a source photograph using an emotional request and the released weights."""

import argparse
import gc

import torch

from inference.e2_executor.infer_lighting import add_render_args, render, validate_output
from inference.predict_plan import add_planner_args, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_planner_args(parser)
    add_render_args(parser)
    parser.add_argument(
        "--prompt", required=True, help="Requested emotional atmosphere"
    )
    args = parser.parse_args()
    validate_output(args)
    plan = predict(
        args.source,
        args.prompt,
        args.base_model,
        args.adapter,
        args.device,
        args.precision,
    )
    # Release the planner before allocating full-resolution image tensors.
    gc.collect()
    if args.device == "cuda":
        torch.cuda.empty_cache()
    render(args, plan)


if __name__ == "__main__":
    main()
