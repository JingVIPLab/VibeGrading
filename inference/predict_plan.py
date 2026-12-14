"""Generate a VibeGrading plan with the Qwen3-VL adapter."""

import argparse
import json
import os
from pathlib import Path

import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_DIR = ROOT / "datasets/resources/schema"
SCHEMA = json.loads((SCHEMA_DIR / "discrete7_spatial_schema.json").read_text())
SPECIAL = json.loads((SCHEMA_DIR / "special_tokens.json").read_text())


def parse_plan(response: str) -> dict[str, str]:
    result = {}
    cursor = 0
    for field in SPECIAL["ordered_dimensions"]:
        markers = SPECIAL["markers"][field]
        start, end = markers["start"], markers["end"]
        if response.count(start) != 1 or response.count(end) != 1:
            raise ValueError(f"Missing or duplicated markers for {field}")
        begin = response.index(start, cursor) + len(start)
        finish = response.index(end, begin)
        token = response[begin:finish].strip()
        if token not in SCHEMA["field_contract"][field]["enum"]:
            raise ValueError(f"Invalid {field} token: {token!r}")
        result[field] = token
        cursor = finish + len(end)
    return result


def constrained_plan(tokenizer, input_length):
    """Restrict the seven categorical outputs to the published token vocabulary."""
    slots = []
    for index, field in enumerate(SCHEMA["ordered_output_dimensions"]):
        if index:
            for token in tokenizer.encode("\n", add_special_tokens=False):
                slots.append([token])
        markers = SPECIAL["markers"][field]
        slots.append([tokenizer.convert_tokens_to_ids(markers["start"])])
        slots.append(
            tokenizer.convert_tokens_to_ids(SCHEMA["field_contract"][field]["enum"])
        )
        slots.append([tokenizer.convert_tokens_to_ids(markers["end"])])
    slots.append([tokenizer.eos_token_id])

    def allowed_tokens(batch_index, sequence):
        offset = sequence.shape[-1] - input_length
        return slots[min(offset, len(slots) - 1)]

    return allowed_tokens


def predict(
    source: Path,
    prompt: str,
    base_model: Path,
    adapter: Path,
    device: str = "cuda",
    precision: str = "nf4",
) -> dict[str, str]:
    from peft import PeftModel
    from qwen_vl_utils import process_vision_info
    from transformers import (
        AutoProcessor,
        BitsAndBytesConfig,
        Qwen3VLForConditionalGeneration,
    )

    if not prompt.strip():
        raise ValueError("Please supply a non-empty grading request")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Use --device cpu --precision bf16 for CPU inference."
        )
    if precision == "nf4" and device != "cuda":
        raise ValueError("Use CUDA for NF4 or choose --precision bf16 for CPU")
    for path in (
        base_model / "config.json",
        adapter / "adapter_config.json",
        adapter / "adapter_model.safetensors",
        adapter / "preprocessor_config.json",
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Missing model file: {path}")
    with Image.open(source) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    processor = AutoProcessor.from_pretrained(
        str(adapter), local_files_only=True, min_pixels=50176, max_pixels=100352
    )
    tokenizer = processor.tokenizer
    token_ids = tokenizer.convert_tokens_to_ids(SPECIAL["additional_special_tokens"])
    token_sets = json.loads((adapter / "adapter_config.json").read_text())[
        "trainable_token_indices"
    ]
    if not token_sets or any(indices != token_ids for indices in token_sets.values()):
        raise ValueError("Adapter and tokenizer use different grading tokens")
    quantization = None
    if precision == "nf4":
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        str(base_model),
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": device},
        quantization_config=quantization,
        attn_implementation="sdpa",
    )
    base.resize_token_embeddings(len(tokenizer))
    model = PeftModel.from_pretrained(
        base, str(adapter), is_trainable=False, local_files_only=True
    ).eval()
    for config in (model.config, model.generation_config):
        config.pad_token_id = tokenizer.pad_token_id
        config.eos_token_id = tokenizer.eos_token_id
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": rgb},
                {"type": "text", "text": prompt},
            ],
        },
    ]
    local_context = os.getenv("VIBEGRADING_CONTEXT_FILE")
    if local_context:
        context = Path(local_context).expanduser().read_text(encoding="utf-8").strip()
        if not context:
            raise ValueError("Empty context file")
        conversation.insert(
            0, {"role": "system", "content": [{"type": "text", "text": context}]}
        )
    text = processor.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=True
    )
    images, _ = process_vision_info(conversation)
    inputs = processor(
        text=[text], images=images, padding=True, return_tensors="pt"
    ).to(device)
    generation_options = {}
    if not local_context:
        generation_options["prefix_allowed_tokens_fn"] = constrained_plan(
            tokenizer, inputs.input_ids.shape[1]
        )
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            **generation_options,
        )
    response = processor.batch_decode(
        generated[:, inputs.input_ids.shape[1] :],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )[0]
    return parse_plan(response)


def add_planner_args(parser):
    parser.add_argument(
        "--base-model",
        type=Path,
        required=True,
        help="Local Qwen3-VL-8B-Instruct directory",
    )
    parser.add_argument("--adapter", type=Path, default=ROOT / "weights/planner")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--precision", choices=["nf4", "bf16"], default="nf4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_planner_args(parser)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    plan = predict(
        args.source,
        args.prompt,
        args.base_model,
        args.adapter,
        args.device,
        args.precision,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
