# VibeGrading

**Learning the Craft of Emotional Photographic Grading Inspired by the Aesthetic Triad**

Bingjie Fan and Jing Zhang<sup>*</sup><br>
East China University of Science and Technology<br>
<sup>*</sup> Corresponding author

[Inference](#inference) · [EmoGrade](datasets/README.md) · [Dataset construction](datasets/README.md#dataset-construction) · [Evaluation](evaluation/README.md)

VibeGrading translates an emotional request into a seven-field grading plan, then applies spatially varying color and illumination adjustments to the source photograph.

## Project layout

Run all commands from the directory containing `infer.py`.

| Path | Purpose |
| --- | --- |
| [infer.py](infer.py) | Grade one photograph from an emotional request. |
| [inference/](inference/) | Predict the grading plan and render the result. |
| [datasets/](datasets/README.md) | View the EmoGrade fields and build a dataset from your own images. |
| [evaluation/](evaluation/README.md) | Evaluate graded images with the nine paper metrics. |

## Model downloads

| Component | Download | How VibeGrading uses it |
| --- | --- | --- |
| Qwen3-VL-8B-Instruct | [All model files](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/main) | Required base model for predicting the seven-field plan from a photograph and a request. |
| VibeGrading planner and renderer | `VibeGrading-weights.zip` (separate archive) | Includes the trained DoRA adapter, processor, tokenizer, and `renderer.pt` with the color and lighting modules. |
| AdaInt / AiLUT FiveK sRGB | [Original checkpoint](https://raw.githubusercontent.com/ImCharlesY/AdaInt/5678851339dff90becb09c3dec41e7214207ccbc/pretrained/AiLUT-FiveK-sRGB.pth) · [Upstream repository](https://github.com/ImCharlesY/AdaInt) | The renderer already contains the derived LUT prototypes. The original checkpoint is optional for inference. |
| EmotionCLIP-V2 | [Original checkpoint](https://huggingface.co/jiangchengchengNLP/EmotionCLIP-V2/resolve/main/EmotionCLIP-V2.pth) · [Model files](https://huggingface.co/jiangchengchengNLP/EmotionCLIP-V2/tree/main) | Frozen scorer used for emotion supervision and evaluation. The inference pipeline runs without it. |

Download Qwen with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli), then verify the four weight files against the hashes of the model used for this release.

```bash
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir pretrained/Qwen3-VL-8B-Instruct
(cd pretrained/Qwen3-VL-8B-Instruct && sha256sum -c ../../inference/QWEN_SHA256SUMS)
```

For manual downloads, keep the [configuration](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/resolve/main/config.json), [weight index](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/resolve/main/model.safetensors.index.json), [generation settings](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/resolve/main/generation_config.json), and all four shards together. [Shard 1](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/resolve/main/model-00001-of-00004.safetensors) · [Shard 2](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/resolve/main/model-00002-of-00004.safetensors) · [Shard 3](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/resolve/main/model-00003-of-00004.safetensors) · [Shard 4](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/resolve/main/model-00004-of-00004.safetensors).

## Inference

Use Python 3.10 or later. The reference inference path uses Linux, an NVIDIA GPU with BF16 support, and NF4 quantization for the planner. Install a matching PyTorch and torchvision build for your CUDA runtime, then install the remaining dependencies.

```bash
python -m pip install -r requirements.txt
```

Set `--base-model` to the Qwen directory containing `config.json` and the four weight shards.

Extract the separately supplied `VibeGrading-weights.zip` at the repository root. The archive includes the trained planner adapter, its processor and tokenizer, and the integrated color and lighting renderer. The layout should be:

```text
infer.py
weights/
  planner/
    adapter_config.json
    adapter_model.safetensors
    tokenizer.json
    ...
  renderer.pt
  SHA256SUMS
```

To verify the files and render your own photograph, run these commands from the project root:

```bash
sha256sum -c weights/SHA256SUMS
python infer.py --source photo.jpg \
  --prompt "Quiet, reverent stillness beneath the deep night sky" \
  --base-model pretrained/Qwen3-VL-8B-Instruct \
  --output outputs/graded.png
```

The default planner constrains decoding to the seven-field vocabulary. Generated plans can differ from the archived research outputs.

The command writes the photograph and the seven-field plan to `outputs/graded.png` and `outputs/graded.json`. Choose fresh output paths for each run. The model loads the base weights and adapter from local directories. Inference runs locally without an image-generation API.

### Run the stages separately

```bash
python -m inference.predict_plan --source photo.jpg --prompt "A quiet evening" \
  --base-model pretrained/Qwen3-VL-8B-Instruct --output plan.json
python -m inference.e2_executor.infer_lighting --source photo.jpg --plan plan.json \
  --device cpu --output outputs/from_plan.png
```

The renderer accepts a plain plan or a prior result JSON and runs on CPU or CUDA. It requires PyTorch, NumPy, Pillow, and `weights/renderer.pt`. The optional `--strength` and `--region` flags control local illumination. The first accepts a value from 0 to 1, and the second accepts a grayscale mask matching the source dimensions.

## EmoGrade

[EmoGrade](datasets/README.md) contains **9,835** source–request–target examples, with IDs from `00000` through `09834`. The [construction workflow](datasets/README.md#dataset-construction) uses GPT Image 2 to generate candidate edits from your own photographs and exports reviewed pairs with grading labels.

## Evaluation

The [evaluation code](evaluation/README.md) implements EmoKL, EmoJS, SG-adapt, ΔE₀₀, SSIM, LPIPS, DISTS, GMSD, and the LAION aesthetic score.
