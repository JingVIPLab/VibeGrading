<h1 align="center">VibeGrading: Learning the Craft of Emotional Photographic Grading Inspired by the Aesthetic Triad</h1>

<p align="center">
  <strong>Bingjie Fan</strong> and <strong>Jing Zhang</strong><sup>*</sup><br>
  East China University of Science and Technology<br>
  <sup>*</sup> Corresponding author
</p>

<p align="center">
  <a href="#method">Method</a> ·
  <a href="#visual-results">Visual results</a> ·
  <a href="#experiments">Experiments</a> ·
  <a href="#emograde">EmoGrade</a> ·
  <a href="#inference">Inference</a> ·
  <a href="evaluation/README.md">Evaluation</a>
</p>

**What does tranquility look like?** A warmer white balance brings out the gold in an autumn leaf. A cooler one emphasizes the blue of a glacial landscape. Both edits can convey tranquility. VibeGrading takes a photograph and a description of the desired mood, then adjusts color, tone and light while preserving the scene.

<p align="center">
  <a href="assets/fig1-context.webp"><img src="assets/fig1-context.webp" width="540" alt="Cool tones suggest tranquility in blossoms, melancholy in a harbor and fear at night. A leaf and a glacier call for opposite white balance adjustments to convey tranquility."></a>
</p>

**Figure 1.** Similar cool tones suggest tranquility in the blossoms, melancholy in the harbor and fear in the night scene. The bottom two rows show how opposite changes in white balance can both convey tranquility.

## Method

The aesthetic triad connects visual perception, emotion and knowledge. VibeGrading learns from photographic examples how a scene and a requested emotion jointly determine the grading strategy.

<p align="center">
  <a href="assets/fig3-method.webp"><img src="assets/fig3-method.webp" width="100%" alt="A vision-language planner predicts seven grading fields. The renderer uses them to blend color mappings across the image and refine local exposure."></a>
</p>

**Figure 3.** The planner interprets the request in the context of the photograph. The renderer applies the resulting plan to the original pixels.

1. **Affective prior inference.** A Qwen3-VL-8B-Instruct planner predicts seven fields covering emotion group, grading direction, strength, brightness, contrast, chroma and spatial pattern.
2. **Color Transform Routing (CTR).** The renderer builds four color lookup tables, including an identity mapping. A spatial router mixes their outputs at each pixel, so the renderer can treat a backlit face and the surrounding shadows differently.
3. **Chromatic Exposure Modulation (CEM).** The final stage refines local exposure and color balance at the source resolution.

## Visual results

<p align="center">
  <a href="assets/fig4-specialists.webp"><img src="assets/fig4-specialists.webp" width="100%" alt="Six rows compare the input and five specialist baselines with VibeGrading on portraits, a harbor, an architectural detail, flowers and a lion."></a>
</p>

**Figure 4.** Each row starts with the source photograph and ends with VibeGrading. In the first row, warmer light on the face conveys closeness while fine strands of hair remain visible. In the harbor scene, brighter water around the boat conveys quiet optimism.

These six illustrations use source images from the training split. CLVA, AIF and CLIPtone use weights fine-tuned on EmoGrade. AceTone and VeraRetouch use their released weights.


## Experiments

### Emotional agreement and image fidelity

VibeGrading reduced the divergence between the predicted and target emotion distributions (EmoKL) by **27.45%** relative to CLIPtone, the strongest baseline on this metric. Among all nine methods, VibeGrading achieved the highest SSIM and lowest LPIPS. AIF had a slightly lower color difference (ΔE₀₀ of 9.6377 versus 9.6548).

**Table I (excerpt).** We compare VibeGrading with the three baselines fine-tuned on paired EmoGrade examples. The paper reports a single run on **973 common test pairs**. Only the **274 aligned pairs** contribute to ΔE₀₀. Arrows indicate the preferred direction. Bold marks the best value among the four methods shown.

| Metric | AIF | CLVA | CLIPtone | VibeGrading |
| :--- | ---: | ---: | ---: | ---: |
| EmoKL ↓ | 3.1333 | 4.0797 | 2.1996 | **1.5957** |
| EmoJS ↓ | 0.2302 | 0.2847 | 0.1840 | **0.1535** |
| SG-adapt (×10³) ↓ | 0.3827 | 0.3992 | 0.4026 | **0.3204** |
| ΔE₀₀ ↓ | **9.6377** | 10.4854 | 12.8919 | 9.6548 |
| SSIM ↑ | 0.7222 | 0.6635 | 0.7219 | **0.7544** |
| LPIPS ↓ | 0.2541 | 0.2699 | 0.1995 | **0.1594** |
| DISTS ↓ | 0.2070 | 0.2158 | 0.1564 | **0.1371** |
| GMSD ↓ | 0.1237 | 0.1440 | 0.1214 | **0.1154** |
| LAION ↑ | 4.4082 | **5.0542** | 4.8738 | 4.9009 |

### How much does the plan matter?

In the three-seed ablation study (Table II), removing the grading plan raised mean EmoKL from **1.610** to **2.167**. Removing local exposure modulation raised mean LPIPS from **0.1598** to **0.1729**. Table I reports results from a single run.

### Human preferences

In the user study (Table IV), 39 participants evaluated aesthetics, visual quality, emotional consistency and color quality. They could choose up to three methods per question. VibeGrading received **41.1% of 2,470 votes** and ranked first on each criterion.

## EmoGrade

EmoGrade contains **9,835** examples, numbered `00000` through `09834`. Each example pairs a source photograph with an emotional request and a graded target. Each grading plan includes a strength label (weak, medium or strong). A separate value, the mean pixelwise ΔE₇₆, measures the magnitude of the edit.

The [dataset guide](datasets/README.md) describes the annotations and [how to build a dataset](datasets/README.md#dataset-construction) from your own photographs. The construction tools use GPT Image 2 to generate candidate edits for review. The original image pairs and per-example annotations are not included in this repository.

## Using the code

Run commands from the directory containing [infer.py](infer.py). The [inference modules](inference/) predict and render a grading plan. The [evaluation guide](evaluation/README.md) describes the input format, required checkpoints and commands for all nine metrics.

### Model downloads

| Component | Download | How VibeGrading uses it |
| --- | --- | --- |
| Qwen3-VL-8B-Instruct | [All model files](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/main) | Required base model for predicting the seven-field plan from a photograph and a request. |
| VibeGrading planner and renderer | Separate checkpoint archive, not included here | Includes the trained DoRA adapter, processor, tokenizer, and `renderer.pt` with the color and lighting modules. |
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

Inference requires the trained VibeGrading checkpoints. If you have `VibeGrading-weights.zip`, extract it at the repository root. The archive includes the trained planner adapter, its processor and tokenizer, and the integrated color and lighting renderer. The commands below expect this layout.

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

Run the following commands from the project root to verify the files and grade a photograph.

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
