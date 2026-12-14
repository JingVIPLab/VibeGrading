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

[Benchmark](#emotional-agreement-and-image-fidelity) · [Module ablations](#module-ablations) · [Grading field ablations](#grading-field-ablations) · [User study](#human-preferences)

### Emotional agreement and image fidelity

VibeGrading ranked first on **7 of 9 metrics**, including all three measures of emotional agreement. Compared with CLIPtone, the strongest baseline on EmoKL and EmoJS, it reduced these errors by **27.45%** and **16.58%**, respectively. AIF had the lowest color difference (ΔE₀₀), while FireRed received the highest LAION score.

**Table I. Comparison with eight baselines on EmoGrade.** All methods were evaluated in a single run on **973 common test pairs**. ΔE₀₀ uses the **274 aligned pairs**. A dagger (†) marks baselines fine-tuned on paired EmoGrade examples. The other baselines use their released weights.

| Method | EmoKL ↓ | EmoJS ↓ | SG-adapt ↓ | ΔE₀₀ ↓ | SSIM ↑ | LPIPS ↓ | DISTS ↓ | GMSD ↓ | LAION ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AIF† | 3.1333 | 0.2302 | *0.3827* | **9.6377** | *0.7222* | 0.2541 | 0.2070 | 0.1237 | 4.4082 |
| AceTone | 2.3547 | 0.1985 | 0.4771 | 14.4083 | 0.6751 | 0.2407 | 0.1899 | 0.1455 | 4.7995 |
| CLIPtone† | *2.1996* | *0.1840* | 0.4026 | 12.8919 | 0.7219 | *0.1995* | *0.1564* | *0.1214* | 4.8738 |
| CLVA† | 4.0797 | 0.2847 | 0.3992 | 10.4854 | 0.6635 | 0.2699 | 0.2158 | 0.1440 | 5.0542 |
| VeraRetouch | 2.3902 | 0.1987 | 0.4208 | 14.4305 | 0.7084 | 0.2171 | 0.1653 | 0.1296 | 4.8821 |
| Qwen Edit | 7.1845 | 0.3319 | 0.6496 | 21.7945 | 0.3328 | 0.5285 | 0.3080 | 0.2640 | 5.1827 |
| FLUX | 6.7697 | 0.3227 | 0.5994 | 20.7117 | 0.3984 | 0.4248 | 0.2720 | 0.2302 | *5.2051* |
| FireRed | 7.3977 | 0.3263 | 0.5399 | 21.5584 | 0.3122 | 0.5240 | 0.2803 | 0.2648 | **5.3081** |
| VibeGrading | **1.5957** | **0.1535** | **0.3204** | *9.6548* | **0.7544** | **0.1594** | **0.1371** | **0.1154** | 4.9009 |

Arrows indicate the preferred direction. **Bold** marks the best score and *italics* the runner-up in Table I. Both Tables I and II report SG-adapt multiplied by 10³.

### Module ablations

**Table II. Effect of removing each component.** Each value is the mean over three random seeds on the same pairs as Table I. Bold marks the best mean in the paper. The full model and the variant without scene routing round to the same GMSD at four decimal places.

| Variant | EmoKL ↓ | EmoJS ↓ | SG-adapt ↓ | ΔE₀₀ ↓ | SSIM ↑ | LPIPS ↓ | DISTS ↓ | GMSD ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | **1.610** | **0.1551** | **0.3194** | **9.641** | 0.7539 | **0.1598** | **0.1373** | **0.1155** |
| w/o plan condition | 2.167 | 0.1812 | 0.3483 | 12.432 | 0.7333 | 0.1857 | 0.1496 | 0.1204 |
| w/o scene routing | 1.623 | 0.1557 | 0.3204 | 9.700 | 0.7532 | 0.1603 | 0.1375 | 0.1155 |
| w/o CTR | 1.764 | 0.1641 | 0.3323 | 9.668 | **0.7600** | 0.1648 | 0.1406 | 0.1164 |
| w/o CEM | 1.727 | 0.1605 | 0.3520 | 10.085 | 0.7433 | 0.1729 | 0.1447 | 0.1209 |

Removing the grading plan raised EmoKL from 1.610 to 2.167. Removing Color Transform Routing (CTR) increased SSIM to 0.7600 but also raised EmoKL to 1.764. Removing Chromatic Exposure Modulation (CEM) raised LPIPS from 0.1598 to 0.1729.

### Grading field ablations

**Table III. Effect of removing fields from the seven-field plan.** Each percentage measures the increase in the diagnostic objective relative to the complete plan. A larger increase indicates a greater loss in performance. The study removes brightness, contrast and chroma together as tone attributes.

| Variant | Removed field(s) | Change in objective |
| :--- | :--- | ---: |
| w/o Emotion | Emotion group (z<sub>e</sub>) | +2.62% |
| w/o Direction | Grading direction (z<sub>d</sub>) | +4.35% |
| w/o Strength | Strength (s) | **+12.35%** |
| w/o Tone Attributes | Brightness, contrast and chroma (z<sub>b</sub>, z<sub>c</sub>, z<sub>h</sub>) | +11.17% |
| w/o Spatial prior | Spatial pattern (z<sub>p</sub>) | +1.46% |

Removing strength had the largest effect (+12.35%). The spatial prior describes the pattern of the requested adjustment. The scene routing ablation in Table II removes the image cues that guide where the renderer applies those adjustments.

### Human preferences

**Table IV. Vote shares across nine methods.** The 39 participants judged the results against the source photograph and the emotional request. Each participant could select one to three methods per question. The study collected **1,716 responses** (429 per criterion) and **2,470 votes**. All baselines used their officially released weights for this study.

| Method | Overall | Aesthetics | Visual quality | Emotion consistency | Color quality |
| :--- | ---: | ---: | ---: | ---: | ---: |
| VibeGrading | **41.1%** | **41.0%** | **41.2%** | **40.9%** | **41.1%** |
| Qwen Edit | 10.9% | 10.4% | 9.8% | 12.8% | 10.6% |
| FLUX | 9.8% | 10.9% | 9.2% | 10.9% | 8.4% |
| CLIPtone | 9.2% | 8.0% | 10.8% | 7.7% | 10.5% |
| AceTone | 8.5% | 8.6% | 8.8% | 7.7% | 9.0% |
| FireRed | 8.1% | 9.0% | 6.5% | 8.8% | 7.9% |
| VeraRetouch | 7.4% | 7.7% | 8.3% | 5.8% | 7.7% |
| AIF | 3.5% | 3.1% | 4.2% | 3.4% | 3.4% |
| CLVA | 1.5% | 1.3% | 1.1% | 1.9% | 1.4% |

VibeGrading received **41.1% of all votes** and ranked first on each criterion. The four criterion columns report vote shares within each category. The overall column pools votes across categories. Totals may differ slightly from 100% due to rounding.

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
