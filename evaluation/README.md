# Evaluation

Run from the project root. Each row of the JSONL manifest identifies one source, one target and, optionally, a fixed alignment decision. Keep the ID as a string. The prediction directory must contain a PNG named after each ID, such as `00000.png`.

```json
{"id":"00000","source_image":"images/source/00000.jpg","target_image":"images/target/00000.png"}
```

For a CPU run using only the pixel metrics, install NumPy, Pillow, SciPy, and scikit-image, then run:

```bash
python -m evaluation --manifest data/pairs.jsonl --root data \
  --predictions outputs --metrics SSIM DeltaE00 --device cpu --output pixel-results.json
```

For the complete evaluation, install the dependencies and prepare the additional model files below.

```bash
python -m pip install -r evaluation/requirements.txt
python -m evaluation --manifest data/pairs.jsonl --root data --predictions outputs \
  --metrics all --weights metric_weights --device cuda --output results.json
```

The output contains per-example values, unrounded means, and the sample count of each metric. Use the same manifest for every method in a comparison. A duplicate ID or missing prediction stops the run. Pass a fresh output path on each run.

## Metric definitions

The paired reference is the graded target. For paired comparisons, images are converted to RGB and resized to 256 × 256 with bicubic interpolation. The aesthetic predictor uses the original output file and its CLIP processor.

| Flag | Preferred | Definition |
| --- | --- | --- |
| `EmoKL` | Lower | KL divergence of the target emotion distribution relative to the output, using nine EmotionCLIP-V2 classes and natural logarithms. |
| `EmoJS` | Lower | Jensen–Shannon divergence between the same two distributions. |
| `SG-adapt` | Lower | Mean Euclidean distance between normalized projected Gram descriptors over five AIF layers. The reported value includes the table's factor of 1,000. |
| `DeltaE00` | Lower | Mean CIEDE2000 in Lab over aligned pairs only. |
| `SSIM` | Higher | RGB SSIM with Gaussian weighting, σ = 1.5 and population covariance. |
| `LPIPS` | Lower | LPIPS v0.1 with AlexNet and images in [−1, 1]. |
| `DISTS` | Lower | DISTS with its VGG16 features and learned weights. |
| `GMSD` | Lower | PIQ gradient magnitude similarity deviation. |
| `LAION` | Higher | Aesthetic regression on a normalized CLIP ViT-L/14 embedding. |

When the manifest includes an `aligned` boolean, that decision is used. Otherwise the evaluator compares source and target edge maps. Eligibility requires edge correlation of at least 0.90 and at most one pixel of estimated translation on either axis. An empty eligible set produces a null ΔE₀₀ and a count of zero. The published comparison used 973 common pairs, including 274 aligned pairs. To repeat that selection, supply the same IDs and frozen alignment decisions.

## Models for the optional metrics

- For EmoKL and EmoJS, configure the upstream [EmotionCLIP-V2 code and weights](https://huggingface.co/jiangchengchengNLP/EmotionCLIP-V2/tree/main) locally. The importable module must expose the loaded `model` and `tokenizer`. Set its checkpoint and tokenizer paths to the local copies and pass `--emotion-module package.module` if the module name differs from `EmotionCLIP_V2.EmotionCLIP`. The reference path uses CUDA BF16 autocast.
- For SG-adapt, place the AIF [normalized VGG checkpoint](https://drive.google.com/file/d/1BinnwM5AmIcVubr16tPTqxMjUCE8iu5M/view?usp=sharing) and the [five sentiment projection weights](https://drive.google.com/drive/folders/1gsjzH2qWlH_2eOyzp8WurxeYvVbDQp73?usp=sharing) in `metric_weights/aif/`. Filenames are `vgg_normalised.pth` and `SV_1.pth` through `SV_5.pth`.
- For LAION, place [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14/tree/main) in `metric_weights/clip-vit-large-patch14/` and [the aesthetic regressor](https://github.com/christophschuhmann/improved-aesthetic-predictor) at `metric_weights/sac+logos+ava1-l14-linearMSE.pth`.
- LPIPS and DISTS use their package weights and torchvision backbones. If the DISTS package omits its weight file, put the upstream DISTS weights at `metric_weights/DISTS.pt`. Initializing these metrics may download backbone weights if the local cache is empty.
