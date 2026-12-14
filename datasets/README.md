# EmoGrade

EmoGrade contains **9,835** examples of emotional photographic grading. Each example connects a source photograph, a natural-language request describing the intended mood, and a graded target. A single source can have multiple requests.

Sample IDs are five-digit strings from **`00000` to `09834`**, inclusive. Each pair shares one filename stem. For example, `images/source/00000.jpg` and `images/target/00000.png` belong to sample `00000`. The `source_id` field groups requests that share the same photograph.

The seven grading fields describe emotion group, grading direction, strength, brightness, contrast, chroma, and spatial pattern. Strength is labeled weak, medium, or strong. The additional value `strength_delta_e76` gives the mean pixelwise color difference in D65 Lab.

## Dataset construction

Run the commands below from the directory containing `datasets/`. The tools accept your own photographs or a JSONL manifest and create a new dataset using structured inputs and response schemas. Each exported example pairs the source, an emotional request, and the graded target.

### Generate and inspect candidates

Install the construction dependencies and set `OPENAI_API_KEY` in your environment. The generation step submits source images and requests to the official OpenAI API and incurs API usage. The default vision model is `gpt-4.1` and the image-editing step uses `gpt-image-2`.

```bash
python -m pip install -r datasets/requirements.txt
python datasets/build_emograde.py generate --sources photos --work-dir work
```

For each source, the vision model analyzes the scene and proposes a positive and a negative request. The planner retrieves relevant grading guidance from the bundled knowledge index, then describes the color, tone, and illumination adjustments. The Images API renders a candidate. A vision review checks scene preservation, photographic quality, and agreement with the request. Work files cache each stage, including the original response identifier for an image edit. Resume with the same command and inputs.

To use existing requests, supply a JSONL manifest with one object per line:

```json
{"source_image":"photo.jpg","target_emotion":"calm","user_input":"A quiet evening by the water."}
```

```bash
python datasets/build_emograde.py generate --manifest requests.jsonl \
  --image-root photos --work-dir requests-work
```

The optional `target_emotion` must match a key in [the emotion vocabulary](resources/emotions.json). A supplied `split` must be `train`, `validation`, or `test`. Repeated uses of the same source share a split.

### Review and export

Copy `work/review.csv` to `reviewed.csv`. Inspect the source and candidate for each request. Mark every decision as `accept` or `reject`, keeping the five-digit task IDs as text. Then run:

```bash
python datasets/build_emograde.py export --work-dir work \
  --decisions reviewed.csv --output output/EmoGrade
```

Omit `--decisions` to use only the automatic decisions. For a new run with automatic export, use `build` with `--sources`, `--work-dir`, and `--output`.

The builder numbers accepted pairs starting at `00000`, writes matching source JPEG and target PNG files, and exports structured labels, manifests, conversation records, provenance, and checksums. The seven fields encode emotion group, grading direction, strength, brightness, contrast, chroma, and spatial pattern. Strength retains its categorical token. The additional `strength_delta_e76` value records the measured mean pixelwise color difference in D65 Lab.

### Annotate existing expert retouches

This step runs locally. Each list contains one image identifier per line without a file extension. The FiveK root should contain `input/JPG/480p/` and `expertC/JPG/480p/`. The PPR10K root should contain `source/` and the corresponding `target_a/`, `target_b/`, or `target_c/` folder.

```bash
python datasets/annotate_experts.py --dataset FiveK --expert C --root FiveK \
  --train-list FiveK/train.txt --test-list FiveK/test.txt --output output/expert_annotations
python datasets/annotate_experts.py --dataset PPR10K --expert A --root PPR10K \
  --train-list PPR10K/train.txt --test-list PPR10K/test.txt --output output/expert_annotations
```

Repeat the PPR10K command with B and C for the other experts. Expert retouches have no affective request, so their emotion group is null.
