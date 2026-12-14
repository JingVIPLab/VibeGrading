"""Build and export a resumable, source-grouped EmoGrade dataset."""

import csv
import hashlib
import json
import math
import os
import shutil
import tempfile
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
from filelock import FileLock
from PIL import Image, ImageCms, ImageOps

from .annotation import RESOURCES, Annotator
from .api import IMAGE_MODEL, Intent, OfficialAPI, Scene
from .bm25 import BM25, tokenize

SPLITS = ("train", "validation", "test")
VERSION = 2


def encoded(obj):
    return (
        json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode()


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    with path.open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path}, line {n}: invalid JSON") from exc


def canonical_source(path):
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original)
        profile = image.info.get("icc_profile")
        if profile:
            image = ImageCms.profileToProfile(
                image,
                ImageCms.ImageCmsProfile(BytesIO(profile)),
                ImageCms.createProfile("sRGB"),
                outputMode="RGB",
            )
        image = image.convert("RGB")
        image.info.clear()
        out = BytesIO()
        image.save(out, format="JPEG", quality=97, subsampling=0)
        return out.getvalue()


def edit_canvas(source):
    # Quantize the API canvas, not the geometry of the source photograph.
    aspect = min(3.0, max(1 / 3, source.width / source.height))
    units = 1536 * 1024 / 16**2
    w, h = round(math.sqrt(units * aspect)), round(math.sqrt(units / aspect))
    w, h = min(w, 3 * h) * 16, min(h, 3 * w) * 16
    scale = min(w / source.width, h / source.height)
    size = (max(1, round(source.width * scale)), max(1, round(source.height * scale)))
    contained = source.resize(size, Image.Resampling.LANCZOS)
    left, top = (w - contained.width) // 2, (h - contained.height) // 2
    right, bottom = w - left - contained.width, h - top - contained.height
    pixels = np.pad(
        np.asarray(contained), ((top, bottom), (left, right), (0, 0)), mode="edge"
    )
    return Image.fromarray(pixels), (left, top, w - right, h - bottom)


class Knowledge:
    def __init__(self, path):
        self.cards = list(records(path))
        if not self.cards or any(
            not c.get("id")
            or not isinstance(c.get("text"), str)
            or not c["text"].strip()
            or "guidance" not in c
            for c in self.cards
        ):
            raise ValueError("Knowledge JSONL requires id, text, and guidance")
        if len({c["id"] for c in self.cards}) != len(self.cards):
            raise ValueError("Duplicate knowledge card IDs")
        self.index = BM25([tokenize(c["text"]) for c in self.cards])

    def retrieve(self, query):
        scores = self.index.scores(query)
        order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        # Include complementary evidence before backfilling with the strongest matches.
        chosen = []
        for kind in (
            "emotion_cards",
            "grading_translation_rules",
            "scene_adaptation_rules",
            "failure_rules",
        ):
            for i in order:
                if scores[i] > 0 and self.cards[i]["id"].startswith(kind + ":"):
                    chosen.append(i)
                    break
        for i in order:
            if len(chosen) == 6 or scores[i] <= 0:
                break
            if i not in chosen:
                chosen.append(i)
        return [self.cards[i] for i in chosen]


def inputs(args):
    if args.manifest:
        root = args.image_root or args.manifest.parent
        for row in records(args.manifest):
            path = root / row["source_image"]
            yield path, row
    else:
        if not args.sources.is_dir():
            raise FileNotFoundError(args.sources)
        for dest in (args.work_dir, getattr(args, "output", None)):
            if dest and dest.resolve().is_relative_to(args.sources.resolve()):
                raise ValueError(
                    "Place work and output directories outside the source image tree"
                )
        for p in sorted(args.sources.rglob("*")):
            if p.is_file() and p.suffix.lower() in {
                ".jpg",
                ".jpeg",
                ".png",
                ".webp",
                ".tif",
                ".tiff",
            }:
                yield p, {}


def prepare(args, annotator):
    work = args.work_dir
    cached, split_overrides, jobs, keys = {}, {}, [], set()
    for path, row in inputs(args):
        path = path.resolve(strict=True)
        if path not in cached:
            data = canonical_source(path)
            digest = hash_bytes(data)
            dest = work / "sources" / (digest + ".jpg")
            if not dest.exists() or hash_file(dest) != digest:
                save(dest, data)
            cached[path] = digest
        digest = cached[path]
        split = row.get("split")
        if split is not None and (
            split not in SPLITS or split_overrides.setdefault(digest, split) != split
        ):
            raise ValueError(f"Invalid or conflicting source split for {path.name}")
        emotion = (row.get("target_emotion") or "").strip().lower()
        request = (row.get("user_input") or "").strip()
        if emotion and emotion not in annotator.emotions:
            raise ValueError(f"Unknown emotion in input manifest: {emotion}")
        for kind in ["specified"] if emotion or request else ["positive", "negative"]:
            key = digest, emotion, request, kind
            if key in keys:
                continue
            keys.add(key)
            jobs.append(
                dict(source=digest, emotion=emotion, request=request, kind=kind)
            )
    if not jobs or len(jobs) > 100000:
        raise ValueError("A build needs 1–100000 distinct tasks for five-digit IDs")
    for j in jobs:
        bucket = int(j["source"][:8], 16) / 2**32
        default = (
            "train" if bucket < 0.8 else ("validation" if bucket < 0.9 else "test")
        )
        j["split"] = split_overrides.get(j["source"], default)
    resources = {
        p.name: hash_file(p) for p in sorted(RESOURCES.rglob("*")) if p.is_file()
    }
    return {
        "version": VERSION,
        "image_model": IMAGE_MODEL,
        "vision_model": args.vision_model,
        "quality": args.quality,
        "knowledge_sha256": hash_file(args.knowledge),
        "resources": resources,
        "jobs": jobs,
    }


def decide_intent(api, source, scene, task, emotion_map):
    if task["kind"] != "specified":
        intent = getattr(scene, task["kind"])
        return intent.emotion, intent.request
    emotion, request = task["emotion"], task["request"]
    if not emotion:
        result = api.structured(
            Intent,
            {"request": request, "allowed_emotions": sorted(emotion_map)},
            [source],
        )
        emotion = result.emotion
    if emotion not in emotion_map:
        raise ValueError(f"Planner returned an unknown emotion: {emotion}")
    return emotion, request or f"Give this photograph a sense of {emotion}."


def save_render(directory, api, source, prompt):
    canvas, box = edit_canvas(source)
    rendered, request_id = api.edit(canvas, prompt)
    target = rendered.crop(box).resize(source.size, Image.Resampling.LANCZOS)
    stage = Path(tempfile.mkdtemp(dir=directory))
    try:
        target.save(stage / "target.png")
        meta = {
            "model": IMAGE_MODEL,
            "api_request_id": request_id,
            "canvas_size": list(canvas.size),
            "content_box": list(box),
            "sha256": hash_file(stage / "target.png"),
        }
        save(stage / "record.json", encoded(meta))
        stage.rename(directory / "render")
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def run_job(work, key, task, api, annotator, knowledge, vocabulary):
    directory = work / "jobs" / key
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "result.json").is_file():
        return read(directory / "result.json")
    digest = task["source"]
    with Image.open(work / "sources" / (digest + ".jpg")) as im:
        source = im.convert("RGB")
    scene_path = work / "scenes" / (digest + ".json")
    if not scene_path.exists():
        scene = api.analyze(source, vocabulary)
        for kind, allowed in vocabulary.items():
            if getattr(scene, kind).emotion not in allowed:
                raise ValueError(f"Invalid {kind} emotion in scene analysis")
        save(scene_path, encoded(scene.model_dump()))
    scene = Scene.model_validate(read(scene_path))
    plan_path = directory / "plan.json"
    if not plan_path.exists():
        emotion, request = decide_intent(api, source, scene, task, annotator.emotions)
        cards = knowledge.retrieve(" ".join((scene.description, emotion, request)))
        plan = api.plan(source, scene, emotion, request, cards)
        prompt = json.dumps(
            {
                "request": request,
                "photographic_adjustments": plan.instructions,
                "preserve": scene.preserve,
            },
            ensure_ascii=False,
        )
        save(
            plan_path,
            encoded(
                dict(
                    target_emotion=emotion,
                    user_input=request,
                    emotion_text=plan.emotion_text,
                    card_ids=[c["id"] for c in cards],
                    edit_prompt=prompt,
                )
            ),
        )
    plan = read(plan_path)
    render = directory / "render"
    if not render.exists():
        save_render(directory, api, source, plan["edit_prompt"])
    render_info = read(render / "record.json")
    if hash_file(render / "target.png") != render_info["sha256"]:
        raise ValueError(f"Corrupted cached target for task {key}")
    with Image.open(render / "target.png") as im:
        target = im.convert("RGB")
    values = annotator.measure(
        source, target, plan["target_emotion"], plan["emotion_text"]
    )
    review = api.review(source, target, plan["user_input"], scene)
    accepted = (
        review.content_preserved
        and review.photographic_quality
        and review.request_satisfied
        and values["strength_delta_e76"] > 0
    )
    result = {
        **plan,
        **values,
        "accepted": accepted,
        "review": review.model_dump(),
        "render": render_info,
    }
    save(directory / "result.json", encoded(result))
    return result


def generate(args, api=None):
    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    with FileLock(str(work / ".build.lock"), timeout=0):
        marker = work / "builder.json"
        if not marker.exists() and any(p.name != ".build.lock" for p in work.iterdir()):
            raise ValueError(
                "Use a new work directory or resume an existing EmoGrade build"
            )
        if not marker.exists():
            save(marker, encoded({"builder": "emograde", "version": VERSION}))
        if read(marker) != {"builder": "emograde", "version": VERSION}:
            raise ValueError("Invalid work directory")
        annotator = Annotator()
        config = prepare(args, annotator)
        runfile = work / "run.json"
        if runfile.exists() and read(runfile) != config:
            raise ValueError("Inputs or settings changed. Use a new work directory.")
        save(runfile, encoded(config))
        knowledge = Knowledge(args.knowledge)
        vocab = {
            k: sorted(e for e, g in annotator.emotions.items() if g in groups)
            for k, groups in [("positive", (0, 1)), ("negative", (2, 3))]
        }
        # Instantiate the client only when a stage still needs an API request.
        for i, task in enumerate(config["jobs"]):
            key = f"{i:05d}"
            if (work / "jobs" / key / "result.json").exists():
                continue
            if api is None:
                api = OfficialAPI(args.vision_model, args.quality)
            result = run_job(work, key, task, api, annotator, knowledge, vocab)
            print(
                f"{key} {'accepted' if result['accepted'] else 'rejected'}", flush=True
            )
        review_path = work / "review.csv"
        if not review_path.exists():
            buffer = StringIO(newline="")
            writer = csv.writer(buffer)
            writer.writerow(
                [
                    "task_id",
                    "source",
                    "target",
                    "request",
                    "auto_accepted",
                    "reason",
                    "decision",
                ]
            )
            for i, task in enumerate(config["jobs"]):
                key = f"{i:05d}"
                row = read(work / "jobs" / key / "result.json")
                writer.writerow(
                    [
                        key,
                        "sources/" + task["source"] + ".jpg",
                        f"jobs/{key}/render/target.png",
                        row["user_input"],
                        row["accepted"],
                        row["review"]["reason"],
                        "",
                    ]
                )
            save(review_path, buffer.getvalue().encode("utf-8"))
