"""Materialize accepted pairs, annotations, splits and SFT conversations as one dataset."""

import csv
import hashlib
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

from filelock import FileLock

from .annotation import RESOURCES
from .discrete7_spatial import render_target
from .workflow import SPLITS, encoded, hash_file, read, save


def load_decisions(path, keys):
    if path is None:
        return {}
    result = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = row["task_id"]
            choice = row["decision"].strip().lower()
            if key in result or key not in keys or choice not in {"accept", "reject"}:
                raise ValueError(
                    f"Invalid, missing or duplicated review for task {key}"
                )
            result[key] = choice
    if result.keys() != keys:
        raise ValueError("The decision CSV must cover each generated task once")
    return result


def conversation(record):
    image, text, blocks = (
        record["source_image"],
        record["emotion_text"],
        record["target_blocks"],
    )
    return {
        "id": record["id"],
        "image": image,
        "emotion_text": text,
        "target_emotion": record["target_emotion"],
        "target_blocks": blocks,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": text},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": render_target(blocks)}],
            },
        ],
    }


def write_dataset(stage, work, run, decisions):
    for sub in ("images/source", "images/target", "splits", "annotations", "sft"):
        (stage / sub).mkdir(parents=True)
    for path in (RESOURCES / "schema").glob("*.json"):
        if hash_file(path) != run["resources"].get(path.name):
            raise ValueError(f"Schema has changed since generation: {path.name}")
    shutil.copytree(RESOURCES / "schema", stage / "schema")
    groups, counts = {}, dict.fromkeys(SPLITS, 0)
    with ExitStack() as stack:
        files = {
            (kind, split): stack.enter_context(
                (stage / kind / (split + ".jsonl")).open("wb")
            )
            for kind in ("splits", "annotations", "sft")
            for split in SPLITS
        }
        provenance = stack.enter_context((stage / "provenance.jsonl").open("wb"))
        for i, task in enumerate(run["jobs"]):
            key = f"{i:05d}"
            job = work / "jobs" / key
            result = read(job / "result.json")
            keep = decisions[key] == "accept" if decisions else result["accepted"]
            if not keep:
                continue
            sid = f"{sum(counts.values()):05d}"
            digest, split = task["source"], task["split"]
            source_id = groups.setdefault(digest, sid)
            source, target = (
                "images/source/" + sid + ".jpg",
                "images/target/" + sid + ".png",
            )
            shutil.copyfile(work / "sources" / (digest + ".jpg"), stage / source)
            shutil.copyfile(job / "render/target.png", stage / target)
            if (
                hash_file(stage / source) != digest
                or hash_file(stage / target) != result["render"]["sha256"]
            ):
                raise ValueError(f"Source or target hash mismatch for task {key}")
            row = {
                "id": sid,
                "source_id": source_id,
                "split": split,
                "source_image": source,
                "target_image": target,
                **{
                    f: result[f]
                    for f in (
                        "user_input",
                        "emotion_text",
                        "target_emotion",
                        "target_blocks",
                        "strength_delta_e76",
                    )
                },
            }
            files["splits", split].write(encoded(row))
            files["annotations", split].write(
                encoded(
                    {
                        **row,
                        "label_source": "measured_source_target_pair",
                        "source_dataset": "emograde_openai_edits",
                        "continuous_diagnostics": result["continuous_diagnostics"],
                        "spatial_diagnostics": result["spatial_diagnostics"],
                    }
                )
            )
            files["sft", split].write(encoded(conversation(row)))
            provenance.write(
                encoded(
                    {
                        "id": sid,
                        "task_id": key,
                        "source_sha256": digest,
                        "generator": result["render"],
                        "recorded_target_generator": run["image_model"],
                        "vision_model": run["vision_model"],
                        "knowledge_ids": result["card_ids"],
                        "automatic_review": result["review"],
                        "human_decision": decisions.get(key),
                    }
                )
            )
            counts[split] += 1
    if not any(counts.values()):
        raise ValueError("No accepted image pairs to export")
    return {
        "pairs": sum(counts.values()),
        "source_groups": len(groups),
        "split_counts": counts,
        "candidate_count": len(run["jobs"]),
        "image_model": run["image_model"],
    }


def export(work, output, decisions_path=None):
    if not (work / "run.json").is_file():
        raise ValueError("Generate the work directory before exporting")
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(work / ".build.lock"), timeout=0):
        run = read(work / "run.json")
        keys = {f"{i:05d}" for i in range(len(run["jobs"]))}
        if any(not (work / "jobs" / k / "result.json").is_file() for k in keys):
            raise ValueError("Incomplete run. Resume generation first.")
        decisions = load_decisions(decisions_path, keys)
        fingerprint = hashlib.sha256(encoded(run) + encoded(sorted(decisions.items())))
        for k in sorted(keys):
            fingerprint.update(hash_file(work / "jobs" / k / "result.json").encode())
        identity = fingerprint.hexdigest()
        if output.exists():
            index = output / "SHA256SUMS"
            if (
                not (output / "build.json").is_file()
                or read(output / "build.json").get("run") != identity
            ):
                raise FileExistsError(f"Choose a new output directory: {output}")
            for line in index.read_text().splitlines():
                value, name = line.split("  ", 1)
                if hash_file(output / name) != value:
                    raise ValueError(f"Existing export checksum mismatch: {name}")
            return read(output / "build.json")
        stage = Path(tempfile.mkdtemp(prefix=".emograde-", dir=output.parent))
        try:
            summary = write_dataset(stage, work, run, decisions)
            summary["run"] = identity
            save(stage / "build.json", encoded(summary))
            sums = [
                f"{hash_file(p)}  {p.relative_to(stage).as_posix()}\n"
                for p in sorted(stage.rglob("*"))
                if p.is_file()
            ]
            save(stage / "SHA256SUMS", "".join(sums).encode())
            stage.rename(output)
            return summary
        finally:
            if stage.exists():
                shutil.rmtree(stage)
