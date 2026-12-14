import base64
import json
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from openai import OpenAI
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emograde.annotation import RESOURCES
from emograde.api import DEFAULT_VISION_MODEL, IMAGE_MODEL, OFFICIAL_BASE, OfficialAPI
from emograde.export import export
from emograde.workflow import edit_canvas, generate, records


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.photos = self.root / "photos"
        self.photos.mkdir()
        im = Image.new("RGB", (105, 71), (112, 92, 65))
        ImageDraw.Draw(im).rectangle((18, 20, 60, 58), fill=(205, 210, 196))
        im.save(self.photos / "photo.png")
        self.args = SimpleNamespace(
            work_dir=self.root / "work",
            sources=self.photos,
            manifest=None,
            image_root=None,
            output=self.root / "dataset",
            knowledge=RESOURCES / "knowledge.jsonl",
            vision_model=DEFAULT_VISION_MODEL,
            quality="low",
        )
        self.edit_calls = 0
        self.fail_review = False
        self.review_calls = 0
        self.calls = []
        self.transport = httpx.MockTransport(self.route)
        client = OpenAI(
            api_key="offline-fixture",
            base_url=OFFICIAL_BASE,
            http_client=httpx.Client(transport=self.transport),
            max_retries=0,
        )
        self.addCleanup(client.close)
        self.api = OfficialAPI(quality="low", client=client)

    def route(self, request):
        self.assertEqual(request.url.host, "api.openai.com")
        self.assertEqual(request.method, "POST")
        self.calls.append(request.url.path)
        if request.url.path == "/v1/images/edits":
            from email import policy
            from email.parser import BytesParser

            mime = BytesParser(policy=policy.default).parsebytes(
                b"Content-Type: "
                + request.headers["content-type"].encode()
                + b"\r\n\r\n"
                + request.content
            )
            fields = {
                p.get_param("name", header="content-disposition"): p.get_payload(
                    decode=True
                )
                for p in mime.iter_parts()
            }
            self.assertEqual(fields["model"], IMAGE_MODEL.encode())
            self.assertEqual(fields["output_format"], b"png")
            self.assertNotIn("input_fidelity", fields)
            self.assertNotIn("response_format", fields)
            self.assertTrue(fields["prompt"])
            self.edit_calls += 1
            with Image.open(BytesIO(fields["image"])) as im:
                self.assertEqual(fields["size"].decode(), f"{im.width}x{im.height}")
                im = im.point(lambda x: min(x + 15, 255))
                buf = BytesIO()
                im.save(buf, format="PNG")
            return httpx.Response(
                200,
                json={
                    "created": 123,
                    "data": [{"b64_json": base64.b64encode(buf.getvalue()).decode()}],
                },
                headers={"x-request-id": "fixture-image-id"},
            )
        self.assertEqual(request.url.path, "/v1/responses")
        payload = json.loads(request.content)
        self.assertNotIn("instructions", payload)
        name = payload["text"]["format"]["name"]
        content = payload["input"][0]["content"]
        self.assertTrue(any(c["type"] == "input_image" for c in content))
        if name == "Scene":
            context = json.loads(content[0]["text"])
            data = {
                "description": "Stone garden wall in warm late-day light",
                "preserve": "wall edges and framing",
                "positive": {
                    "emotion": context["positive"][0],
                    "request": "Give the garden a quiet warmth.",
                },
                "negative": {
                    "emotion": context["negative"][0],
                    "request": "Make the shadows feel uneasy.",
                },
            }
        elif name == "Plan":
            self.assertTrue(json.loads(content[0]["text"])["knowledge"])
            data = {
                "emotion_text": "quiet, warm light",
                "instructions": "Warm the highlights. Keep all edges in place.",
            }
        elif name == "Intent":
            data = {"emotion": "calm", "request": "Keep the given request."}
        else:
            self.assertEqual(name, "Review")
            self.assertEqual(len(content), 3)
            self.review_calls += 1
            if self.fail_review:
                self.fail_review = False
                return httpx.Response(
                    503,
                    json={"error": {"message": "simulated transient review failure"}},
                )
            data = {
                "content_preserved": True,
                "photographic_quality": True,
                "request_satisfied": True,
                "reason": "Geometry preserved.",
            }
        return httpx.Response(
            200,
            json={
                "id": "resp_fixture",
                "object": "response",
                "created_at": 123,
                "status": "completed",
                "model": payload["model"],
                "output": [
                    {
                        "type": "message",
                        "id": "msg",
                        "status": "completed",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps(data),
                                "annotations": [],
                            }
                        ],
                    }
                ],
            },
        )

    def test_resume_review_export_and_contract(self):
        self.fail_review = True
        from openai import InternalServerError

        with self.assertRaises(InternalServerError):
            generate(self.args, self.api)
        self.assertEqual(self.edit_calls, 1)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            export(self.args.work_dir, self.args.output)
        generate(self.args, self.api)
        self.assertEqual(self.edit_calls, 2)
        total = len(self.calls)
        generate(self.args, self.api)
        self.assertEqual(len(self.calls), total)
        summary = export(self.args.work_dir, self.args.output)
        self.assertEqual((summary["pairs"], summary["source_groups"]), (2, 1))
        self.assertEqual(summary, export(self.args.work_dir, self.args.output))
        root = self.args.output
        split = next(s for s, n in summary["split_counts"].items() if n)
        annotations = list(records(root / "annotations" / (split + ".jsonl")))
        self.assertEqual([r["id"] for r in annotations], ["00000", "00001"])
        sft = list(records(root / "sft" / (split + ".jsonl")))
        for row, conv in zip(annotations, sft, strict=True):
            self.assertEqual(row["source_id"], "00000")
            self.assertEqual(
                row["strength_delta_e76"], row["continuous_diagnostics"]["delta_e_mean"]
            )
            self.assertGreater(row["strength_delta_e76"], 0)
            self.assertEqual(
                [m["role"] for m in conv["messages"]], ["user", "assistant"]
            )
            self.assertEqual(conv["target_blocks"], row["target_blocks"])
            self.assertEqual(len(row["target_blocks"]), 7)
            self.assertEqual(
                conv["messages"][0]["content"][0]["image"], row["source_image"]
            )
            with (
                Image.open(root / row["source_image"]) as source,
                Image.open(root / row["target_image"]) as target,
            ):
                self.assertEqual(source.size, target.size)
                self.assertEqual(source.size, (105, 71))
        self.assertEqual(
            list(records(root / "provenance.jsonl"))[0]["generator"]["api_request_id"],
            "fixture-image-id",
        )
        decisions = self.root / "human.csv"
        decisions.write_text("task_id,decision\n00000,reject\n00001,accept\n")
        revised = self.root / "curated"
        export(self.args.work_dir, revised, decisions)
        trace = list(records(revised / "provenance.jsonl"))
        self.assertEqual(
            [(r["task_id"], r["id"], r["human_decision"]) for r in trace],
            [("00001", "00000", "accept")],
        )
        with self.assertRaises(FileExistsError):
            export(self.args.work_dir, root, decisions)
        decisions.write_text("task_id,decision\n00000,accept\n")
        with self.assertRaises(ValueError):
            export(self.args.work_dir, self.root / "partial", decisions)

    def test_existing_manifest_and_invalidated_cache(self):
        self.args.sources = None
        self.args.image_root = self.photos
        self.args.manifest = self.root / "requests.jsonl"
        row = {
            "source_image": "photo.png",
            "target_emotion": "calm",
            "user_input": "Keep the garden peaceful.",
            "split": "test",
        }
        self.args.manifest.write_text(json.dumps(row) + "\n")
        generate(self.args, self.api)
        export(self.args.work_dir, self.args.output)
        item = next(records(self.args.output / "splits/test.jsonl"))
        self.assertEqual(item["user_input"], row["user_input"])
        self.args.manifest.write_text(
            json.dumps({**row, "user_input": "A changed request."}) + "\n"
        )
        with self.assertRaisesRegex(ValueError, "Inputs or settings changed"):
            generate(self.args, self.api)
        self.assertEqual(self.edit_calls, 1)
        self.args.manifest.write_text(
            json.dumps(row) + "\n" + json.dumps({**row, "split": "train"}) + "\n"
        )
        with self.assertRaisesRegex(ValueError, "conflicting source split"):
            generate(self.args, self.api)

    def test_canvas_and_official_origin(self):
        for size in [(21, 180), (500, 40), (191, 191)]:
            canvas, box = edit_canvas(Image.new("RGB", size))
            self.assertEqual((canvas.width % 16, canvas.height % 16), (0, 0))
            self.assertLessEqual(max(canvas.size), 3 * min(canvas.size))
            self.assertGreater(box[2] - box[0], 0)
            self.assertGreater(box[3] - box[1], 0)
        with patch.dict(
            "os.environ",
            {
                "OPENAI_API_KEY": "offline-fixture",
                "OPENAI_BASE_URL": "https://example.invalid",
            },
        ):
            client = OfficialAPI().client
            self.assertEqual(str(client.base_url).rstrip("/"), OFFICIAL_BASE)
            client.close()


if __name__ == "__main__":
    unittest.main()
