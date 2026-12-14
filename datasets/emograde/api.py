"""Official OpenAI vision planning, source-conditioned edits, and pair review."""

import base64
import json
from io import BytesIO
from typing import TypeVar

from openai import OpenAI
from PIL import Image
from pydantic import BaseModel, ConfigDict, field_validator

IMAGE_MODEL = "gpt-image-2"
DEFAULT_VISION_MODEL = "gpt-4.1"
OFFICIAL_BASE = "https://api.openai.com/v1"


class Object(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)

    @field_validator("*", mode="after")
    @classmethod
    def nonempty(cls, value):
        if isinstance(value, str) and not value:
            raise ValueError("Expected a non-empty string")
        return value


class Intent(Object):
    emotion: str
    request: str


class Scene(Object):
    description: str
    preserve: str
    positive: Intent
    negative: Intent


class Plan(Object):
    emotion_text: str
    instructions: str


class Review(Object):
    content_preserved: bool
    photographic_quality: bool
    request_satisfied: bool
    reason: str


T = TypeVar("T", bound=Object)


def preview(image: Image.Image) -> dict:
    thumb = image.copy()
    thumb.thumbnail((768, 768), Image.Resampling.LANCZOS)
    stream = BytesIO()
    thumb.save(stream, format="JPEG", quality=90)
    encoded = base64.b64encode(stream.getvalue()).decode("ascii")
    return {"type": "input_image", "image_url": "data:image/jpeg;base64," + encoded}


class OfficialAPI:
    def __init__(
        self, vision_model=DEFAULT_VISION_MODEL, quality="medium", client=None
    ):
        self.client = client or OpenAI(
            base_url=OFFICIAL_BASE, timeout=600.0, max_retries=2
        )
        self.vision_model = vision_model
        self.quality = quality

    def structured(self, schema: type[T], context: dict, images: list) -> T:
        content = [
            {
                "type": "input_text",
                "text": json.dumps(
                    {"task": schema.__name__, **context}, ensure_ascii=False
                ),
            }
        ]
        content.extend(preview(image) for image in images)
        response = self.client.responses.create(
            model=self.vision_model,
            input=[{"role": "user", "content": content}],
            text={
                "format": {
                    "type": "json_schema",
                    "name": schema.__name__,
                    "strict": True,
                    "schema": schema.model_json_schema(),
                }
            },
            store=False,
        )
        if response.status != "completed" or not response.output_text:
            raise ValueError(
                f"Incomplete or refused {schema.__name__} response ({response.id})"
            )
        return schema.model_validate_json(response.output_text)

    def analyze(self, source, vocabulary):
        return self.structured(
            Scene,
            vocabulary,
            [source],
        )

    def plan(self, source, scene, emotion, request, cards):
        return self.structured(
            Plan,
            {
                "scene": scene.description,
                "preserve": scene.preserve,
                "emotion": emotion,
                "request": request,
                "knowledge": cards,
            },
            [source],
        )

    def edit(self, canvas, prompt):
        stream = BytesIO()
        canvas.save(stream, format="JPEG", quality=97, subsampling=0)
        width, height = canvas.size
        response = self.client.images.edit(
            model=IMAGE_MODEL,
            image=("source.jpg", stream.getvalue(), "image/jpeg"),
            prompt=prompt,
            n=1,
            size=f"{width}x{height}",
            quality=self.quality,
            output_format="png",
        )
        if not response.data or not response.data[0].b64_json:
            raise ValueError("The Images API returned no base64 image")
        raw = base64.b64decode(response.data[0].b64_json, validate=True)
        with Image.open(BytesIO(raw)) as image:
            if image.format != "PNG" or image.size != canvas.size:
                raise ValueError(
                    f"Unexpected image edit result: {image.format}, {image.size}"
                )
            return image.convert("RGB"), getattr(response, "_request_id", None)

    def review(self, source, target, request, scene):
        return self.structured(
            Review,
            {
                "request": request,
                "preserve": scene.preserve,
                "image_order": ["source", "candidate"],
            },
            [source, target],
        )
