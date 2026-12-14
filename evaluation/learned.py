"""Optional metric backends. Load only the networks selected by the caller."""

import importlib
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from .metrics import emotion_divergence

EMOTIONS = (
    "amusement",
    "anger",
    "awe",
    "contentment",
    "disgust",
    "excitement",
    "fear",
    "sadness",
    "neutral",
)


def load_state(path):
    return torch.load(path, map_location="cpu", weights_only=True)


class EmotionScorer:
    def __init__(self, module_name, device):
        package = importlib.import_module(module_name)
        self.device = device
        self.model = package.model.to(device).eval()
        if device.type == "cpu":
            self.model.float()
        tokens = package.tokenizer(
            [f"This picture conveys a sense of {emotion}" for emotion in EMOTIONS],
            context_length=57,
        ).to(device)
        with torch.inference_mode():
            text = self.model.encode_text(tokens, use_emotion=True)
            self.text = F.normalize(text, dim=-1)

    def logits(self, images):
        values = F.interpolate(
            images.float(), size=(224, 224), mode="bicubic", align_corners=False
        )
        mean = values.new_tensor((0.48145466, 0.4578275, 0.40821073))[
            None, :, None, None
        ]
        std = values.new_tensor((0.26862954, 0.26130258, 0.27577711))[
            None, :, None, None
        ]
        values = (values - mean) / std
        cuda = self.device.type == "cuda"
        context = (
            torch.autocast("cuda", dtype=torch.bfloat16) if cuda else nullcontext()
        )
        with context:
            features = self.model.encode_image(
                values.half() if cuda else values, use_emotion=True
            )
            features = F.normalize(features, dim=-1)
            scores = (self.model.logit_scale.exp() * features) @ self.text.T
        return scores.float().cpu().numpy()


def normalized_vgg():
    layers = [nn.Conv2d(3, 3, 1)]
    channels = 3
    for i, (out, depth) in enumerate(((64, 2), (128, 2), (256, 4), (512, 4), (512, 4))):
        if i:
            layers.append(nn.MaxPool2d(2, stride=2, ceil_mode=True))
        for _ in range(depth):
            layers.extend(
                (nn.ReflectionPad2d(1), nn.Conv2d(channels, out, 3), nn.ReLU())
            )
            channels = out
    return nn.Sequential(*layers)


class SentimentScorer(nn.Module):
    """AIF sentiment vectors with the paired target as the reference."""

    def __init__(self, root):
        super().__init__()
        self.vgg = normalized_vgg()
        self.vgg.load_state_dict(load_state(root / "vgg_normalised.pth"))
        self.projections = nn.ModuleList()
        for i, channels in enumerate((64, 128, 256, 512, 512), 1):
            layer = nn.Conv2d(channels, 16, 1)
            layer.load_state_dict(load_state(root / f"SV_{i}.pth"))
            self.projections.append(layer)

    def forward(self, image):
        descriptors = []
        for i, layer in enumerate(self.vgg):
            image = layer(image)
            if i in (3, 10, 17, 30, 43):
                f = self.projections[len(descriptors)](image).flatten(2)
                gram = f.bmm(f.transpose(1, 2)).flatten(1)
                descriptors.append(F.normalize(gram, dim=1))
            if len(descriptors) == 5:
                break
        return torch.stack(descriptors, dim=1)


class AestheticScorer:
    def __init__(self, root, device):
        from transformers import CLIPModel, CLIPProcessor

        clip = root / "clip-vit-large-patch14"
        self.processor = CLIPProcessor.from_pretrained(str(clip), local_files_only=True)
        self.encoder = (
            CLIPModel.from_pretrained(str(clip), local_files_only=True)
            .float()
            .to(device)
            .eval()
        )
        self.device = device
        self.head = nn.Sequential(
            nn.Linear(768, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )
        state = load_state(root / "sac+logos+ava1-l14-linearMSE.pth")
        self.head.load_state_dict(
            {k.removeprefix("layers."): v for k, v in state.items()}
        )
        self.head.to(device).eval()

    def __call__(self, paths):
        images = []
        for path in paths:
            with Image.open(path) as im:
                images.append(im.convert("RGB"))
        pixels = self.processor(images=images, return_tensors="pt")["pixel_values"].to(
            self.device
        )
        embedding = self.encoder.get_image_features(pixel_values=pixels)
        if not isinstance(embedding, torch.Tensor):
            embedding = embedding.pooler_output
        return self.head(F.normalize(embedding.float(), dim=-1)).flatten()


class Networks:
    def __init__(self, metrics, root, device, emotion_module):
        self.metrics = set(metrics)
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA unavailable. Set --device cpu or install a CUDA-enabled PyTorch build."
            )
        if self.metrics.intersection({"EmoKL", "EmoJS"}):
            self.emotion = EmotionScorer(emotion_module, self.device)
        if "LPIPS" in self.metrics:
            import lpips

            self.lpips = lpips.LPIPS(net="alex", version="0.1").eval().to(self.device)
        if "DISTS" in self.metrics:
            import DISTS_pytorch
            from DISTS_pytorch import DISTS

            weights = Path(root) / "DISTS.pt"
            if not weights.is_file():
                weights = Path(DISTS_pytorch.__file__).resolve().parent / "weights.pt"
            state = load_state(weights)
            self.dists = DISTS(load_weights=False).eval()
            with torch.no_grad():
                self.dists.alpha.copy_(state["alpha"])
                self.dists.beta.copy_(state["beta"])
            self.dists.to(self.device)
        if "GMSD" in self.metrics:
            import piq

            self.gmsd = piq.gmsd
        if "SG-adapt" in self.metrics:
            self.sentiment = SentimentScorer(Path(root) / "aif").to(self.device).eval()
        if "LAION" in self.metrics:
            self.aesthetic = AestheticScorer(Path(root), self.device)

    @torch.inference_mode()
    def score(self, outputs, targets, paths):
        def tensor(images):
            return (
                torch.from_numpy(np.stack(images))
                .permute(0, 3, 1, 2)
                .contiguous()
                .to(self.device)
            )

        x, y = tensor(outputs), tensor(targets)
        scores = {}
        if self.metrics.intersection({"EmoKL", "EmoJS"}):
            scores.update(
                emotion_divergence(self.emotion.logits(y), self.emotion.logits(x))
            )
        if "SG-adapt" in self.metrics:
            scores["SG-adapt"] = (self.sentiment(x) - self.sentiment(y)).norm(
                dim=-1
            ).mean(1) * 1000
        if "LPIPS" in self.metrics:
            scores["LPIPS"] = self.lpips(x * 2 - 1, y * 2 - 1)
        if "DISTS" in self.metrics:
            scores["DISTS"] = self.dists(x, y)
        if "GMSD" in self.metrics:
            scores["GMSD"] = self.gmsd(x, y, data_range=1.0, reduction="none")
        if "LAION" in self.metrics:
            scores["LAION"] = self.aesthetic(paths)
        results = {}
        for name, scores_batch in scores.items():
            if name not in self.metrics:
                continue
            if torch.is_tensor(scores_batch):
                scores_batch = scores_batch.float().cpu().numpy()
            numbers = np.asarray(scores_batch).reshape(-1)
            if len(numbers) != len(paths):
                raise ValueError(f"Invalid {name} output shape")
            results[name] = numbers.tolist()
        return results
