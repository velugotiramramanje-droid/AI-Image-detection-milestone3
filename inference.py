"""CPU-only CIFAKE MobileNetV2 inference matching Milestone 2 exactly.

Model inputs are already decoded Pillow images. The model and preprocessing
configuration must come from the exported Milestone 2 artifacts.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "best_mobilenetv2.pt"
DEFAULT_CONFIG_PATH = BASE_DIR / "models" / "model_config.json"


class ImagePredictor:
    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        config_path: str | Path = DEFAULT_CONFIG_PATH,
    ) -> None:
        model_path = Path(model_path)
        config_path = Path(config_path)
        if not model_path.is_file() or not config_path.is_file():
            raise FileNotFoundError(
                "Missing exported model. Copy best_mobilenetv2.pt and "
                "model_config.json from Milestone 2 into the models/ directory."
            )
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        cfg = self.config
        if cfg.get("architecture") != "mobilenet_v2" or cfg.get("num_classes") != 2:
            raise ValueError("Unsupported model configuration: expected 2-class MobileNetV2")
        if cfg.get("labels") != ["REAL", "FAKE"] or cfg.get("class_to_idx") != {"REAL": 0, "FAKE": 1}:
            raise ValueError("The model labels do not match Milestone 2 (REAL=0, FAKE=1)")
        if cfg.get("resize_interpolation") != "bilinear" or cfg.get("antialias") is not True:
            raise ValueError("Preprocessing differs from Milestone 2")
        if len(cfg["mean"]) != 3 or len(cfg["std"]) != 3:
            raise ValueError("Expected 3-channel mean and std")
        if any(s <= 0 for s in cfg["std"]):
            raise ValueError("Normalisation std must be positive")
        self.threshold = float(cfg["threshold"])
        size = int(cfg["image_size"])
        if not (32 <= size <= 512):
            raise ValueError("Unexpected image size")
        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    (size, size),
                    interpolation=transforms.InterpolationMode.BILINEAR,
                    antialias=True,
                ),
                transforms.ToTensor(),
                transforms.Normalize(cfg["mean"], cfg["std"]),
            ]
        )
        model = models.mobilenet_v2(weights=None)  # no internet or ImageNet download
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
        state = torch.load(model_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        self.model = model.cpu().eval()

    def predict(self, image: Image.Image) -> dict:
        start = time.perf_counter()
        tensor = self.transform(image.convert("RGB")).unsqueeze(0)
        with torch.inference_mode():
            probs = self.model(tensor).softmax(dim=1)[0]
        probability_fake = float(probs[1].item())
        # Milestone 2 used strict `> 0.5`; never use `>=` here.
        predicted_label = "FAKE" if probability_fake > self.threshold else "REAL"
        confidence = probability_fake if predicted_label == "FAKE" else (1 - probability_fake)
        elapsed_ms = (time.perf_counter() - start) * 1000
        return {
            "prediction": predicted_label,
            "confidence": confidence,
            "p_real": 1 - probability_fake,
            "p_fake": probability_fake,
            "elapsed_ms": elapsed_ms,
            "model": self.config.get("configuration", "MobileNetV2"),
        }
