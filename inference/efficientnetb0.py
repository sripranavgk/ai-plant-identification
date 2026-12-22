"""Preprocessing, model loading, and prediction for PlantID EfficientNetB0."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms


IMAGE_SIZE = 224
PADDING_COLOR = (128, 128, 128)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "efficientnetb0" / "best_model.pt"
CONFIG_PATH = PROJECT_ROOT / "models" / "efficientnetb0" / "experiment_config.json"

_TO_TENSOR_AND_NORMALIZE = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)


def is_available() -> bool:
    """Return whether the selected checkpoint is included in this deployment."""
    return CHECKPOINT_PATH.is_file()


def prepare_image(image: Image.Image) -> tuple[Image.Image, torch.Tensor]:
    """Prepare RGB input at 224px, then apply the training ToTensor/Normalize."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), PADDING_COLOR)
    left = (IMAGE_SIZE - image.width) // 2
    top = (IMAGE_SIZE - image.height) // 2
    canvas.paste(image, (left, top))

    tensor = _TO_TENSOR_AND_NORMALIZE(canvas).unsqueeze(0)
    return canvas, tensor


def load_model(
    model_path: str | Path,
    class_names: Sequence[str],
) -> nn.Module:
    """Load the verified EfficientNetB0 checkpoint with strict class checks."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"EfficientNetB0 checkpoint not found: {model_path}")

    expected_classes = list(class_names)
    if len(expected_classes) != 26 or len(set(expected_classes)) != 26:
        raise ValueError("EfficientNetB0 requires the frozen 26-class mapping.")

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    if checkpoint.get("model_name") != "efficientnetb0":
        raise ValueError(
            "Expected an EfficientNetB0 checkpoint, got "
            f"{checkpoint.get('model_name')!r}."
        )
    if checkpoint.get("class_names") != expected_classes:
        raise ValueError(
            "Class order mismatch between EfficientNetB0 checkpoint and "
            "data/class_names.json."
        )
    if int(checkpoint.get("num_classes", -1)) != len(expected_classes):
        raise ValueError("EfficientNetB0 output count does not match the class mapping.")

    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features, len(expected_classes)
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model


def predict_image(
    image: Image.Image,
    model: nn.Module,
    class_names: Sequence[str],
    top_k: int = 3,
) -> list[dict[str, float | str]]:
    """Return top classes and softmax scores using the shared PlantID format."""
    if not 1 <= int(top_k) <= 26:
        raise ValueError("top_k must be between 1 and 26.")
    if len(class_names) != 26:
        raise ValueError("EfficientNetB0 prediction requires 26 class names.")

    _, input_tensor = prepare_image(image)
    with torch.inference_mode():
        logits = model(input_tensor)
        if logits.ndim != 2 or logits.shape != (1, len(class_names)):
            raise ValueError("EfficientNetB0 output does not match the 26-class mapping.")
        scores = torch.softmax(logits, dim=1)[0].cpu().numpy()

    top_indices = np.argsort(scores)[::-1][: int(top_k)]
    return [
        {"class_name": class_names[int(index)], "score": float(scores[index])}
        for index in top_indices
    ]
