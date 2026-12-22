"""Preprocessing, model loading, and prediction for PlantID MobileNetV2."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models


IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def prepare_image(image: Image.Image) -> tuple[Image.Image, torch.Tensor]:
    """Prepare an image using the MobileNetV2 training preprocessing."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (128, 128, 128))
    left = (IMAGE_SIZE - image.width) // 2
    top = (IMAGE_SIZE - image.height) // 2
    canvas.paste(image, (left, top))

    array = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    tensor = (tensor - mean) / std

    return canvas, tensor


def load_model(model_path: str | Path, class_names: Sequence[str]) -> nn.Module:
    """Load a strict MobileNetV2 checkpoint against the frozen class order."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}\n"
            "Place best_model.pt inside the project's models/ folder."
        )

    expected_classes = list(class_names)
    if len(expected_classes) != 26 or len(set(expected_classes)) != 26:
        raise ValueError("MobileNetV2 requires the frozen 26-class mapping.")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)

    if checkpoint.get("class_names") != expected_classes:
        raise ValueError(
            "Class order mismatch between best_model.pt and class_names.json. "
            "Use the class_names.json from the same MobileNetV2 training run."
        )

    if checkpoint.get("model_name") != "mobilenetv2":
        raise ValueError(
            f"Expected a MobileNetV2 checkpoint, got: "
            f"{checkpoint.get('model_name')}"
        )

    if int(checkpoint.get("num_classes", -1)) != len(expected_classes):
        raise ValueError("Checkpoint output count does not match class mapping.")

    model = models.mobilenet_v2(weights=None)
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
    """Return the highest scoring classes from a single-image prediction."""
    if len(class_names) != 26 or len(set(class_names)) != 26:
        raise ValueError("MobileNetV2 prediction requires 26 unique class names.")
    if not 1 <= int(top_k) <= len(class_names):
        raise ValueError("top_k must be between 1 and 26.")

    _, input_tensor = prepare_image(image)

    with torch.inference_mode():
        logits = model(input_tensor)
        if logits.ndim != 2 or logits.shape != (1, len(class_names)):
            raise ValueError(
                "MobileNetV2 output does not match the single-image class mapping."
            )
        scores = torch.softmax(logits, dim=1)[0].cpu().numpy()

    top_indices = np.argsort(scores)[::-1][: int(top_k)]
    return [
        {"class_name": class_names[int(index)], "score": float(scores[index])}
        for index in top_indices
    ]
