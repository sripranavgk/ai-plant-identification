"""Direct CPU inference for the selected PlantID YOLOv8n-cls checkpoint."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from typing import Sequence

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "yolov8n_cls" / "best_model.pt"
IMAGE_SIZE = 224


def _ordered_names(names) -> list[str]:
    if isinstance(names, dict):
        return [str(names[index]) for index in range(len(names))]
    return [str(name) for name in names]


def is_available() -> bool:
    """Report availability without importing/loading the model at app startup."""
    return CHECKPOINT_PATH.is_file() and find_spec("ultralytics") is not None


def load_model(
    model_path: str | Path,
    class_names: Sequence[str],
):
    """Load the checkpoint and verify its task and exact frozen class order."""
    checkpoint_path = Path(model_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"YOLO checkpoint not found: {checkpoint_path}")

    expected_names = list(class_names)
    if len(expected_names) != 26 or len(set(expected_names)) != 26:
        raise ValueError("YOLO inference requires the frozen 26-class mapping.")

    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError(
            "YOLO inference requires the pinned Ultralytics dependency in this environment."
        ) from error

    model = YOLO(str(checkpoint_path))
    if model.task != "classify":
        raise ValueError(f"Expected a classification checkpoint, got task={model.task!r}.")

    model_names = _ordered_names(model.names)
    if model_names != expected_names:
        raise ValueError(
            "YOLO checkpoint class order does not match data/class_names.json."
        )

    # The checkpoint's stored Ultralytics classifier transforms are used by
    # model.predict; do not replace them with PlantID's torchvision transforms.
    if getattr(model.model, "transforms", None) is None:
        raise ValueError("The YOLO checkpoint does not expose its stored inference transforms.")
    return model


def predict_image(
    image: Image.Image,
    model,
    class_names: Sequence[str],
    top_k: int = 3,
) -> list[dict[str, float | str]]:
    """Predict with Ultralytics' checkpoint-specific classification pipeline."""
    if not 1 <= int(top_k) <= 3:
        raise ValueError("top_k must be between 1 and 3.")
    if len(class_names) != 26:
        raise ValueError("YOLO inference requires exactly 26 class names.")

    model_names = _ordered_names(model.names)
    if model_names != list(class_names):
        raise ValueError("YOLO model class order differs from the requested class mapping.")

    # Ultralytics applies the saved classification resize/crop, tensor
    # conversion, and normalization through the model's own predictor.
    result = model.predict(
        source=image.convert("RGB"),
        imgsz=IMAGE_SIZE,
        device="cpu",
        verbose=False,
    )[0]
    if result.probs is None:
        raise RuntimeError("YOLO returned no classification probabilities.")

    probabilities = result.probs
    indices = probabilities.top5[: int(top_k)]
    scores = probabilities.top5conf[: int(top_k)].tolist()
    return [
        {"class_name": class_names[int(index)], "score": float(score)}
        for index, score in zip(indices, scores)
    ]
