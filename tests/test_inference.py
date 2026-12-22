import io
import json
import math
from pathlib import Path

import pytest
import torch
from PIL import Image

from inference import efficientnetb0, mobilenetv2, yolov8


ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES_PATH = ROOT / "data" / "class_names.json"
PLANT_INFO_PATH = ROOT / "data" / "plant_info.json"

BACKENDS = [
    ("MobileNetV2", mobilenetv2, ROOT / "models" / "mobilenetv2" / "best_model.pt"),
    (
        "EfficientNetB0",
        efficientnetb0,
        ROOT / "models" / "efficientnetb0" / "best_model.pt",
    ),
    ("YOLOv8n-cls", yolov8, ROOT / "models" / "yolov8n_cls" / "best_model.pt"),
]


def load_classes() -> list[str]:
    mapping = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    return [name for name, _ in sorted(mapping.items(), key=lambda item: item[1])]


@pytest.mark.parametrize(("name", "backend", "checkpoint"), BACKENDS)
def test_checkpoint_load_and_cpu_prediction_smoke(name, backend, checkpoint):
    class_names = load_classes()
    model = backend.load_model(checkpoint, class_names)
    sample = Image.new("RGB", (192, 128), (72, 131, 46))

    predictions = backend.predict_image(sample, model, class_names, top_k=3)

    assert len(predictions) == 3, name
    assert all(item["class_name"] in class_names for item in predictions)
    assert all(
        math.isfinite(item["score"]) and 0 <= item["score"] <= 1
        for item in predictions
    )
    assert all(
        predictions[index]["score"] >= predictions[index + 1]["score"]
        for index in range(len(predictions) - 1)
    )
    top_one = backend.predict_image(sample, model, class_names, top_k=1)
    assert len(top_one) == 1
    assert top_one[0] == predictions[0]
    if name != "YOLOv8n-cls":
        assert all(parameter.device.type == "cpu" for parameter in model.parameters())


@pytest.mark.parametrize(
    ("backend", "checkpoint"),
    [(backend, checkpoint) for _, backend, checkpoint in BACKENDS],
)
def test_missing_checkpoint_fails_clearly(backend, checkpoint):
    with pytest.raises(FileNotFoundError):
        backend.load_model(checkpoint.with_name("missing_checkpoint.pt"), load_classes())


def test_class_order_is_contiguous_and_plant_data_covers_or_flags_missing_class():
    class_names = load_classes()
    plant_info = json.loads(PLANT_INFO_PATH.read_text(encoding="utf-8"))
    aliases = {
        "Crop": "crop",
        "Weed": "weed",
        "Kamakasturi": "kamakasturi",
        "Palak_Spinach": "Palak(Spinach)",
    }

    assert len(class_names) == 26
    mapping = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    assert sorted(mapping.values()) == list(range(26))
    missing = [
        name for name in class_names if aliases.get(name, name) not in plant_info
    ]
    assert missing == []


def test_krishna_tulasi_information_is_verified_and_complete():
    plant_info = json.loads(PLANT_INFO_PATH.read_text(encoding="utf-8"))
    details = plant_info["Krishna_Tulasi"]

    assert details["common_name"] == "Krishna Tulasi (Krishna Tulsi / Shyam Tulsi)"
    assert details["scientific_name"].startswith("Ocimum tenuiflorum L.")
    assert details["family"] == "Lamiaceae"
    assert details["category"] == "medicinal"
    assert all(details[field] for field in (
        "description", "medicinal_use", "cultivation", "toxicity_or_safety_note"
    ))
    assert len(details["sources"]) >= 3
    assert all(source["name"] and source["url"].startswith("https://") for source in details["sources"])


def test_all_frozen_classes_resolve_in_both_languages_without_errors():
    from app import localized_plant_details

    class_names = load_classes()
    plant_info = json.loads(PLANT_INFO_PATH.read_text(encoding="utf-8"))
    for class_name in class_names:
        for language in ("en", "kn"):
            details, fallback = localized_plant_details(class_name, plant_info, language)
            assert details.get("common_name")
            assert details.get("scientific_name")
            assert not fallback
            if language == "kn":
                record_key = aliases_for_tests().get(class_name, class_name)
                source = plant_info[record_key]
                trans = source["translations"]["kn"]
                english_fields = set(source) - {"translations", "image_reference"}
                assert english_fields <= set(trans)
                assert english_fields <= set(source["translations"]["en"])
                assert trans["scientific_name"] == source["scientific_name"]


def aliases_for_tests():
    return {
        "Crop": "crop",
        "Weed": "weed",
        "Kamakasturi": "kamakasturi",
        "Palak_Spinach": "Palak(Spinach)",
    }


def test_kannada_fallback_remains_for_unmapped_information():
    from app import localized_plant_details

    details, fallback = localized_plant_details("Future_Class", {}, "kn")
    assert fallback
    assert details["scientific_name"] == "Not yet verified"
    assert details["description"]


@pytest.mark.parametrize(("name", "backend", "checkpoint"), BACKENDS[:2])
def test_preprocessing_produces_rgb_batch(name, backend, checkpoint):
    del checkpoint
    preview, tensor = backend.prepare_image(
        Image.new("RGBA", (48, 96), (255, 0, 0, 128))
    )

    assert preview.mode == "RGB"
    assert preview.size == (224, 224)
    assert tensor.shape == (1, 3, 224, 224)
    assert torch.isfinite(tensor).all()


class FakeUpload:
    def __init__(self, name: str, content: bytes):
        self.name = name
        self._content = content

    def getvalue(self) -> bytes:
        return self._content


@pytest.mark.parametrize("extension", [".jpg", ".jpeg", ".png", ".webp"])
def test_uploaded_supported_image_formats(extension):
    from app import validate_uploaded_image

    stream = io.BytesIO()
    image = Image.new("RGB", (32, 24), (10, 120, 45))
    formats = {
        ".jpg": "JPEG",
        ".jpeg": "JPEG",
        ".png": "PNG",
        ".webp": "WEBP",
    }
    image.save(stream, format=formats[extension])

    validated, content = validate_uploaded_image(
        FakeUpload(f"sample{extension}", stream.getvalue())
    )

    assert validated.mode == "RGB"
    assert validated.size == (32, 24)
    assert content == stream.getvalue()


@pytest.mark.parametrize(
    ("filename", "content", "message"),
    [
        ("bad.jpg", b"not an image", "couldn’t read"),
        ("bad.gif", b"not an image", "Choose a JPG"),
    ],
)
def test_invalid_uploaded_image_is_rejected(filename, content, message):
    from app import validate_uploaded_image

    with pytest.raises(ValueError, match=message):
        validate_uploaded_image(FakeUpload(filename, content))


def test_oversized_uploaded_image_is_rejected():
    from app import MAX_IMAGE_SIZE_BYTES, validate_uploaded_image

    content = b"x" * (MAX_IMAGE_SIZE_BYTES + 1)
    with pytest.raises(ValueError, match="10 MB limit"):
        validate_uploaded_image(FakeUpload("large.jpg", content))
