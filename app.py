"""
PlantID - Streamlit application
MobileNetV2 image-classification inference + plant information.

Expected project layout:
PlantID/
├── app.py
├── models/
│   └── best_model.pt
├── data/
│   ├── class_names.json
│   └── plant_info.json
└── requirements.txt

Run from the PlantID project root:
    streamlit run app.py
"""

from __future__ import annotations

import json
import hashlib
import io
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image, ImageOps

from inference import efficientnetb0, mobilenetv2, yolov8


# ---------------------------------------------------------------------
# App configuration and paths
# ---------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "mobilenetv2" / "best_model.pt"
CLASS_NAMES_PATH = ROOT_DIR / "data" / "class_names.json"
PLANT_INFO_PATH = ROOT_DIR / "data" / "plant_info.json"

# This is a provisional display threshold, not a calibrated probability
# threshold. Replace it only after threshold selection on validation data.
PROVISIONAL_CONFIDENCE_THRESHOLD = 0.60
MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024
SUPPORTED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}

st.set_page_config(
    page_title="PlantID | Plant Identification",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------

@st.cache_data
def load_class_names(path_string: str) -> list[str]:
    path = Path(path_string)
    with path.open("r", encoding="utf-8") as file:
        mapping = json.load(file)

    # class_names.json stores {"class_name": class_index}
    ordered = sorted(mapping.items(), key=lambda item: int(item[1]))
    names = [name for name, _ in ordered]

    if len(names) != 26:
        raise ValueError(f"Expected 26 classes, found {len(names)}.")
    return names


@st.cache_data
def load_plant_database(path_string: str) -> dict[str, dict[str, Any]]:
    path = Path(path_string)
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_plant_details(
    class_name: str, plant_db: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Resolve known legacy database keys without inventing botanical details."""
    aliases = {
        "Crop": "crop",
        "Weed": "weed",
        "Kamakasturi": "kamakasturi",
        "Palak_Spinach": "Palak(Spinach)",
    }
    key = aliases.get(class_name, class_name)

    if key in plant_db:
        return plant_db[key]

    # Keep an explicit verification fallback for classes without a database
    # entry; never borrow another plant's details.
    return {
        "common_name": class_name.replace("_", " "),
        "scientific_name": "Not yet verified",
        "category": "Not specified",
        "description": (
            "Plant information for this model class has not yet been "
            "verified and added to the database."
        ),
        "medicinal_use": None,
        "toxicity_or_safety_note": (
            "Identification and safety details are unavailable. Do not "
            "consume or apply this plant based on an AI prediction."
        ),
    }


PLANT_TEXT = {
    "en": {
        "category": "Category", "family": "Family", "description": "Description",
        "leaf": "Leaf characteristics", "traditional": "Traditional / informational use",
        "cultivation": "Cultivation", "precautions": "Precautions / safety",
        "sources": "Sources", "educational": "Educational information only. AI predictions are not definitive botanical identification or medical advice. Never consume or apply a plant based only on this result.",
        "fallback": "Kannada information is not available for this plant. The existing English information is shown below.",
        "pending": "Plant information for this class is pending verification.",
        "guide_title": "🌱 Plant Information", "guide_intro": "Browse the plant information currently available in the PlantID database. Information is educational and should not be treated as medical advice.",
        "prediction": "Prediction result", "scientific": "Scientific name", "plant_info": "Plant information",
        "model_score": "Model score", "top_scores": "Top model scores",
    },
    "kn": {
        "category": "ವರ್ಗ", "family": "ಕುಟುಂಬ", "description": "ವಿವರಣೆ",
        "leaf": "ಎಲೆಗಳ ಲಕ್ಷಣಗಳು", "traditional": "ಪಾರಂಪರಿಕ / ಮಾಹಿತಿ ಬಳಕೆ",
        "cultivation": "ಬೆಳೆಸುವ ವಿಧಾನ", "precautions": "ಮುನ್ನೆಚ್ಚರಿಕೆ / ಸುರಕ್ಷತೆ",
        "sources": "ಮೂಲಗಳು", "educational": "ಇದು ಶೈಕ್ಷಣಿಕ ಮಾಹಿತಿಮಾತ್ರ. AI ಊಹೆ ಸಸ್ಯದ ಖಚಿತ ಸಸ್ಯಶಾಸ್ತ್ರೀಯ ಗುರುತಲ್ಲ ಮತ್ತು ವೈದ್ಯಕೀಯ ಸಲಹೆಯೂ ಅಲ್ಲ. ಈ ಫಲಿತಾಂಶವೊಂದರ ಆಧಾರದ ಮೇಲೆ ಸಸ್ಯವನ್ನು ಸೇವಿಸಬೇಡಿ ಅಥವಾ ದೇಹಕ್ಕೆ ಹಚ್ಚಬೇಡಿ.",
        "fallback": "ಈ ಸಸ್ಯದ ಕನ್ನಡ ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ. ಕೆಳಗೆ ಲಭ್ಯವಿರುವ ಇಂಗ್ಲಿಷ್ ಮಾಹಿತಿಯನ್ನು ತೋರಿಸಲಾಗಿದೆ.",
        "pending": "ಈ ವರ್ಗದ ಸಸ್ಯ ಮಾಹಿತಿ ಪರಿಶೀಲನೆ ಬಾಕಿಯಿದೆ.",
        "guide_title": "🌱 ಸಸ್ಯ ಮಾಹಿತಿ", "guide_intro": "PlantID ದತ್ತಸಂಚಯದಲ್ಲಿರುವ ಸಸ್ಯ ಮಾಹಿತಿಯನ್ನು ಇಲ್ಲಿ ವೀಕ್ಷಿಸಿ. ಈ ಮಾಹಿತಿ ಶೈಕ್ಷಣಿಕ ಉದ್ದೇಶಕ್ಕಷ್ಟೇ; ಇದನ್ನು ವೈದ್ಯಕೀಯ ಸಲಹೆಯಾಗಿ ಪರಿಗಣಿಸಬೇಡಿ.",
        "prediction": "ಗುರುತಿಸುವಿಕೆ ಫಲಿತಾಂಶ", "scientific": "ಸಸ್ಯಶಾಸ್ತ್ರೀಯ ಹೆಸರು", "plant_info": "ಸಸ್ಯ ಮಾಹಿತಿ",
        "model_score": "ಮಾದರಿಯ ಅಂಕ", "top_scores": "ಮಾದರಿಯ ಪ್ರಮುಖ ಅಂಕಗಳು",
    },
}


def current_language() -> str:
    return st.session_state.get("plantid_language", "en")


def localized_plant_details(
    class_name: str, plant_db: dict[str, dict[str, Any]], language: str | None = None
) -> tuple[dict[str, Any], bool]:
    """Return English-root details merged with available language overrides."""
    language = language or current_language()
    details = get_plant_details(class_name, plant_db)
    if not isinstance(details, dict):
        details = {}
    translations = details.get("translations") or {}
    if language == "en":
        english = translations.get("en") or {}
        return {**details, **english}, False

    translated = translations.get(language)
    if not isinstance(translated, dict):
        return details, True

    display = {**details, **translated}
    display_fields = (
        "common_name", "scientific_name", "family", "category", "description",
        "leaf_characteristics", "medicinal_use", "cultivation",
        "toxicity_or_safety_note", "sources",
    )
    has_fallback_fields = any(
        details.get(field) is not None and translated.get(field) is None
        for field in display_fields
    )
    return display, has_fallback_fields


# ---------------------------------------------------------------------
# MobileNetV2 inference integration
# ---------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading PlantID model...")
def load_mobilenet_model(model_path_string: str, class_names: tuple[str, ...]):
    """Cache the backend model resource for Streamlit reruns."""
    return mobilenetv2.load_model(model_path_string, class_names)


@st.cache_resource(show_spinner="Loading EfficientNetB0...")
def load_efficientnet_model(model_path_string: str, class_names: tuple[str, ...]):
    """Cache the EfficientNetB0 model resource across Streamlit reruns."""
    return efficientnetb0.load_model(model_path_string, class_names)


@st.cache_resource(show_spinner="Loading YOLOv8n-cls...")
def load_yolo_model(model_path_string: str, class_names: tuple[str, ...]):
    """Load and cache the verified YOLO checkpoint in the app environment."""
    return yolov8.load_model(model_path_string, class_names)


def clear_prediction_result() -> None:
    """Discard a prior result when the selected inference model changes."""
    st.session_state.pop("plantid_result", None)


# ---------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------

def inject_app_styles():
    """Apply the dark, botanical visual treatment without replacing widgets."""
    st.markdown(
        """
        <style>
        :root {
            --plantid-ink: #f4f7f5;
            --plantid-muted: #a7b7b4;
            --plantid-mint: #57e3bd;
            --plantid-deep: #071816;
            --plantid-line: rgba(186, 226, 214, .14);
        }
        .stApp {
            color: var(--plantid-ink);
            background:
              radial-gradient(ellipse at 12% 7%, rgba(33, 107, 87, .20), transparent 36%),
              radial-gradient(ellipse at 92% 20%, rgba(20, 85, 83, .19), transparent 34%),
              linear-gradient(145deg, #071310 0%, #091a1d 52%, #071213 100%);
        }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stMainBlockContainer"] {
            max-width: 1120px;
            padding-top: 1.6rem;
            padding-bottom: 4rem;
        }
        h1, h2, h3, h4 { color: var(--plantid-ink); letter-spacing: -.025em; }
        p, label, [data-testid="stCaptionContainer"] { color: var(--plantid-muted); }
        div[data-testid="stRadio"] > label { display: none; }
        div[data-testid="stRadio"] [role="radiogroup"] {
            gap: .35rem; padding: .3rem; border-radius: 999px;
            border: 1px solid var(--plantid-line); background: rgba(5, 18, 17, .65);
            width: fit-content;
        }
        div[data-testid="stRadio"] [role="radio"] { border-radius: 999px; }
        [data-testid="stFileUploaderDropzone"] {
            min-height: 118px; border-radius: 18px !important;
            border: 1px dashed rgba(101, 230, 192, .48) !important;
            background: linear-gradient(120deg, rgba(37, 113, 91, .22), rgba(18, 52, 50, .55)) !important;
            transition: border-color .18s ease, background .18s ease, transform .18s ease;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: rgba(119, 255, 216, .88) !important;
            background: linear-gradient(120deg, rgba(40, 137, 107, .32), rgba(20, 65, 60, .62)) !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            border-radius: 10px !important; border: 1px solid rgba(143, 240, 211, .45) !important;
            background: rgba(10, 34, 31, .9) !important; color: #ddfff4 !important;
        }
        [data-testid="stSelectbox"], [data-testid="stMultiSelect"] { min-width: 0; }
        [data-testid="stSelectbox"] > div > div, [data-testid="stMultiSelect"] > div > div {
            background: rgba(8, 24, 23, .82); border-color: var(--plantid-line);
            border-radius: 12px;
        }
        div.stButton > button {
            min-height: 2.8rem; border-radius: 12px; transition: transform .18s ease, filter .18s ease;
        }
        div.stButton > button:hover { transform: translateY(-1px); filter: brightness(1.08); }
        div.st-key-identify_button button {
            border: 0 !important; color: #06251e !important; font-weight: 750 !important;
            background: linear-gradient(105deg, #68edc7 0%, #48d9b3 55%, #a7f3c6 100%) !important;
            box-shadow: 0 10px 28px rgba(44, 222, 174, .18);
        }
        div.st-key-identify_button button:disabled {
            opacity: 1 !important; color: rgba(6, 37, 30, .78) !important;
            background: linear-gradient(105deg, rgba(104, 237, 199, .54), rgba(72, 217, 179, .48), rgba(167, 243, 198, .54)) !important;
            box-shadow: none;
        }
        div.st-key-clear_upload button {
            min-height: 2.2rem; color: #d4e4e0; border: 1px solid var(--plantid-line);
            background: rgba(255,255,255,.035);
        }
        div[data-testid="stMetric"] {
            padding: .8rem 1rem; border-radius: 14px;
            border: 1px solid var(--plantid-line); background: rgba(5, 20, 19, .48);
        }
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: #f2cc63; font-size: clamp(1.8rem, 4vw, 2.8rem); font-weight: 750;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-color: var(--plantid-line) !important;
            background: linear-gradient(145deg, rgba(18, 42, 40, .76), rgba(9, 25, 27, .78));
            border-radius: 22px !important;
        }
        .plantid-kicker {
            color: #80f0cf; font-size: .74rem; font-weight: 800; letter-spacing: .16em;
            text-transform: uppercase;
        }
        .plantid-note { color: #9cafaa; font-size: .88rem; line-height: 1.55; }
        .plantid-brand { color: #eafff7; font-size: 1rem; font-weight: 800; letter-spacing: .04em; }
        @media (max-width: 720px) {
            [data-testid="stMainBlockContainer"] { padding: 1rem 1rem 2.5rem; }
            [data-testid="stRadio"] [role="radiogroup"] { width: 100%; justify-content: space-around; }
            [data-testid="stRadio"] label { font-size: .82rem; }
            [data-testid="stFileUploaderDropzone"] { min-height: 100px; }
            div[data-testid="stHorizontalBlock"] { flex-direction: column !important; gap: .7rem !important; }
            div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
                width: 100% !important; flex: 1 1 100% !important; min-width: 0 !important;
            }
            [data-testid="stImage"] img { max-height: 55vh; object-fit: contain; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def clear_uploaded_image():
    """Clear upload and its associated prediction before the next rerun."""
    st.session_state["plantid_input_version"] = st.session_state.get("plantid_input_version", 0) + 1
    for key in ("plantid_image_bytes", "plantid_image_name", "plantid_image_id", "plantid_result"):
        st.session_state.pop(key, None)


def class_category(class_name: str, plant_db: dict[str, dict[str, Any]]) -> str | None:
    """Return a dataset category only when the project metadata defines it."""
    category = get_plant_details(class_name, plant_db).get("category")
    return category if category in {"crop", "weed", "medicinal"} else None


def validate_uploaded_image(uploaded_file) -> tuple[Image.Image, bytes]:
    """Validate size, extension and decodability before preview or inference."""
    image_bytes = uploaded_file.getvalue()
    if len(image_bytes) > MAX_IMAGE_SIZE_BYTES:
        raise ValueError("This image is over the 10 MB limit. Choose a smaller file.")

    extension = Path(uploaded_file.name).suffix.lower()
    if extension not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise ValueError("Choose a JPG, JPEG, PNG or WEBP image.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as check_image:
            if check_image.format not in SUPPORTED_IMAGE_FORMATS:
                raise ValueError("The file contents are not a supported image format.")
            check_image.verify()
        with Image.open(io.BytesIO(image_bytes)) as image_file:
            original = ImageOps.exif_transpose(image_file).convert("RGB")
    except (OSError, SyntaxError) as error:
        raise ValueError("We couldn’t read that image. Try another JPG, PNG or WEBP file.") from error
    return original, image_bytes


def show_plant_details(class_name: str, plant_db: dict[str, dict[str, Any]]):
    language = current_language()
    text = PLANT_TEXT[language]
    details, used_english_fallback = localized_plant_details(class_name, plant_db, language)

    if used_english_fallback:
        st.info(text["fallback"])

    st.subheader(details.get("common_name", class_name))
    st.caption(
        f"{text['scientific']}: {details.get('scientific_name', 'Not specified')}"
    )

    category = details.get("category", "Not specified")
    st.markdown(f"**{text['category']}:** {str(category).replace('_', ' ').title()}")

    family = details.get("family")
    if family:
        st.markdown(f"**{text['family']}:** {family}")

    description = details.get("description")
    if description:
        st.markdown(f"**{text['description']}**")
        st.write(description)

    leaf_characteristics = details.get("leaf_characteristics")
    if leaf_characteristics:
        st.markdown(f"**{text['leaf']}**")
        st.write(leaf_characteristics)

    cultivation = details.get("cultivation")
    if cultivation:
        st.markdown(f"**{text['cultivation']}**")
        st.write(cultivation)

    traditional_use = details.get("medicinal_use")
    if traditional_use:
        st.markdown(f"**{text['traditional']}**")
        st.write(traditional_use)

    safety = details.get("toxicity_or_safety_note")
    if safety:
        st.warning(f"{text['precautions']}: {safety}")

    sources = details.get("sources", [])
    if sources:
        st.markdown(f"**{text['sources']}**")
        for source in sources:
            name = source.get("name", "Source")
            url = source.get("url")
            if url:
                st.markdown(f"- [{name}]({url})")

    st.caption(text["educational"])


def render_identification(class_names, plant_db):
    st.markdown('<div class="plantid-kicker">AI plant classification</div>', unsafe_allow_html=True)
    st.title("Plant Identification")
    st.markdown(
        '<p class="plantid-note">A careful look at crops, weeds and medicinal plant classes represented in the PlantID dataset.</p>',
        unsafe_allow_html=True,
    )

    controls = st.columns([1.05, 1.5, 0.9], gap="medium")
    categories = ["Automatic Detection", "Crop", "Weed", "Ayurvedic Medicinal Plant"]
    with controls[0]:
        selected_category = st.selectbox("Plant category", categories, key="plantid_category")
    if selected_category == "Crop":
        visible_classes = [name for name in class_names if class_category(name, plant_db) == "crop"]
    elif selected_category == "Weed":
        visible_classes = [name for name in class_names if class_category(name, plant_db) == "weed"]
    elif selected_category == "Ayurvedic Medicinal Plant":
        visible_classes = [name for name in class_names if class_category(name, plant_db) == "medicinal"]
    else:
        visible_classes = class_names
    with controls[1]:
        st.multiselect(
            "Search dataset classes",
            visible_classes,
            placeholder="Search supported classes…",
            key="plantid_class_search",
            help="This is a dataset reference. It does not constrain the prediction.",
        )
    with controls[2]:
        available_models = []
        if MODEL_PATH.is_file():
            available_models.append("MobileNetV2")
        if yolov8.is_available():
            available_models.append("YOLOv8n-cls")
        if efficientnetb0.is_available():
            available_models.append("EfficientNetB0")
        if not available_models:
            st.error("No model checkpoint and compatible inference runtime are available.")
            st.stop()
        selected_model = st.selectbox(
            "Connected model",
            available_models,
            key="plantid_model",
            on_change=clear_prediction_result,
        )
    st.caption(
        "Category and class controls help browse the dataset. Inference ranks all 26 classes with the selected model."
    )

    st.markdown('<div class="plantid-kicker">Upload plant image</div>', unsafe_allow_html=True)
    st.subheader("Drop a leaf or plant photograph here")
    st.caption("Upload a plant or leaf photograph for a complete AI prediction analysis.")
    source_mode = st.radio(
        "Image source",
        ["Upload a file", "Take a photo"],
        horizontal=True,
        label_visibility="collapsed",
        key="plantid_image_source",
        on_change=clear_uploaded_image,
    )
    input_version = st.session_state.get("plantid_input_version", 0)
    if source_mode == "Upload a file":
        selected_file = st.file_uploader(
            "Upload plant image",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"plantid_upload_{input_version}",
            label_visibility="collapsed",
            help="JPG, JPEG, PNG or WEBP · up to 10 MB",
        )
    else:
        selected_file = st.camera_input("Take a plant photo", key=f"plantid_camera_{input_version}")

    upload_error = None
    original = None
    upload_bytes = None
    uploaded_file = selected_file
    if uploaded_file is not None:
        try:
            original, upload_bytes = validate_uploaded_image(uploaded_file)
            image_id = hashlib.sha256(upload_bytes).hexdigest()
            if image_id != st.session_state.get("plantid_image_id"):
                st.session_state["plantid_image_bytes"] = upload_bytes
                st.session_state["plantid_image_name"] = uploaded_file.name
                st.session_state["plantid_image_id"] = image_id
                st.session_state.pop("plantid_result", None)
        except ValueError as error:
            upload_error = str(error)
            for key in ("plantid_image_bytes", "plantid_image_name", "plantid_image_id", "plantid_result"):
                st.session_state.pop(key, None)

    if upload_error:
        st.error(upload_error)

    current_image = st.session_state.get("plantid_image_bytes")
    if current_image:
        if original is None:
            with Image.open(io.BytesIO(current_image)) as image_file:
                original = ImageOps.exif_transpose(image_file).convert("RGB")
        with st.container(border=True, key="upload_preview_panel"):
            preview_cols = st.columns([1.25, 0.75], vertical_alignment="center")
            with preview_cols[0]:
                st.markdown('<div class="plantid-kicker">Upload plant image</div>', unsafe_allow_html=True)
                st.subheader("Your image is ready")
                st.caption("Upload a plant or leaf photograph for a complete AI prediction analysis.")
                st.write(f"**{st.session_state.get('plantid_image_name', 'Selected image')}**")
                st.caption(f"{len(current_image) / (1024 * 1024):.2f} MB · JPG, JPEG, PNG or WEBP")
                st.button("Clear image", key="clear_upload", on_click=clear_uploaded_image)
            with preview_cols[1]:
                st.image(original, caption="Preview", use_container_width=True)
    elif not upload_error:
        st.caption("JPG, JPEG, PNG or WEBP · up to 10 MB")

    identify_cols = st.columns([1, 2, 1])
    with identify_cols[1]:
        identify_clicked = st.button(
            "Identify Plant",
            type="primary",
            use_container_width=True,
            key="identify_button",
            disabled=current_image is None or upload_error is not None,
        )

    if identify_clicked:
        try:
            st.session_state["plantid_is_processing"] = True
            with st.spinner(f"Analyzing your image with {selected_model}…"):
                if selected_model == "YOLOv8n-cls":
                    yolo_model = load_yolo_model(
                        str(yolov8.CHECKPOINT_PATH), tuple(class_names)
                    )
                    predictions = yolov8.predict_image(
                        original, yolo_model, class_names, top_k=3
                    )
                elif selected_model == "EfficientNetB0":
                    efficientnet_model = load_efficientnet_model(
                        str(efficientnetb0.CHECKPOINT_PATH), tuple(class_names)
                    )
                    predictions = efficientnetb0.predict_image(
                        original, efficientnet_model, class_names, top_k=3
                    )
                else:
                    model = load_mobilenet_model(str(MODEL_PATH), tuple(class_names))
                    predictions = mobilenetv2.predict_image(
                        original, model, class_names, top_k=3
                    )
            st.session_state["plantid_result"] = {
                "predictions": predictions,
                "model_name": selected_model,
                "image_id": st.session_state.get("plantid_image_id"),
            }
        except Exception as error:
            st.session_state.pop("plantid_result", None)
            st.error("PlantID couldn’t analyze this image. Please try another clear image.")
            st.caption(f"{selected_model} inference error: {error}")
        finally:
            st.session_state["plantid_is_processing"] = False

    result = st.session_state.get("plantid_result")
    if result and result.get("image_id") == st.session_state.get("plantid_image_id"):
        best = result["predictions"][0]
        language = current_language()
        text = PLANT_TEXT[language]
        details, used_english_fallback = localized_plant_details(
            best["class_name"], plant_db, language
        )
        category = details.get("category")
        scientific_name = details.get("scientific_name")
        if scientific_name == "Not yet verified":
            scientific_name = None

        st.markdown("### ವಿಶ್ಲೇಷಣೆ" if language == "kn" else "### Analysis")
        with st.container(border=True, key="prediction_results"):
            left, right = st.columns([1.08, 0.92], gap="large", vertical_alignment="top")
            with left:
                st.markdown(
                    f'<div class="plantid-kicker">{text["prediction"]}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"## {details.get('common_name', best['class_name'].replace('_', ' '))}")
                if scientific_name:
                    st.caption(f"{text['scientific']} · {scientific_name}")
                st.metric(text["model_score"], f"{best['score'] * 100:.2f}%")
                meta_cols = st.columns(2)
                with meta_cols[0]:
                    if category and category != "Not specified":
                        st.caption(f"Category · {str(category).replace('_', ' ').title()}")
                with meta_cols[1]:
                    st.caption(f"Model · {result['model_name']}")
                st.caption("Softmax model score, not a calibrated probability of botanical correctness. The 60% warning threshold is provisional.")
                if best["score"] < PROVISIONAL_CONFIDENCE_THRESHOLD:
                    st.warning("The model score is low. Seek botanical confirmation before relying on this identification.")

                with st.container(border=True, key="plant_information_card"):
                    st.markdown(f"🌿  **{text['plant_info']}**")
                    common_name = details.get("common_name")
                    if common_name and details.get("scientific_name") != "Not yet verified":
                        st.write(common_name)
                    if used_english_fallback:
                        st.info(text["fallback"])
                    if details.get("scientific_name") == "Not yet verified":
                        st.write(text["pending"])
                    else:
                        description = details.get("description")
                        if description:
                            st.caption(text["description"])
                            st.write(description)
                        if details.get("family"):
                            st.caption(f"{text['family']} · {details['family']}")
                        if details.get("leaf_characteristics"):
                            st.caption(text["leaf"])
                            st.write(details["leaf_characteristics"])
                        if details.get("cultivation"):
                            st.caption(text["cultivation"])
                            st.write(details["cultivation"])
                        traditional_use = details.get("medicinal_use")
                        if traditional_use:
                            st.caption(text["traditional"])
                            st.write(traditional_use)
                        safety = details.get("toxicity_or_safety_note")
                        if safety:
                            st.warning(f"{text['precautions']}: {safety}")
                        for source in details.get("sources", []):
                            if source.get("url"):
                                st.markdown(
                                    f"[Source: {source.get('name', 'Reference')}]({source['url']})"
                                )
                    st.caption(text["educational"])

                st.caption(text["top_scores"])
                for item in result["predictions"][1:]:
                    st.write(f"{item['class_name'].replace('_', ' ')} · {item['score'] * 100:.2f}%")
            with right:
                st.image(original, caption="Captured Image", use_container_width=True)

    st.markdown("<div style='height: 1rem'></div>", unsafe_allow_html=True)


def render_plant_information(plant_db):
    text = PLANT_TEXT[current_language()]
    st.title(text["guide_title"])
    st.write(text["guide_intro"])

    # Display in the frozen model class order, including classes whose
    # botanical details have not yet been added to the database.
    class_names = load_class_names(str(CLASS_NAMES_PATH))
    labels = [
        localized_plant_details(name, plant_db)[0].get("common_name", name.replace("_", " "))
        for name in class_names
    ]
    select_prompt = "ಸಸ್ಯ ವರ್ಗವನ್ನು ಆಯ್ಕೆಮಾಡಿ" if current_language() == "kn" else "Select a plant class"
    selected_label = st.selectbox(select_prompt, labels, key="plant_guide_class")
    selected_class = class_names[labels.index(selected_label)]
    show_plant_details(selected_class, plant_db)


def render_model_performance():
    st.title("📊 Model Validation")
    st.write(
        "Review tuning and integration status for the four intended "
        "classification models. The final common test evaluation is complete; "
        "detailed results are not bundled in this deployment copy."
    )

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.subheader("MobileNetV2")
            st.caption("Tuning complete · selected variant M1_cw")
            st.success("Checkpoint integrated in PlantID")
            st.info(
                "M1 validation Macro-F1 is withheld until its supporting "
                "experiment result is added and verified."
            )
        with st.container(border=True):
            st.subheader("ResNet50")
            st.caption("Incomplete · no verified checkpoint; excluded from final comparison")

    with right:
        with st.container(border=True):
            st.subheader("YOLOv8n-cls")
            st.caption("Tuning complete · selected variant Y0")
            st.success("Checkpoint and direct CPU inference integrated in PlantID")
        with st.container(border=True):
            st.subheader("EfficientNetB0")
            st.caption("Training complete · planned hyperparameter tuning not performed")
            st.success("Checkpoint integrated in PlantID")

    st.warning(
        "Final common test evaluation is complete. This deployment copy does "
        "not include its detailed reports or confusion matrices."
    )
    st.caption(
        "Evaluation metrics describe model results on a dataset. The "
        "softmax score shown after an image prediction is an inference "
        "score and is not an evaluation metric."
    )


# ---------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------

def main():
    inject_app_styles()
    brand_col, nav_col, language_col = st.columns([1, 2, 0.8], vertical_alignment="center")
    with brand_col:
        st.markdown('<div class="plantid-brand">🌿 PLANTID</div>', unsafe_allow_html=True)
    with nav_col:
        page = st.radio(
            "Navigation",
            ["Identify", "Plant guide", "Model validation"],
            horizontal=True,
            label_visibility="collapsed",
            key="plantid_navigation",
        )
    with language_col:
        st.selectbox(
            "Language / ಭಾಷೆ",
            ["en", "kn"],
            format_func=lambda value: "English" if value == "en" else "ಕನ್ನಡ",
            key="plantid_language",
        )

    # Load data at startup; model checkpoints are loaded only when selected.
    missing = [
        path for path in [CLASS_NAMES_PATH, PLANT_INFO_PATH]
        if not path.exists()
    ]
    if missing:
        st.error("Required PlantID files are missing:")
        for path in missing:
            st.code(str(path))
        st.info(
            "Create the expected models/ and data/ folders and place the "
            "corresponding files there."
        )
        st.stop()

    try:
        class_names = load_class_names(str(CLASS_NAMES_PATH))
        plant_db = load_plant_database(str(PLANT_INFO_PATH))
    except Exception as error:
        st.error("PlantID could not load its supporting data.")
        st.exception(error)
        st.stop()

    if page == "Identify":
        render_identification(class_names, plant_db)
    elif page == "Plant guide":
        render_plant_information(plant_db)
    else:
        render_model_performance()


if __name__ == "__main__":
    main()
