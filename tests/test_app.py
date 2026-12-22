import shutil
import io
import tomllib
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
ROOT = APP_PATH.parent


def run_app():
    return AppTest.from_file(str(APP_PATH), default_timeout=30).run()


def test_app_starts_with_navigation_upload_widget_and_models():
    app = run_app()

    assert not app.exception
    assert app.radio(key="plantid_navigation").value == "Identify"
    uploaders = app.get("file_uploader")
    assert len(uploaders) == 1
    assert uploaders[0].label == "Upload plant image"
    assert app.selectbox(key="plantid_model").options == [
        "MobileNetV2",
        "YOLOv8n-cls",
        "EfficientNetB0",
    ]


def test_upload_limit_matches_streamlit_server_configuration():
    from app import MAX_IMAGE_SIZE_BYTES

    configuration = tomllib.loads(
        (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    )
    assert configuration["server"]["maxUploadSize"] == 10
    expected_limit = configuration["server"]["maxUploadSize"] * 1024 * 1024
    assert MAX_IMAGE_SIZE_BYTES == expected_limit


def test_missing_supporting_data_is_reported(tmp_path):
    isolated_app = tmp_path / "app.py"
    shutil.copyfile(APP_PATH, isolated_app)

    app = AppTest.from_file(str(isolated_app), default_timeout=30).run()

    assert not app.exception
    assert any("Required PlantID files are missing" in item.value for item in app.error)


def test_navigation_renders_plant_guide_and_model_validation():
    app = run_app()

    app.radio(key="plantid_navigation").set_value("Plant guide")
    app.run()
    assert not app.exception
    assert any("Plant Information" in title.value for title in app.title)

    app.radio(key="plantid_navigation").set_value("Model validation")
    app.run()
    assert not app.exception
    assert any("Model Validation" in title.value for title in app.title)


def test_plant_guide_displays_krishna_tulasi_information():
    app = run_app()
    app.radio(key="plantid_navigation").set_value("Plant guide")
    app.run()
    app.selectbox(key="plant_guide_class").set_value(
        "Krishna Tulasi (Krishna Tulsi / Shyam Tulsi)"
    )
    app.run()

    assert not app.exception
    assert any("Krishna Tulasi" in item.value for item in app.subheader)
    rendered_items = [
        item
        for elements in (app.markdown, app.caption, app.warning, app.get("text"))
        for item in elements
    ]
    rendered_text = " ".join(item.value for item in rendered_items)
    assert "Lamiaceae" in rendered_text
    assert "Cultivation" in rendered_text
    assert "Merck Manual" in rendered_text


def test_kannada_language_switch_persists_across_navigation():
    app = run_app()
    assert app.selectbox(key="plantid_language").value == "en"

    app.selectbox(key="plantid_language").set_value("kn")
    app.radio(key="plantid_navigation").set_value("Plant guide")
    app.run()
    assert app.selectbox(key="plantid_language").value == "kn"
    assert any("ಸಸ್ಯ ಮಾಹಿತಿ" in title.value for title in app.title)

    app.selectbox(key="plant_guide_class").set_value("ಕೃಷ್ಣ ತುಳಸಿ (ಶ್ಯಾಮ ತುಳಸಿ)")
    app.run()
    assert any("ಕೃಷ್ಣ ತುಳಸಿ" in item.value for item in app.subheader)
    output = " ".join(
        item.value
        for elements in (app.markdown, app.caption, app.warning, app.get("text"))
        for item in elements
    )
    assert "ಎಲೆಗಳ ಲಕ್ಷಣಗಳು" in output
    assert "ಪಾರಂಪರಿಕ / ಮಾಹಿತಿ ಬಳಕೆ" in output


def test_identification_result_uses_selected_kannada_language():
    app = run_app()
    image_buffer = io.BytesIO()
    Image.new("RGB", (16, 16), (40, 100, 40)).save(image_buffer, format="PNG")
    app.session_state["plantid_image_bytes"] = image_buffer.getvalue()
    app.session_state["plantid_image_name"] = "sample.png"
    app.session_state["plantid_image_id"] = "test-krishna-image"
    app.session_state["plantid_result"] = {
        "predictions": [
            {"class_name": "Krishna_Tulasi", "score": 0.9},
            {"class_name": "Tulasi", "score": 0.06},
            {"class_name": "Mint", "score": 0.04},
        ],
        "model_name": "MobileNetV2",
        "image_id": "test-krishna-image",
    }
    app.selectbox(key="plantid_language").set_value("kn")
    app.run()

    assert not app.exception
    output = " ".join(
        item.value
        for elements in (app.markdown, app.caption, app.warning, app.get("text"))
        for item in elements
    )
    assert "ಕೃಷ್ಣ ತುಳಸಿ" in output
    assert "ಎಲೆಗಳ ಲಕ್ಷಣಗಳು" in output
    assert "ಪಾರಂಪರಿಕ / ಮಾಹಿತಿ ಬಳಕೆ" in output


def test_kannada_aloevera_information_displays_without_fallback():
    app = run_app()
    app.selectbox(key="plantid_language").set_value("kn")
    app.radio(key="plantid_navigation").set_value("Plant guide")
    app.run()
    app.selectbox(key="plant_guide_class").set_value("ಅಲೋವೆರಾ / ಘೃತಕುಮಾರಿ")
    app.run()

    assert not app.exception
    assert not any("ಕನ್ನಡ ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ" in item.value for item in app.info)
    assert any("ಅಲೋವೆರಾ" in item.value for item in app.subheader)
    rendered = " ".join(
        item.value
        for elements in (app.markdown, app.caption, app.warning, app.get("text"))
        for item in elements
    )
    assert "ಪಾರಂಪರಿಕ ಬಳಕೆ" in rendered


def test_camera_input_is_rendered_when_selected():
    app = run_app()

    app.radio(key="plantid_image_source").set_value("Take a photo")
    app.run()

    assert not app.exception
    assert len(app.get("camera_input")) == 1


def test_changing_model_clears_previous_prediction():
    app = run_app()
    app.session_state["plantid_result"] = {
        "predictions": [{"class_name": "Aloevera", "score": 1.0}],
        "model_name": "MobileNetV2",
        "image_id": "previous",
    }

    app.selectbox(key="plantid_model").set_value("YOLOv8n-cls")
    app.run()

    assert "plantid_result" not in app.session_state
