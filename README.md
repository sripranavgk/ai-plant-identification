# PlantID — Streamlit Community Cloud deployment copy

This folder is an isolated deployment-ready copy of the PlantID classification app. The working local project is kept separately and is not changed by this deployment preparation.

## Included models

The app loads a model only when it is selected for a prediction. All inference runs on CPU.

| Model | Checkpoint | Size | SHA-256 |
| --- | --- | ---: | --- |
| MobileNetV2 M1_cw | `models/mobilenetv2/best_model.pt` | 9,286,668 bytes | `FAB758DBB7666A218D4D2E3F183A6EC022BE889B8B9EF5F98C9562A1024A39D2` |
| YOLOv8n-cls Y0 | `models/yolov8n_cls/best_model.pt` | 8,990,672 bytes | `B43C56141CAA19EB90ADF9BA4005AC949CFFFB7D47BC22EE00507504F82DCDB6` |
| EfficientNetB0 | `models/efficientnetb0/best_model.pt` | 16,474,618 bytes | `78D8D838B14E9FF38BF32297C5D4D7C89DA59E253909D3ECE22F3D254CFC7A84` |

The frozen 26-class order is in `data/class_names.json`. Only runtime plant metadata is included; training data, histories, plots, and final evaluation artifacts are excluded.

## Run locally

Use Python 3.12, matching the Community Cloud default documented at the time this copy was prepared:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The CPU wheel index and paired PyTorch/torchvision versions are specified in `requirements.txt`. On first selection, the chosen checkpoint loads into Streamlit's resource cache. Prediction uses that model's existing inference pipeline.

## Streamlit Community Cloud

1. Create a public GitHub repository containing the **contents of this folder** at the repository root. Keep the three checkpoint files and all runtime files.
2. In Streamlit Community Cloud, choose that repository, branch, and `app.py` as the entrypoint.
3. In Advanced settings, select Python 3.12.
4. Deploy only after reviewing the included source and checkpoint licensing, then check the build and app logs.

No credentials or Streamlit secrets are required. Do not commit `.env` files or `.streamlit/secrets.toml`.

## Licensing review before a public release

This runtime uses Ultralytics YOLOv8n-cls. Ultralytics states that its code and trained models are offered under AGPL-3.0 by default, with an Enterprise license as the alternative for uses that do not meet AGPL terms. Review the applicable license requirements for the whole application and the selected checkpoint before publishing. This note is informational, not legal advice.

## Limitations

- Community Cloud inference is CPU-only and can be slower than the local GPU environment.
- The application is a 26-class image classifier; it does not locate plants or reject images outside its supported classes.
- Model scores are prediction confidence outputs, not calibrated probabilities or evaluation metrics.
- Final evaluation results are not bundled into this runtime copy.
