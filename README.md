# tensorflow-face-recognition

FastAPI inference gateway, web upload interface, and Docker Compose stack for a 5-class grayscale face recognition model served with TensorFlow Serving (`zprism/tensorflow-reconocimiento-rostro:latest`).

## Model Specification

| Property | Value |
|---|---|
| Docker Hub Serving Image | `zprism/tensorflow-reconocimiento-rostro:latest` |
| TensorFlow Serving `MODEL_NAME` | `reconocimiento-rostro` |
| Architecture | Keras Sequential CNN (2x Conv2D + Dense + Softmax) |
| Input Tensor (`keras_tensor`) | `float32`, shape `[-1, 150, 150, 1]` (Grayscale (1 channel), scaled to `[0, 1]`) |
| Output Tensor (`output_0`) | `float32`, shape `[-1, 5]` (Softmax probabilities) |
| SavedModel Weights Size | 42.7 MB |

## Project Structure

```text
tensorflow-face-recognition/
├── .github/workflows/
│   └── ci.yml
├── app/
│   ├── config.py
│   ├── main.py
│   └── preprocessing.py
├── serving/
│   └── Dockerfile
├── static/
│   └── index.html
├── tests/
│   ├── conftest.py
│   └── test_app.py
├── labels.json
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── requirements-dev.txt
```

## Quick Start (Docker Compose)

Docker Compose pulls the pre-built TensorFlow Serving image from Docker Hub and runs the FastAPI gateway alongside it:

```bash
docker compose up --build
```

- Web UI: `http://localhost:8000`
- Swagger API docs: `http://localhost:8000/docs`
- TensorFlow Serving REST API: `http://localhost:8501/v1/models/reconocimiento-rostro`

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Web interface for uploading images and viewing class probabilities |
| `GET` | `/health` | Verifies TensorFlow Serving model availability (`200` or `503`) |
| `GET` | `/model/metadata` | Returns the live TensorFlow Serving signature definition |
| `POST` | `/predict` | Accepts multipart `file` upload, preprocesses the image, and returns ranked class probabilities |

Example `curl` request:

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@sample.jpg"
```

## Class Labels Configuration

For privacy, `labels.json` ships with neutral placeholders (`subject_0` through `subject_4`). Override them at runtime with the `CLASS_LABELS` environment variable (five comma-separated names) or by editing `labels.json`.

```bash
CLASS_LABELS="label_0,label_1,label_2,label_3,label_4" docker compose up
```

## Local Development & Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

ruff check app tests
pytest -v
```

To run the FastAPI gateway locally against a running TensorFlow Serving container:

```bash
docker run --rm --platform linux/amd64 -p 8501:8501 zprism/tensorflow-reconocimiento-rostro:latest
uvicorn app.main:app --reload --port 8000
```

## Rebuilding the TensorFlow Serving Image

Model weights are not committed to Git. If you place an exported SavedModel under `saved_model/reconocimiento-rostro/1/`, you can rebuild the serving image directly with:

```bash
docker build -f serving/Dockerfile -t zprism/tensorflow-reconocimiento-rostro:latest .
```
