import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT_DIR / 'static'


@dataclass(frozen=True)
class Settings:
    tf_serving_url: str
    model_name: str
    image_size: int
    channels: int
    num_classes: int
    normalize_input: bool
    request_timeout: float
    max_upload_bytes: int
    labels_path: Path
    class_labels_env: str | None


def get_settings() -> Settings:
    return Settings(
        tf_serving_url=os.environ.get('TF_SERVING_URL', 'http://localhost:8501').rstrip('/'),
        model_name=os.environ.get('MODEL_NAME', 'reconocimiento-rostro'),
        image_size=int(os.environ.get('IMAGE_SIZE', '150')),
        channels=int(os.environ.get('CHANNELS', '1')),
        num_classes=5,
        normalize_input=os.environ.get('NORMALIZE_INPUT', 'true').lower() != 'false',
        request_timeout=float(os.environ.get('REQUEST_TIMEOUT', '10.0')),
        max_upload_bytes=int(os.environ.get('MAX_UPLOAD_BYTES', str(10 * 1024 * 1024))),
        labels_path=Path(os.environ.get('LABELS_PATH', str(ROOT_DIR / 'labels.json'))),
        class_labels_env=os.environ.get('CLASS_LABELS'),
    )
