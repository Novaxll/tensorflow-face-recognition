import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError


def load_labels(expected_count: int, labels_path: Path, env_override: str | None = None) -> list[str]:
    if env_override and env_override.strip():
        labels = [item.strip() for item in env_override.split(',') if item.strip()]
    else:
        with labels_path.open('r', encoding='utf-8') as f:
            labels = json.load(f)

    if not isinstance(labels, list) or len(labels) != expected_count:
        raise ValueError(f'Expected {expected_count} class labels, got {len(labels) if isinstance(labels, list) else type(labels).__name__}')
    return [str(label) for label in labels]


def preprocess_image(image_bytes: bytes, image_size: int, channels: int, normalize: bool = True) -> np.ndarray:
    if not image_bytes:
        raise ValueError('Empty image file')
    if channels not in (1, 3):
        raise ValueError(f'Unsupported channel count: {channels}')

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            mode = 'RGB' if channels == 3 else 'L'
            converted = img.convert(mode)
            resized = converted.resize((image_size, image_size), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError('Invalid image file') from exc

    if normalize:
        arr = arr / 255.0

    return arr.reshape((1, image_size, image_size, channels))


def format_predictions(probabilities: list[float], labels: list[str]) -> dict:
    if len(probabilities) != len(labels):
        raise ValueError(f'Model returned {len(probabilities)} scores for {len(labels)} labels')

    scores = sorted(
        [{'label': label, 'probability': round(float(prob), 6)} for label, prob in zip(labels, probabilities, strict=True)],
        key=lambda item: item['probability'],
        reverse=True,
    )
    return {
        'predicted_class': scores[0]['label'],
        'confidence': scores[0]['probability'],
        'scores': scores,
    }
