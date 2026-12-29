from typing import Annotated

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from app.config import STATIC_DIR, get_settings
from app.preprocessing import format_predictions, load_labels, preprocess_image

app = FastAPI(title='TensorFlow Face Recognition API', version='1.0.0')


@app.get('/', include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / 'index.html')


@app.get('/health')
def health():
    settings = get_settings()
    url = f'{settings.tf_serving_url}/v1/models/{settings.model_name}'
    try:
        resp = httpx.get(url, timeout=settings.request_timeout)
        if resp.status_code != 200:
            return JSONResponse(
                status_code=503,
                content={
                    'status': 'degraded',
                    'model_name': settings.model_name,
                    'error': f'TF Serving returned HTTP {resp.status_code}',
                },
            )
        body = resp.json()
        versions = body.get('model_version_status', [])
        available = any(v.get('state') == 'AVAILABLE' for v in versions)
        if not available:
            return JSONResponse(
                status_code=503,
                content={
                    'status': 'degraded',
                    'model_name': settings.model_name,
                    'model_version_status': versions,
                },
            )
        return {
            'status': 'ok',
            'model_name': settings.model_name,
            'tf_serving_url': settings.tf_serving_url,
            'model_version_status': versions,
        }
    except (httpx.HTTPError, ValueError) as exc:
        return JSONResponse(
            status_code=503,
            content={
                'status': 'degraded',
                'model_name': settings.model_name,
                'error': str(exc),
            },
        )


@app.get('/model/metadata')
def model_metadata():
    settings = get_settings()
    url = f'{settings.tf_serving_url}/v1/models/{settings.model_name}/metadata'
    try:
        resp = httpx.get(url, timeout=settings.request_timeout)
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f'TF Serving metadata error: HTTP {resp.status_code}')
        return resp.json()
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f'Could not reach TF Serving: {exc}') from exc
    except ValueError as exc:
        raise HTTPException(status_code=502, detail='Invalid JSON from TF Serving metadata endpoint') from exc


@app.post('/predict')
def predict(file: Annotated[UploadFile, File(...)]):
    settings = get_settings()
    content = file.file.read(settings.max_upload_bytes + 1)
    if not content:
        raise HTTPException(status_code=400, detail='Empty image file')
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail='Image exceeds maximum allowed size')

    try:
        tensor = preprocess_image(
            image_bytes=content,
            image_size=settings.image_size,
            channels=settings.channels,
            normalize=settings.normalize_input,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        labels = load_labels(
            expected_count=settings.num_classes,
            labels_path=settings.labels_path,
            env_override=settings.class_labels_env,
        )
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=500, detail=f'Invalid label configuration: {exc}') from exc

    predict_url = f'{settings.tf_serving_url}/v1/models/{settings.model_name}:predict'
    try:
        resp = httpx.post(
            predict_url,
            json={'instances': tensor.tolist()},
            timeout=settings.request_timeout,
        )
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f'TF Serving inference error: HTTP {resp.status_code}')
        data = resp.json()
        predictions = data.get('predictions')
        if not isinstance(predictions, list) or not predictions or not isinstance(predictions[0], list):
            raise HTTPException(status_code=502, detail='Unexpected prediction payload from TF Serving')
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f'Could not reach TF Serving: {exc}') from exc
    except ValueError as exc:
        raise HTTPException(status_code=502, detail='Invalid JSON from TF Serving predict endpoint') from exc

    try:
        formatted = format_predictions(predictions[0], labels)
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {
        **formatted,
        'model_name': settings.model_name,
        'input_shape': [1, settings.image_size, settings.image_size, settings.channels],
    }
