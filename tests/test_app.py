import io

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import ROOT_DIR
from app.main import app
from app.preprocessing import format_predictions, load_labels, preprocess_image

client = TestClient(app)


def make_png_bytes(width: int = 120, height: int = 90) -> bytes:
    buf = io.BytesIO()
    Image.new('RGB', (width, height), color=(128, 64, 192)).save(buf, format='PNG')
    return buf.getvalue()


def test_preprocess_image_shape_and_range():
    tensor = preprocess_image(make_png_bytes(), image_size=150, channels=1, normalize=True)
    assert tensor.shape == (1, 150, 150, 1)
    assert str(tensor.dtype) == 'float32'
    assert float(tensor.min()) >= 0.0
    assert float(tensor.max()) <= 1.0


def test_preprocess_image_rejects_invalid_bytes():
    with pytest.raises(ValueError, match='Empty image file'):
        preprocess_image(b'', image_size=150, channels=1)
    with pytest.raises(ValueError, match='Invalid image file'):
        preprocess_image(b'not-a-valid-image', image_size=150, channels=1)


def test_load_labels_default_and_override():
    labels = load_labels(5, ROOT_DIR / 'labels.json')
    assert labels == ['subject_0', 'subject_1', 'subject_2', 'subject_3', 'subject_4']

    custom = load_labels(5, ROOT_DIR / 'labels.json', env_override='a, b, c, d, e')
    assert custom == ['a', 'b', 'c', 'd', 'e']

    with pytest.raises(ValueError, match='Expected 5 class labels'):
        load_labels(5, ROOT_DIR / 'labels.json', env_override='only,two')


def test_format_predictions_sorts_descending():
    result = format_predictions([0.05, 0.70, 0.10, 0.12, 0.03], ['a', 'b', 'c', 'd', 'e'])
    assert result['predicted_class'] == 'b'
    assert result['confidence'] == 0.7
    assert [s['label'] for s in result['scores']] == ['b', 'd', 'c', 'a', 'e']


def test_index_serves_html():
    resp = client.get('/')
    assert resp.status_code == 200
    assert 'text/html' in resp.headers['content-type']
    assert b'predictBtn' in resp.content


def test_health_ok_and_degraded(monkeypatch):
    def fake_ok(url, timeout):
        return httpx.Response(
            200,
            json={'model_version_status': [{'version': '1', 'state': 'AVAILABLE'}]},
            request=httpx.Request('GET', url),
        )

    monkeypatch.setattr(httpx, 'get', fake_ok)
    resp = client.get('/health')
    assert resp.status_code == 200
    assert resp.json()['status'] == 'ok'

    def fake_down(url, timeout):
        raise httpx.ConnectError('connection refused', request=httpx.Request('GET', url))

    monkeypatch.setattr(httpx, 'get', fake_down)
    resp_down = client.get('/health')
    assert resp_down.status_code == 503
    assert resp_down.json()['status'] == 'degraded'


def test_model_metadata_proxy(monkeypatch):
    def fake_meta(url, timeout):
        return httpx.Response(
            200,
            json={'model_spec': {'name': 'reconocimiento-rostro', 'version': '1'}},
            request=httpx.Request('GET', url),
        )

    monkeypatch.setattr(httpx, 'get', fake_meta)
    resp = client.get('/model/metadata')
    assert resp.status_code == 200
    assert resp.json()['model_spec']['name'] == 'reconocimiento-rostro'

    def fake_fail(url, timeout):
        raise httpx.ConnectError('unreachable', request=httpx.Request('GET', url))

    monkeypatch.setattr(httpx, 'get', fake_fail)
    assert client.get('/model/metadata').status_code == 502


def test_predict_success(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured['url'] = url
        captured['instances'] = json['instances']
        return httpx.Response(
            200,
            json={'predictions': [[0.05, 0.10, 0.65, 0.15, 0.05]]},
            request=httpx.Request('POST', url),
        )

    monkeypatch.setattr(httpx, 'post', fake_post)
    resp = client.post('/predict', files={'file': ('sample.png', make_png_bytes(), 'image/png')})
    assert resp.status_code == 200
    body = resp.json()
    assert body['model_name'] == 'reconocimiento-rostro'
    assert body['input_shape'] == [1, 150, 150, 1]
    assert body['predicted_class'] == 'subject_2'
    assert body['confidence'] == 0.65
    assert len(body['scores']) == 5
    assert len(captured['instances']) == 1
    assert len(captured['instances'][0]) == 150
    assert len(captured['instances'][0][0]) == 150
    assert len(captured['instances'][0][0][0]) == 1


def test_predict_error_cases(monkeypatch):
    bad = client.post('/predict', files={'file': ('bad.txt', b'plain text', 'text/plain')})
    assert bad.status_code == 400

    monkeypatch.setenv('MAX_UPLOAD_BYTES', '16')
    oversized = client.post('/predict', files={'file': ('big.png', make_png_bytes(), 'image/png')})
    assert oversized.status_code == 413
    monkeypatch.delenv('MAX_UPLOAD_BYTES')

    def fake_post_error(url, json, timeout):
        raise httpx.ConnectError('down', request=httpx.Request('POST', url))

    monkeypatch.setattr(httpx, 'post', fake_post_error)
    upstream = client.post('/predict', files={'file': ('sample.png', make_png_bytes(), 'image/png')})
    assert upstream.status_code == 502
