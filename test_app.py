from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image
import pytest

import app

client = TestClient(app.app)


def analyze(query=''):
    stream = BytesIO()
    Image.new('RGB', (160, 120), '#808080').save(stream, 'PNG')
    return client.post('/api/analyze' + query, files={'file': ('image.png', stream.getvalue())})


def test_invalid_upload():
    assert client.post('/api/analyze', files={'file': ('a.jpg', b'bad')}).status_code == 422


def test_preview(monkeypatch):
    monkeypatch.setattr(app, 'MODELS', None)
    response = analyze()
    assert response.headers['cache-control'] == 'no-store'
    data = response.json()
    assert data['brightness'] == 50 and data['dimensions'] == [160, 120]
    assert 'score' not in data and 'heatmap' not in data


def test_real_architectures_and_cam(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    import ml
    torch.set_num_threads(2)
    for name in ml.SIZES:
        torch.save(dict(architecture=name, classes=ml.CLASSES, state_dict=ml.network(name).state_dict()),
                   tmp_path / f'{name}.pt')
    monkeypatch.setattr(app, 'MODELS', ml.load_models(tmp_path))
    data = analyze().json()
    assert data['score'] == pytest.approx(sum(data['scores'].values()) / 2)
    assert data['heatmap'].startswith('data:image/jpeg;base64,')
    assert 'score' not in analyze('?sample=true').json()
