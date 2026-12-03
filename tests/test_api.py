import os
import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.api import app
from src.config import MCOCR_IMG_DIR

client = TestClient(app)


def _encode_real_receipt():
    if os.path.isdir(MCOCR_IMG_DIR) and os.listdir(MCOCR_IMG_DIR):
        first = os.path.join(MCOCR_IMG_DIR, sorted(os.listdir(MCOCR_IMG_DIR))[0])
        with open(first, 'rb') as f:
            return f.read()
    img = np.full((320, 480, 3), 245, dtype=np.uint8)
    cv2.putText(img, "WINMART TOTAL 125000", (30, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    ok, buf = cv2.imencode('.jpg', img)
    assert ok
    return buf.tobytes()


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body['status'] == 'ok'
    assert 'backend' in body
    assert 'onnx_ready' in body


def test_extract_endpoint_success():
    payload = _encode_real_receipt()
    resp = client.post(
        "/extract",
        files={'file': ('receipt.jpg', payload, 'image/jpeg')},
        params={'use_preprocess': True, 'kie_mode': 'neural'},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert set(body['fields'].keys()) == {'seller', 'address', 'timestamp', 'total', 'total_amount_vnd'}
    assert body['preprocess_used'] is True
    assert body['latency_ms'] >= 0.0
    assert 'blur_score' in body['quality']
    assert 'kie:neural' in body['backend'] or 'kie:rule' in body['backend']


def test_extract_rejects_invalid_type_and_bad_bytes():
    r1 = client.post("/extract", files={'file': ('note.txt', b'hello', 'text/plain')})
    assert r1.status_code == 415

    r2 = client.post("/extract", files={'file': ('empty.jpg', b'', 'image/jpeg')})
    assert r2.status_code == 400

    r3 = client.post("/extract", files={'file': ('corrupt.jpg', b'not-an-image', 'image/jpeg')})
    assert r3.status_code == 400
