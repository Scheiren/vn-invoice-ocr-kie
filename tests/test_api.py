import importlib.util
import os
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.api as api_module
from app.api import MAX_UPLOAD_BYTES, app
from src.config import MCOCR_IMG_DIR
from src.kie import extract_fields_layout, extract_fields_raw
from src.schemas import ExtractResponse, OCRBox, QualityMetrics

client = TestClient(app)


def _encode_sample_receipt():
    if os.path.isdir(MCOCR_IMG_DIR) and os.listdir(MCOCR_IMG_DIR):
        first = os.path.join(MCOCR_IMG_DIR, sorted(os.listdir(MCOCR_IMG_DIR))[0])
        with open(first, 'rb') as f:
            return f.read()
    img = np.full((320, 480, 3), 245, dtype=np.uint8)
    cv2.putText(img, "WINMART TOTAL 125000", (30, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    ok, buf = cv2.imencode('.jpg', img)
    assert ok
    return buf.tobytes()


class _StubPipeline:
    """Fast deterministic stub so API contract/security tests run offline in CI."""

    device = "cpu"
    backend_label = "det:stub+rec:stub+kie:rule"

    class _Det:
        backend = "stub"

    class _Rec:
        backend = "stub"

    detector = _Det()
    recognizer = _Rec()

    def run(
        self,
        img_bgr,
        use_preprocess=True,
        use_perspective=False,
        use_deskew=True,
        use_clahe=True,
        layout_kie=True,
        kie_mode=None,
    ) -> ExtractResponse:
        boxes = [
            OCRBox(bbox=[[20, 10], [220, 10], [220, 32], [20, 32]], text="MINIMART ANAN", confidence=0.95),
            OCRBox(bbox=[[20, 40], [320, 40], [320, 62], [20, 62]], text="Địa chỉ: 10 Trần Phú, Hà Nội", confidence=0.92),
            OCRBox(bbox=[[20, 80], [240, 80], [240, 102], [20, 102]], text="Ngày: 10/08/2020 17:12", confidence=0.94),
            OCRBox(bbox=[[20, 140], [260, 140], [260, 162], [20, 162]], text="TỔNG TIỀN 42,000", confidence=0.96),
        ]
        effective = kie_mode or ('rule' if layout_kie else 'raw')
        if effective == 'raw':
            raw_lines = [b.text for b in boxes]
            fields = extract_fields_raw(raw_lines)
        else:
            fields, raw_lines = extract_fields_layout(boxes)
        return ExtractResponse(
            fields=fields,
            raw_lines=raw_lines,
            ocr_boxes=boxes,
            quality=QualityMetrics(blur_score=180.5, glare_ratio=0.01, skew_angle_deg=0.0, perspective_corrected=False),
            backend=f"det:stub+rec:stub+kie:{effective}",
            preprocess_used=use_preprocess,
            latency_ms=4.2,
        )


def test_health_and_extract_contract(monkeypatch):
    monkeypatch.setattr(api_module, "get_pipeline", lambda: _StubPipeline())

    r_health = client.get("/health")
    assert r_health.status_code == 200
    health_body = r_health.json()
    assert health_body['status'] == 'ok'
    assert 'backend' in health_body and 'onnx_ready' in health_body

    payload = _encode_sample_receipt()
    r_rule = client.post(
        "/extract",
        files={'file': ('receipt.jpg', payload, 'image/jpeg')},
        params={'use_preprocess': True, 'kie_mode': 'rule'},
    )
    assert r_rule.status_code == 200
    body = r_rule.json()
    assert body['backend'].endswith('kie:rule')
    assert body['fields']['total_amount_vnd'] == 42000
    assert body['fields']['seller']['value'] == 'MINIMART ANAN'

    # Verify raw mode is accurately reflected in response backend label
    r_raw = client.post(
        "/extract",
        files={'file': ('receipt.jpg', payload, 'image/jpeg')},
        params={'kie_mode': 'raw'},
    )
    assert r_raw.status_code == 200
    assert r_raw.json()['backend'].endswith('kie:raw')


def test_extract_validation_and_limits(monkeypatch):
    monkeypatch.setattr(api_module, "get_pipeline", lambda: _StubPipeline())

    # Unsupported MIME type -> 415
    r1 = client.post("/extract", files={'file': ('note.txt', b'hello', 'text/plain')})
    assert r1.status_code == 415

    # Empty upload -> 400
    r2 = client.post("/extract", files={'file': ('empty.jpg', b'', 'image/jpeg')})
    assert r2.status_code == 400

    # Corrupt bytes -> 400
    r3 = client.post("/extract", files={'file': ('corrupt.jpg', b'not-an-image', 'image/jpeg')})
    assert r3.status_code == 400

    # Invalid kie_mode -> 422
    payload = _encode_sample_receipt()
    r4 = client.post(
        "/extract",
        files={'file': ('receipt.jpg', payload, 'image/jpeg')},
        params={'kie_mode': 'invalid_mode'},
    )
    assert r4.status_code == 422

    # Oversized upload (> MAX_UPLOAD_BYTES) -> 413
    oversized = b"\xff" * (MAX_UPLOAD_BYTES + 128)
    r5 = client.post("/extract", files={'file': ('huge.jpg', oversized, 'image/jpeg')})
    assert r5.status_code == 413


@pytest.mark.skipif(
    importlib.util.find_spec("vietocr") is None or importlib.util.find_spec("rapidocr_onnxruntime") is None,
    reason="Full OCR integration test requires vietocr and rapidocr_onnxruntime",
)
def test_extract_endpoint_real_pipeline():
    payload = _encode_sample_receipt()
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
    assert body['backend'].startswith('det:paddle_onnx+rec:vietocr')
    assert 'kie:neural' in body['backend'] or 'kie:rule' in body['backend']
