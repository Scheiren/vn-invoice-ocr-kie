import io
import os
import cv2
import numpy as np
import pytest
import torch
from PIL import Image
from pydantic import ValidationError

from src.config import KIE_PTH_PATH, REC_IMG_SIZE, TRAIN_SPLIT_SIZE, VAL_SPLIT_SIZE, VIETOCR_ONNX_PATH
from src.kie import extract_fields_layout, extract_fields_raw, parse_vnd_amount, sort_boxes_reading_order, strip_accents
from src.kie_model import NeuralKIEExtractor, ReceiptLineKIEModel, decode_neural_predictions, extract_receipt_tensors
from src.metrics import compute_cer, compute_exact_match, compute_token_f1, evaluate_predictions
from src.ocr import ONNXVietOCRCNN
from src.preprocess import (
    compute_blur_score, compute_glare_ratio, decode_image_bytes, deskew_image,
    enhance_contrast_clahe, order_quad_points, perspective_correct, preprocess_image,
)
from src.schemas import FieldResult, InvoiceFields, OCRBox


def _box(text, x1, y1, x2, y2, conf=0.92):
    return OCRBox(bbox=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]], text=text, confidence=conf)


def _make_striped_receipt(w=400, h=500):
    img = np.full((h, w, 3), 245, dtype=np.uint8)
    for y in range(60, h - 60, 45):
        cv2.line(img, (40, y), (w - 40, y), (20, 20, 20), 4)
    return img


# --- 1. OpenCV Preprocessing ---
def test_blur_glare_and_quad_ordering():
    sharp = _make_striped_receipt()
    blurred = cv2.GaussianBlur(sharp, (11, 11), 3.0)
    assert compute_blur_score(sharp) > compute_blur_score(blurred)

    glare = np.full((100, 100, 3), 80, dtype=np.uint8)
    glare[20:60, 20:60] = 255
    assert abs(compute_glare_ratio(glare) - 0.16) < 0.01

    ordered = order_quad_points(np.array([[100, 200], [10, 20], [100, 20], [10, 200]], dtype=np.float32))
    assert np.allclose(ordered, [[10, 20], [100, 20], [100, 200], [10, 200]])


def test_deskew_and_perspective_correction():
    base = _make_striped_receipt()
    h, w = base.shape[:2]
    tilted = cv2.warpAffine(base, cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -10.0, 1.0), (w, h), borderValue=(245, 245, 245))
    _, est_angle = deskew_image(tilted)
    assert abs(est_angle - 10.0) < 3.5

    receipt = _make_striped_receipt(300, 420)
    desk = np.full((600, 500, 3), 35, dtype=np.uint8)
    src = np.array([[0, 0], [299, 0], [299, 419], [0, 419]], dtype=np.float32)
    dst = np.array([[110, 70], [390, 80], [430, 530], [70, 520]], dtype=np.float32)
    warped = cv2.warpPerspective(receipt, cv2.getPerspectiveTransform(src, dst), (500, 600))
    mask = np.zeros((600, 500), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst.astype(np.int32), 255)
    desk[mask > 0] = warped[mask > 0]

    out, applied = perspective_correct(desk)
    assert applied is True and out.shape[0] >= 200
    assert enhance_contrast_clahe(base).shape == base.shape
    with pytest.raises(ValueError):
        preprocess_image(np.array([], dtype=np.uint8))


# --- 2. Layout & Rule-based Vietnamese KIE ---
def test_kie_reading_order_and_4_fields():
    assert strip_accents("TỔNG THANH TOÁN đ") == "tong thanh toan d"
    assert parse_vnd_amount("TỔNG CỘNG: 125.000đ") == (125000, "125.000")
    assert parse_vnd_amount("SL: 2") is None

    boxes = [
        _box("145.000đ", 350, 262, 460, 285),
        _box("SIÊU THỊ WINMART", 30, 20, 320, 45),
        _box("Địa chỉ: Số 96A Trần Phú, Hà Đông, Hà Nội", 30, 60, 480, 82),
        _box("Ngày: 15/11/2026-14:32", 30, 130, 280, 150),
        _box("TỔNG THANH TOÁN:", 30, 260, 240, 285),
        _box("Tiền khách đưa: 200.000đ", 30, 300, 300, 322),
    ]
    rows = sort_boxes_reading_order(boxes)
    assert [b.text for b in rows[3]] == ["TỔNG THANH TOÁN:", "145.000đ"]

    fields, _ = extract_fields_layout(boxes)
    assert fields.seller.value == "SIÊU THỊ WINMART"
    assert "96A Trần Phú" in fields.address.value
    assert fields.timestamp.value == "15/11/2026-14:32"
    assert fields.total_amount_vnd == 145000


def test_kie_edge_cases_and_raw_baseline():
    boxes = [
        _box("LOTTE MART HÀ NỘI", 30, 20, 320, 45),
        _box("Địa chỉ: 184 Cách Mạng Tháng 8, Quận 3, TP. HCM", 30, 60, 480, 82),
        _box("02/12/2026", 30, 100, 160, 120),
        _box("TỔNG CỘNG", 30, 180, 180, 202),
        _box("88.000đ", 320, 212, 420, 232),
    ]
    fields, _ = extract_fields_layout(boxes)
    assert fields.seller.value == "LOTTE MART HÀ NỘI"
    assert fields.address.value == "184 Cách Mạng Tháng 8, Quận 3, TP. HCM"
    assert fields.total_amount_vnd == 88000

    raw = extract_fields_raw(["WINMART", "TỔNG CỘNG: 145.000đ", "Tiền khách đưa: 500.000đ"])
    assert raw.total_amount_vnd == 500000


# --- 3. Pydantic Schemas, Metrics & ONNX Wrapper ---
def test_schemas_and_metrics():
    inv = InvoiceFields(seller=FieldResult(value="WINMART", confidence=0.95), total_amount_vnd="125.000đ")
    assert inv.total_amount_vnd == 125000
    with pytest.raises(ValidationError):
        FieldResult(value="x", confidence=1.5)

    assert compute_cer("Siêu thị", "siêu thị") == 0.0
    assert compute_exact_match("74,000", "Tổng tiền: 74,000", field_name='total') == 1
    assert compute_token_f1("Hà Đông Hà Nội", "Trần Phú Hà Đông Hà Nội") > 0.7
    res = evaluate_predictions(
        [{'seller': 'WinMart', 'address': '96A', 'timestamp': '03/12/2026', 'total': '125.000đ'}],
        [{'seller': 'WinMart', 'address': '96A', 'timestamp': 'Ngày: 03/12/2026', 'total': 'Tổng tiền: 125,000'}],
    )
    assert res['macro_em'] == 1.0 and res['macro_f1'] == 1.0


def test_onnx_vietocr_wrapper_parity(tmp_path):
    """Verify ONNXVietOCRCNN drop-in module matches PyTorch output (uses real weights if present, else tiny CNN)."""
    if os.path.exists(VIETOCR_ONNX_PATH):
        wrapper = ONNXVietOCRCNN(VIETOCR_ONNX_PATH)
        out = wrapper(torch.randn(2, 3, REC_IMG_SIZE[0], REC_IMG_SIZE[1]))
        assert out.shape[1] == 2 and out.shape[2] == 256
        return

    # Fresh clone / CI fallback: export a tiny CNN with the same (H'*W', B, C) contract
    class _TinyEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1)

        def forward(self, x):
            return self.conv(x).flatten(2).permute(2, 0, 1)

    pt_model = _TinyEncoder().eval()
    dummy = torch.randn(2, 3, 16, 32)
    onnx_file = str(tmp_path / "tiny_cnn.onnx")
    kwargs = dict(opset_version=17, input_names=['crops'], output_names=['features'])
    try:
        torch.onnx.export(pt_model, dummy, onnx_file, dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(pt_model, dummy, onnx_file, **kwargs)

    wrapper = ONNXVietOCRCNN(onnx_file)
    with torch.no_grad():
        diff = float((pt_model(dummy) - wrapper(dummy)).abs().max())
    assert diff < 1e-4


def test_neural_kie_model_forward_and_decode():
    boxes = [
        _box("BIG C DI AN", 20, 20, 220, 42),
        _box("CTY TNHH EB BINH DUONG", 20, 46, 300, 68),
        _box("Địa chỉ: 15 Thái Hà, Đống Đa, Hà Nội", 20, 80, 420, 102),
        _box("Ngày: 03/12/2026 10:15", 20, 120, 260, 142),
        _box("TỔNG CỘNG: 145.000đ", 20, 220, 280, 242),
    ]
    from src.kie import _build_visual_lines
    grouped = sort_boxes_reading_order(boxes)
    vlines = _build_visual_lines(boxes)
    char_ids, layout_feats = extract_receipt_tensors(vlines, grouped, 500, 300)

    model = ReceiptLineKIEModel().eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(char_ids).unsqueeze(0), torch.from_numpy(layout_feats).unsqueeze(0))
    assert logits.shape == (1, len(vlines), 5)

    # Test deterministic decoding with synthetic perfect probabilities (including 2-line SELLER)
    perfect = np.zeros((5, 5), dtype=np.float32)
    perfect[0, 1] = 0.95  # SELLER line 1
    perfect[1, 1] = 0.92  # SELLER line 2
    perfect[2, 2] = 0.96  # ADDRESS
    perfect[3, 3] = 0.98  # TIMESTAMP
    perfect[4, 4] = 0.97  # TOTAL
    fields = decode_neural_predictions(vlines, perfect)
    assert fields.seller.value == "BIG C DI AN CTY TNHH EB BINH DUONG"
    assert fields.address.value == "15 Thái Hà, Đống Đa, Hà Nội"
    assert fields.timestamp.value == "03/12/2026 10:15"
    assert fields.total_amount_vnd == 145000

    # Verify committed trained checkpoint loads cleanly on CPU and predicts valid structured fields
    if os.path.exists(KIE_PTH_PATH):
        extractor = NeuralKIEExtractor(weights_path=KIE_PTH_PATH, device='cpu')
        pred_fields, lines = extractor.extract(boxes, img_w=500, img_h=300)
        assert len(lines) == 5
        assert pred_fields.timestamp.value == "03/12/2026 10:15"
        assert pred_fields.total_amount_vnd == 145000


# --- 4. Regression Tests for Real MC-OCR Edge Cases ---
def test_decode_image_bytes_exif_and_pixel_limit():
    # Create 60x30 image with EXIF Orientation=6 (rotate 90 CW -> 30x60 upright)
    pil_img = Image.new("RGB", (60, 30), (240, 240, 240))
    exif = pil_img.getexif()
    exif[274] = 6  # Orientation = Rotate 90 CW
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", exif=exif)

    bgr = decode_image_bytes(buf.getvalue())
    assert bgr.shape[:2] == (60, 30)  # height=60, width=30 after EXIF transpose

    with pytest.raises(ValueError, match="pixel limit"):
        decode_image_bytes(buf.getvalue(), max_pixels=1000)
    with pytest.raises(ValueError):
        decode_image_bytes(b"")
    with pytest.raises(ValueError):
        decode_image_bytes(b"not-a-valid-image")


def test_reading_order_outlier_box_no_snowball():
    # One noisy vertical box spanning y=10..310 must NOT merge 4 separate horizontal lines into 1 mega-line
    boxes = [
        _box("NOISY_BORDER", 0, 10, 12, 310),
        _box("WINMART", 40, 20, 200, 42),
        _box("96A Trần Phú", 40, 70, 260, 92),
        _box("10/08/2020 17:12", 40, 130, 260, 152),
        _box("TỔNG TIỀN 42,000", 40, 220, 280, 242),
    ]
    rows = sort_boxes_reading_order(boxes)
    texts = [' '.join(b.text for b in r) for r in rows]
    assert len(rows) >= 4
    assert any("WINMART" in t and "TỔNG TIỀN" not in t for t in texts)


def test_parse_vnd_amount_rejects_dates_barcodes_and_leading_zeros():
    assert parse_vnd_amount("Ngày: 10/08/2020") is None
    assert parse_vnd_amount("Số HĐ: 00012845") is None
    assert parse_vnd_amount("Barcode 8934673606820") is None
    assert parse_vnd_amount("Năm 2026") is None
    assert parse_vnd_amount("Tổng tiền: 42,000 (10/08/2020)") == (42000, "42,000")
    assert parse_vnd_amount("TỔNG CỘNG: VNd359,732") == (359732, "359,732")
    assert parse_vnd_amount("TỔNG TIỀN PHẢI T.TOÁN 101100") == (101100, "101100")

    # Abbreviated Vietnamese total label ("T.TOÁN") and header exclusion ("PHIẾU THANH TOÁN")
    boxes = [
        _box("VINCOMMERCE", 20, 10, 220, 32),
        _box("PHIẾU THANH TOÁN 2026", 20, 42, 260, 64),
        _box("Địa chỉ: 32 Láng Trung, Đống Đa, Hà Nội", 20, 74, 420, 96),
        _box("Ngày: 10/08/2020 17:12", 20, 110, 260, 132),
        _box("TỔNG TIỀN PHẢI T.TOÁN 101100", 20, 220, 340, 242),
    ]
    fields, _ = extract_fields_layout(boxes)
    assert fields.seller.value == "VINCOMMERCE"
    assert fields.total_amount_vnd == 101100


def test_neural_decoder_guards_barcodes_watermarks_and_low_conf_fallback():
    vlines = [
        {'text': 'MINIMART ANAN', 'conf': 0.95, 'y': 20.0},
        {'text': 'Chợ Sủi Phú Thị Gia Lâm', 'conf': 0.92, 'y': 55.0},
        {'text': '2600168024825 234.549 1 234.549', 'conf': 0.90, 'y': 110.0},
        {'text': 'Website: www.minimart.vn', 'conf': 0.89, 'y': 145.0},
        {'text': 'Ngày: 10/08/2020 17:12', 'conf': 0.94, 'y': 180.0},
        {'text': 'TỔNG CỘNG: 42,000', 'conf': 0.96, 'y': 240.0},
        {'text': 'Chụp bằng Galaxy M21', 'conf': 0.85, 'y': 300.0},
    ]
    probs = np.full((len(vlines), 5), 0.01, dtype=np.float32)
    probs[:, 0] = 0.96
    # Deliberately give barcode line high SELLER prob & watermark/website high ADDRESS prob
    probs[0, 1] = 0.88   # true seller
    probs[2, 1] = 0.95   # barcode item row (must be filtered out!)
    probs[1, 2] = 0.85   # true address
    probs[3, 2] = 0.92   # website line (must be filtered out!)
    probs[6, 2] = 0.94   # phone camera watermark (must be filtered out!)
    probs[4, 3] = 0.90   # timestamp
    # Leave TOTAL probs tiny (< 0.15) everywhere so decoder must fall back to find_total()
    probs[2, 4] = 0.08
    probs[5, 4] = 0.05

    fields = decode_neural_predictions(vlines, probs)
    assert fields.seller.value == "MINIMART ANAN"
    assert fields.address.value == "Chợ Sủi Phú Thị Gia Lâm"
    assert fields.timestamp.value == "10/08/2020 17:12"
    assert fields.total_amount_vnd == 42000


def test_evaluate_split_has_zero_leakage():
    from scripts.evaluate import get_held_out_split

    dummy_records = [{'img_id': f'img_{i}.jpg'} for i in range(947)]
    train = get_held_out_split(dummy_records, split='train', limit=0)
    val = get_held_out_split(dummy_records, split='val', limit=0)
    test = get_held_out_split(dummy_records, split='test', limit=0)

    assert len(train) == TRAIN_SPLIT_SIZE
    assert len(val) == VAL_SPLIT_SIZE
    assert len(test) == 947 - TRAIN_SPLIT_SIZE - VAL_SPLIT_SIZE

    train_ids = {r['img_id'] for r in train}
    val_ids = {r['img_id'] for r in val}
    test_ids = {r['img_id'] for r in test}
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_two_column_header_split_and_gio_timestamp():
    from src.kie import extract_timestamp_from_line

    # 2-column VinCommerce header: left logo separated by wide gap from right address stack
    boxes = [
        _box("VM+ QNH 1060-1082 Trần Phú", 250, 20, 400, 40),
        _box("Số 1060-1062 Đường Trần Phú", 250, 48, 400, 68),
        _box("VinCommerce", 100, 76, 205, 96),
        _box("TP. Cẩm Phả, Quảng Ninh", 255, 76, 405, 96),
        _box("NGÀY: 11/08/2020 GIỜ: 17:29:33", 100, 140, 380, 160),
        _box("TỔNG THANH TOÁN:", 100, 320, 250, 342),
        _box("145.000đ", 360, 320, 440, 342),
    ]
    rows = sort_boxes_reading_order(boxes)
    row_texts = [' '.join(b.text for b in r) for r in rows]
    # Left logo & right address must be split into separate rows, while total row stays merged
    assert "VinCommerce" in row_texts
    assert "TP. Cẩm Phả, Quảng Ninh" in row_texts
    assert "TỔNG THANH TOÁN: 145.000đ" in row_texts

    assert extract_timestamp_from_line("NGÀY: 11/08/2020 GIỜ: 17:29:33") == "11/08/2020 17:29:33"
    assert extract_timestamp_from_line("Ngày 09.10.2020 Giờ vào: 18.42") == "09.10.2020 18:42"
    assert extract_timestamp_from_line("Ngày 17 tháng 08 năm 2020") == "Ngày 17 tháng 08 năm 2020"


def test_detect_and_orient_recovers_sideways_page():
    from src.ocr import TextDetector

    # Stub detector returning vertical boxes initially, then horizontal after 90-deg CW rotation
    det = TextDetector(backend='opencv')
    calls = {'n': 0}

    def fake_detect(img):
        calls['n'] += 1
        if calls['n'] == 1:
            # 4 strongly vertical boxes (h=120, w=20)
            return [([[x, 20], [x + 20, 20], [x + 20, 140], [x, 140]], 0.95) for x in (40, 90, 140, 190)]
        # After 90-deg CW rotation, horizontal boxes (w=120, h=20)
        return [([[20, y], [140, y], [140, y + 20], [20, y + 20]], 0.95) for y in (40, 90, 140, 190)]

    det.detect = fake_detect
    det.rapid_cls = None
    sideways = np.full((300, 500, 3), 240, dtype=np.uint8)
    oriented, boxes, rot_deg = det.detect_and_orient(sideways)
    assert rot_deg == 90
    assert oriented.shape[:2] == (500, 300)
    assert len(boxes) == 4
