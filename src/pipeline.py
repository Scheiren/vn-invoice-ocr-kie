import time
import cv2
import numpy as np

from src.config import DEVICE
from src.kie import extract_fields_layout, extract_fields_raw
from src.ocr import TextDetector, TextRecognizer, crop_polygon
from src.preprocess import compute_blur_score, compute_glare_ratio, preprocess_image
from src.schemas import ExtractResponse, OCRBox, QualityMetrics


class InvoiceOCRPipeline:
    """
    Main end-to-end flow:
      1. OpenCV preprocess (resize, perspective, deskew, CLAHE)
      2. Text detection (PaddleOCR DBNet ONNX)
      3. Crop polygons & recognize Vietnamese text (VietOCR)
      4. Layout/rule KIE -> validated Pydantic JSON
    """

    def __init__(self, det_backend='auto', rec_backend='auto', device=DEVICE):
        self.device = device
        self.detector = TextDetector(backend=det_backend, use_gpu=(device == 'cuda'))
        self.recognizer = TextRecognizer(backend=rec_backend, device=device)

    @property
    def backend_label(self):
        return f"det:{self.detector.backend}+rec:{self.recognizer.backend}"

    def run(
        self,
        img_bgr,
        use_preprocess=True,
        use_perspective=True,
        use_deskew=True,
        use_clahe=True,
        layout_kie=True,
    ) -> ExtractResponse:
        start_time = time.perf_counter()

        # 1. Preprocess image (or keep raw image when running raw baseline)
        if use_preprocess:
            work_img, quality_info = preprocess_image(
                img_bgr,
                use_perspective=use_perspective,
                use_deskew=use_deskew,
                use_clahe=use_clahe,
            )
        else:
            work_img = img_bgr
            quality_info = {
                'blur_score': round(compute_blur_score(img_bgr), 2),
                'glare_ratio': round(compute_glare_ratio(img_bgr), 4),
                'skew_angle_deg': 0.0,
                'perspective_corrected': False,
            }

        # 2. Detect text boxes
        detected_boxes = self.detector.detect(work_img)

        # 3. Crop valid boxes and recognize text in one batch
        valid_quads = []
        det_scores = []
        crops = []
        for quad, det_score in detected_boxes:
            crop = crop_polygon(work_img, quad)
            if crop is not None and crop.shape[0] >= 6 and crop.shape[1] >= 8:
                valid_quads.append(quad)
                det_scores.append(det_score)
                crops.append(crop)

        rec_outputs = self.recognizer.recognize_batch(crops)

        ocr_boxes = []
        for quad, det_score, (text, rec_conf) in zip(valid_quads, det_scores, rec_outputs):
            if not text:
                continue
            combined_conf = round(0.3 * det_score + 0.7 * rec_conf, 4)
            combined_conf = min(1.0, max(0.0, combined_conf))
            ocr_boxes.append(OCRBox(bbox=quad, text=text, confidence=combined_conf))

        # 4. Extract 4 invoice fields (layout KIE vs raw baseline)
        if layout_kie:
            fields, raw_lines = extract_fields_layout(ocr_boxes)
        else:
            raw_lines = [box.text for box in ocr_boxes]
            fields = extract_fields_raw(raw_lines)

        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        return ExtractResponse(
            fields=fields,
            raw_lines=raw_lines,
            ocr_boxes=ocr_boxes,
            quality=QualityMetrics(**quality_info),
            backend=self.backend_label,
            preprocess_used=use_preprocess,
            latency_ms=latency_ms,
        )


def draw_ocr_overlay(img_bgr, ocr_boxes):
    """Draw green polygon boxes on a copy of the receipt for UI visualization."""
    vis = img_bgr.copy()
    for box in ocr_boxes:
        pts = np.array(box.bbox, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], isClosed=True, color=(34, 197, 94), thickness=2)
    return vis
