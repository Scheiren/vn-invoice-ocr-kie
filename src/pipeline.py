import os
import time
import cv2
import numpy as np

from src.config import DEVICE, KIE_PTH_PATH
from src.kie import extract_fields_layout, extract_fields_raw
from src.ocr import TextDetector, TextRecognizer, crop_polygon
from src.preprocess import compute_blur_score, compute_glare_ratio, preprocess_image
from src.schemas import ExtractResponse, OCRBox, QualityMetrics


VALID_KIE_MODES = {'auto', 'neural', 'rule', 'raw'}


class InvoiceOCRPipeline:
    """
    Main end-to-end flow:
      1. OpenCV preprocess (resize, CLAHE, deskew; optional perspective)
      2. Text detection (PaddleOCR DBNet ONNX)
      3. Crop polygons & recognize Vietnamese text (VietOCR)
      4. KIE extraction ('neural' PyTorch BiGRU, 'rule' 2D layout/regex, or 'raw' baseline)
    """

    def __init__(self, det_backend='auto', rec_backend='auto', kie_mode='auto', device=DEVICE):
        self.device = device
        self.detector = TextDetector(backend=det_backend, use_gpu=(device == 'cuda'))
        self.recognizer = TextRecognizer(backend=rec_backend, device=device)

        self.neural_kie = None
        if kie_mode == 'neural' or (kie_mode == 'auto' and os.path.exists(KIE_PTH_PATH)):
            from src.kie_model import NeuralKIEExtractor
            self.neural_kie = NeuralKIEExtractor(weights_path=KIE_PTH_PATH, device=device)
            self.default_kie_mode = 'neural'
        else:
            self.default_kie_mode = 'rule'

    @property
    def backend_label(self):
        return f"det:{self.detector.backend}+rec:{self.recognizer.backend}+kie:{self.default_kie_mode}"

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
        if img_bgr is None or img_bgr.size == 0:
            raise ValueError("Input image is empty")

        start_time = time.perf_counter()

        # 1. Preprocess image (default: CLAHE + deskew; perspective opt-in)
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

        # 2. Detect text boxes (with automatic 90/180/270 page orientation recovery when preprocessing is on)
        if use_preprocess:
            work_img, detected_boxes, rot_deg = self.detector.detect_and_orient(work_img)
            quality_info['rotation_corrected_deg'] = rot_deg
        else:
            detected_boxes = self.detector.detect(work_img)
            quality_info['rotation_corrected_deg'] = 0

        img_h, img_w = work_img.shape[:2]

        # 3. Crop valid boxes and recognize text in one batch
        valid_quads, det_scores, crops = [], [], []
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
            combined_conf = min(1.0, max(0.0, round(0.3 * det_score + 0.7 * rec_conf, 4)))
            ocr_boxes.append(OCRBox(bbox=quad, text=text, confidence=combined_conf))

        # 4. Extract 4 invoice fields (neural BiGRU vs layout/rule vs raw baseline)
        if kie_mode is not None and kie_mode not in VALID_KIE_MODES:
            raise ValueError(f"Unsupported kie_mode '{kie_mode}'. Choose from {sorted(VALID_KIE_MODES)}.")

        if kie_mode in (None, 'auto'):
            requested_mode = self.default_kie_mode if layout_kie else 'raw'
        else:
            requested_mode = kie_mode

        if requested_mode == 'neural' and self.neural_kie is None and os.path.exists(KIE_PTH_PATH):
            from src.kie_model import NeuralKIEExtractor
            self.neural_kie = NeuralKIEExtractor(weights_path=KIE_PTH_PATH, device=self.device)

        if requested_mode == 'neural' and self.neural_kie is not None:
            effective_mode = 'neural'
            fields, raw_lines = self.neural_kie.extract(ocr_boxes, img_w, img_h)
        elif requested_mode == 'raw':
            effective_mode = 'raw'
            raw_lines = [box.text for box in ocr_boxes]
            fields = extract_fields_raw(raw_lines)
        else:
            effective_mode = 'rule'
            fields, raw_lines = extract_fields_layout(ocr_boxes)

        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        run_backend = f"det:{self.detector.backend}+rec:{self.recognizer.backend}+kie:{effective_mode}"

        return ExtractResponse(
            fields=fields,
            raw_lines=raw_lines,
            ocr_boxes=ocr_boxes,
            quality=QualityMetrics(**quality_info),
            backend=run_backend,
            preprocess_used=use_preprocess,
            latency_ms=latency_ms,
        )


def draw_ocr_overlay(img_bgr, ocr_boxes):
    """Draw confidence-colored polygon boxes on a copy of the receipt for UI visualization."""
    vis = img_bgr.copy()
    for box in ocr_boxes:
        pts = np.array(box.bbox, dtype=np.int32).reshape((-1, 1, 2))
        if box.confidence >= 0.85:
            color = (94, 197, 34)    # BGR emerald (high confidence)
        elif box.confidence >= 0.65:
            color = (11, 158, 245)   # BGR amber (medium confidence)
        else:
            color = (68, 68, 239)    # BGR red (low confidence)
        cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=2)
    return vis
