import logging
import os
import cv2
import numpy as np
import torch
import yaml
from PIL import Image

from src.config import DEVICE, VIETOCR_CFG_PATH, VIETOCR_FINETUNED_PATH, VIETOCR_ONNX_PATH
from src.preprocess import order_quad_points

logger = logging.getLogger(__name__)

MIN_BOX_W = 14
MIN_BOX_H = 10
DEFAULT_REC_BATCH_SIZE = 32


class VietOCRCNNExport(torch.nn.Module):
    """ONNX-safe wrapper around VietOCR VGG backbone (avoids negative perm in transpose(-1, 0))."""

    def __init__(self, vgg_backbone):
        super().__init__()
        self.features = vgg_backbone.features
        self.last_conv_1x1 = vgg_backbone.last_conv_1x1

    def forward(self, x):
        conv = self.features(x)
        conv = self.last_conv_1x1(conv)       # (B, 256, H', W')
        conv = conv.permute(0, 1, 3, 2)       # (B, 256, W', H') matching VietOCR Vgg.forward
        conv = conv.flatten(2)                # (B, 256, W'*H')
        return conv.permute(2, 0, 1)          # (W'*H', B, 256)


class ONNXVietOCRCNN(torch.nn.Module):
    """Drop-in ONNX Runtime CPU replacement for VietOCR's PyTorch VGG19 CNN encoder."""

    def __init__(self, onnx_path):
        super().__init__()
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Cap ORT threads to avoid OpenMP/PyTorch thread oversubscription on CPU
        opts.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 2) // 2))
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            onnx_path, sess_options=opts, providers=['CPUExecutionProvider']
        )
        self.input_name = self.session.get_inputs()[0].name

    def forward(self, x):
        inp = x.detach().cpu().numpy().astype(np.float32)
        out = self.session.run(None, {self.input_name: inp})[0]
        return torch.from_numpy(out).to(x.device)


def crop_polygon(img, quad):
    """Warp a 4-point text box into a clean horizontal crop for text recognition."""
    pts = order_quad_points(quad)
    tl, tr, br, bl = pts

    crop_w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    crop_h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if crop_w < 8 or crop_h < 6:
        return None

    dst = np.array(
        [[0, 0], [crop_w - 1, 0], [crop_w - 1, crop_h - 1], [0, crop_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(pts, dst)
    crop = cv2.warpPerspective(
        img, matrix, (crop_w, crop_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    if crop.shape[0] > crop.shape[1] * 1.6:
        crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return crop


def detect_lines_opencv(img):
    """Simple OpenCV fallback detector using adaptive threshold + horizontal dilation."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img

    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 12
    )
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    kernel_w = max(15, int(w * 0.045))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 2))
    connected = cv2.dilate(cleaned, dilate_kernel, iterations=1)

    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < MIN_BOX_W or bh < MIN_BOX_H:
            continue
        if bh > h * 0.25 or (bw > w * 0.98 and bh > h * 0.15):
            continue

        ink_density = float((cleaned[y:y + bh, x:x + bw] > 0).mean())
        if ink_density < 0.03:
            continue

        quad = [
            [float(x), float(y)],
            [float(x + bw), float(y)],
            [float(x + bw), float(y + bh)],
            [float(x), float(y + bh)],
        ]
        score = round(min(0.99, 0.70 + ink_density), 4)
        boxes.append((quad, score))

    boxes.sort(key=lambda item: (item[0][0][1], item[0][0][0]))
    return boxes


class TextDetector:
    """Text detector: uses PaddleOCR PP-OCRv4 DBNet ONNX (via RapidOCR) with OpenCV fallback."""

    def __init__(self, backend='auto', use_gpu=False):
        self.use_gpu = use_gpu
        self.rapid_det = None
        self.rapid_cls = None
        self.paddle_ocr = None
        self.backend = self._init_backend(backend)

    def _init_backend(self, backend):
        if backend in ('paddle', 'auto'):
            try:
                from rapidocr_onnxruntime import RapidOCR
                try:
                    rapid = RapidOCR(use_det=True, use_cls=True, use_rec=False)
                except TypeError:
                    rapid = RapidOCR()
                # rapidocr-onnxruntime >=1.4 renamed `text_detector` -> `text_det`
                det = getattr(rapid, 'text_det', None) or getattr(rapid, 'text_detector', None)
                if det is None:
                    raise AttributeError("RapidOCR exposes neither 'text_det' nor 'text_detector'")
                self.rapid_det = det
                self.rapid_cls = getattr(rapid, 'text_cls', None) or getattr(rapid, 'text_classifier', None)
                return 'paddle_onnx'
            except Exception as exc:
                logger.warning("RapidOCR detector unavailable (%s); trying PaddleOCR/OpenCV fallback.", exc)
            try:
                from paddleocr import PaddleOCR
                self.paddle_ocr = PaddleOCR(
                    use_angle_cls=False, lang='vi', det=True, rec=False, use_gpu=self.use_gpu
                )
                return 'paddle'
            except Exception as exc:
                if backend == 'paddle':
                    raise
                logger.warning("PaddleOCR unavailable (%s); falling back to OpenCV detector.", exc)

        return 'opencv'

    def detect(self, img):
        if img is None or img.size == 0:
            return []
        if self.backend == 'paddle_onnx':
            bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
            raw_boxes, _ = self.rapid_det(bgr)
            if raw_boxes is None or len(raw_boxes) == 0:
                return []
            results = []
            for poly in raw_boxes:
                if len(poly) < 4:
                    continue
                quad = [[float(pt[0]), float(pt[1])] for pt in poly[:4]]
                results.append((quad, 0.95))
            return results

        if self.backend == 'paddle':
            bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
            res = self.paddle_ocr.ocr(bgr, det=True, rec=False, cls=False)
            if not res or not res[0]:
                return []
            results = []
            for poly in res[0]:
                if len(poly) < 4:
                    continue
                quad = [[float(pt[0]), float(pt[1])] for pt in poly[:4]]
                results.append((quad, 0.95))
            return results

        return detect_lines_opencv(img)

    def detect_and_orient(self, img):
        """
        Detect text boxes and automatically recover 90/180/270-degree rotated receipts:
          1. If >=60% of boxes are vertical (h > 1.45*w), rotate 90 deg CW and re-detect.
          2. Run RapidOCR's ONNX 0/180 angle classifier on up to 12 wide crops;
             if majority are upside-down ('180' with score >= 0.80), rotate 180 deg and re-detect.
        Returns (oriented_img, detected_boxes, rotation_deg).
        """
        rot_deg = 0
        work = img
        boxes = self.detect(work)
        if len(boxes) < 3:
            return work, boxes, 0

        vertical = 0
        horizontal = 0
        for quad, _ in boxes:
            xs = [pt[0] for pt in quad]
            ys = [pt[1] for pt in quad]
            bw = max(xs) - min(xs)
            bh = max(ys) - min(ys)
            if bh > bw * 1.45:
                vertical += 1
            elif bw > bh * 1.45:
                horizontal += 1

        if vertical >= 3 and vertical > horizontal * 1.5:
            rot_deg = 90
            work = cv2.rotate(work, cv2.ROTATE_90_CLOCKWISE)
            boxes = self.detect(work)
            if len(boxes) < 3:
                return work, boxes, rot_deg

        if self.rapid_cls is not None:
            cand = []
            for quad, _ in boxes:
                xs = [pt[0] for pt in quad]
                ys = [pt[1] for pt in quad]
                bw, bh = max(xs) - min(xs), max(ys) - min(ys)
                if bw > bh * 1.5 and bw >= 40 and bh >= 10:
                    crop = crop_polygon(work, quad)
                    if crop is not None:
                        cand.append((bw, crop))
            cand.sort(key=lambda item: item[0], reverse=True)
            sample_crops = [crop for _, crop in cand[:12]]

            if len(sample_crops) >= 3:
                try:
                    _, cls_res, _ = self.rapid_cls(sample_crops)
                    votes_180 = sum(1 for lbl, sc in cls_res if str(lbl) == '180' and float(sc) >= 0.80)
                    votes_0 = sum(1 for lbl, sc in cls_res if str(lbl) == '0' and float(sc) >= 0.80)
                    if votes_180 >= 3 and votes_180 > votes_0 * 1.5:
                        rot_deg = (rot_deg + 180) % 360
                        work = cv2.rotate(work, cv2.ROTATE_180)
                        boxes = self.detect(work)
                except Exception as exc:
                    logger.warning("Angle classifier skipped due to error: %s", exc)

        return work, boxes, rot_deg


class TextRecognizer:
    """
    Vietnamese text recognizer powered by VietOCR (vgg_seq2seq).
    Backends:
      - 'vietocr' / 'auto': runs PyTorch VietOCR on GPU or CPU (default, faster end-to-end)
      - 'vietocr_onnx':     opt-in hybrid mode running VietOCR VGG19 CNN in ONNX Runtime CPU + PyTorch Seq2Seq
    """

    def __init__(
        self,
        backend='auto',
        device=DEVICE,
        vietocr_model='vgg_seq2seq',
        onnx_path=VIETOCR_ONNX_PATH,
    ):
        self.device = device
        self.vietocr_model = vietocr_model
        self.onnx_path = onnx_path

        self.vietocr = self._load_vietocr()
        # Keep hybrid ONNX CNN opt-in ('vietocr_onnx'): isolated CNN is 1.2-1.3x faster on CPU,
        # but hybrid ORT-CNN + PyTorch-Seq2Seq adds thread contention end-to-end.
        if backend == 'vietocr_onnx':
            if os.path.exists(onnx_path):
                self.vietocr.model.cnn = ONNXVietOCRCNN(onnx_path)
                self.backend = 'vietocr_onnx'
            else:
                logger.warning(
                    "Requested backend='vietocr_onnx' but ONNX file not found at %s; falling back to PyTorch 'vietocr'.",
                    onnx_path,
                )
                self.backend = 'vietocr'
        else:
            self.backend = 'vietocr'

    def _load_vietocr(self):
        from vietocr.tool.config import Cfg
        from vietocr.tool.predictor import Predictor

        if os.path.exists(VIETOCR_CFG_PATH):
            with open(VIETOCR_CFG_PATH, encoding='utf-8') as f:
                cfg = Cfg(yaml.safe_load(f))
        else:
            cfg = Cfg.load_config_from_name(self.vietocr_model)
            cfg['cnn']['pretrained'] = False

        cfg['device'] = self.device
        predictor = Predictor(cfg)

        if os.path.exists(VIETOCR_FINETUNED_PATH):
            state = torch.load(VIETOCR_FINETUNED_PATH, map_location=self.device, weights_only=True)
            fp32_state = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in state.items()}
            predictor.model.load_state_dict(fp32_state)
            predictor.model.eval()

        return predictor

    def recognize_batch(self, crops_bgr, batch_size=DEFAULT_REC_BATCH_SIZE):
        """Recognize a batch of BGR cropped text lines -> list of (text, confidence)."""
        if not crops_bgr:
            return []

        results = []
        step = max(1, int(batch_size))
        for start in range(0, len(crops_bgr), step):
            chunk = crops_bgr[start:start + step]
            pil_images = [
                Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                for crop in chunk
            ]
            texts, probs = self.vietocr.predict_batch(pil_images, return_prob=True)
            for text, prob in zip(texts, probs):
                results.append((str(text).strip(), round(float(prob), 4)))
        return results
