import json
import os
import random
import time
import cv2

from src.config import (
    MCOCR_CSV,
    MCOCR_IMG_DIR,
    OCR_CACHE_PATH,
    SEED,
    TRAIN_SPLIT_SIZE,
    VAL_SPLIT_SIZE,
    set_seed,
)
from src.metrics import load_mcocr_csv
from src.ocr import TextDetector, TextRecognizer, crop_polygon
from src.preprocess import preprocess_image


def split_mcocr_records(all_records):
    """Deterministic split of all 947 valid 4-field MC-OCR receipts into train / val / test."""
    shuffled = list(all_records)
    random.Random(SEED).shuffle(shuffled)
    train_recs = shuffled[:TRAIN_SPLIT_SIZE]
    val_recs = shuffled[TRAIN_SPLIT_SIZE:TRAIN_SPLIT_SIZE + VAL_SPLIT_SIZE]
    test_recs = shuffled[TRAIN_SPLIT_SIZE + VAL_SPLIT_SIZE:]
    return train_recs, val_recs, test_recs


def run_ocr_once(img_bgr, detector, recognizer, use_preprocess=True):
    """Run OpenCV preprocess (CLAHE + deskew) + 90/180/270 orientation recovery + DBNet ONNX + VietOCR."""
    t0 = time.perf_counter()
    if use_preprocess:
        # Use CLAHE + deskew (ablation showed unconditional perspective warp hurts CER)
        work_img, q_info = preprocess_image(img_bgr, use_perspective=False, use_deskew=True, use_clahe=True)
        work_img, detected, rot_deg = detector.detect_and_orient(work_img)
        q_info['rotation_corrected_deg'] = rot_deg
    else:
        work_img = img_bgr
        q_info = {
            'blur_score': 0.0,
            'glare_ratio': 0.0,
            'skew_angle_deg': 0.0,
            'perspective_corrected': False,
            'rotation_corrected_deg': 0,
        }
        detected = detector.detect(work_img)

    h, w = work_img.shape[:2]

    valid_quads, det_scores, crops = [], [], []
    for quad, d_score in detected:
        crop = crop_polygon(work_img, quad)
        if crop is not None and crop.shape[0] >= 6 and crop.shape[1] >= 8:
            valid_quads.append(quad)
            det_scores.append(d_score)
            crops.append(crop)

    rec_outputs = recognizer.recognize_batch(crops)
    boxes = []
    for quad, d_score, (text, r_conf) in zip(valid_quads, det_scores, rec_outputs):
        if not text:
            continue
        conf = round(min(1.0, max(0.0, 0.3 * d_score + 0.7 * r_conf)), 4)
        boxes.append({'bbox': quad, 'text': text, 'confidence': conf})

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {'width': w, 'height': h, 'quality': q_info, 'boxes': boxes, 'latency_ms': latency_ms}


def _save_cache_atomic(cache: dict, path: str) -> None:
    tmp_path = f"{path}.tmp"
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(cache, f, ensure_ascii=False)
    os.replace(tmp_path, path)


def main():
    set_seed(SEED)
    all_records = load_mcocr_csv(MCOCR_CSV, img_dir=MCOCR_IMG_DIR, require_all_fields=True)
    train_recs, val_recs, test_recs = split_mcocr_records(all_records)
    print(f"Split 947 valid MC-OCR receipts -> train: {len(train_recs)} | val: {len(val_recs)} | test: {len(test_recs)}", flush=True)

    # Load existing cache if partially built to allow safe resume
    cache = {}
    if os.path.exists(OCR_CACHE_PATH):
        with open(OCR_CACHE_PATH, 'r', encoding='utf-8') as f:
            cache = json.load(f)
        print(f"Resuming from existing cache ({len(cache)} receipts cached)", flush=True)

    detector = TextDetector(backend='auto')
    recognizer = TextRecognizer(backend='vietocr')
    print(f"OCR backend: det:{detector.backend} + rec:{recognizer.backend} ({recognizer.device})", flush=True)

    t_start = time.perf_counter()
    for split_name, recs in [('train', train_recs), ('val', val_recs), ('test', test_recs)]:
        for idx, rec in enumerate(recs, start=1):
            img_id = rec['img_id']
            if img_id in cache:
                continue
            img = cv2.imread(os.path.join(MCOCR_IMG_DIR, img_id))
            if img is None:
                continue

            entry = {
                'img_id': img_id,
                'split': split_name,
                'anno_quality': rec['quality'],
                'gt': rec['gt'],
                'preproc': run_ocr_once(img, detector, recognizer, use_preprocess=True),
            }
            # Also store unpreprocessed OCR on held-out test split for exact raw vs preproc ablation
            if split_name == 'test':
                entry['raw'] = run_ocr_once(img, detector, recognizer, use_preprocess=False)

            cache[img_id] = entry

            if len(cache) % 50 == 0:
                _save_cache_atomic(cache, OCR_CACHE_PATH)
                elapsed = time.perf_counter() - t_start
                print(f"Cached {len(cache)}/{len(all_records)} receipts ({split_name} {idx}/{len(recs)}) | elapsed: {elapsed:.1f}s", flush=True)

    _save_cache_atomic(cache, OCR_CACHE_PATH)
    print(f"Done! Saved OCR cache for {len(cache)} receipts -> {OCR_CACHE_PATH}", flush=True)


if __name__ == '__main__':
    main()
