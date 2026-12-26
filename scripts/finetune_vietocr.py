import ast
import json
import math
import os
import random
import time
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn, optim

from src.config import (
    DEVICE,
    MCOCR_CSV,
    MCOCR_IMG_DIR,
    OCR_CACHE_PATH,
    SEED,
    VIETOCR_FINETUNED_PATH,
    WEIGHTS_DIR,
    set_seed,
)
from src.metrics import levenshtein_distance
from src.ocr import crop_polygon
from src.preprocess import MAX_IMG_SIDE, MIN_SKEW_DEG, preprocess_image

EPOCHS = 10
BATCH_SIZE = 16
LR = 8e-5
WEIGHT_DECAY = 1e-4


def _transform_poly_pts(poly_obj, skew_deg, rot_deg):
    orig_w = poly_obj.get('width', 768)
    orig_h = poly_obj.get('height', 1024)
    seg = poly_obj.get('segmentation', [[]])[0]
    if len(seg) >= 8:
        pts = np.asarray([[seg[k], seg[k + 1]] for k in range(0, len(seg), 2)], dtype=np.float64)
    else:
        bx, by, bw, bh = poly_obj['bbox']
        pts = np.asarray([[bx, by], [bx + bw, by], [bx + bw, by + bh], [bx, by + bh]], dtype=np.float64)

    longest = max(orig_h, orig_w)
    if longest > MAX_IMG_SIDE:
        scale = MAX_IMG_SIDE / float(longest)
        w1 = max(1, int(round(orig_w * scale)))
        h1 = max(1, int(round(orig_h * scale)))
        pts[:, 0] *= (w1 / float(orig_w))
        pts[:, 1] *= (h1 / float(orig_h))
    else:
        w1, h1 = orig_w, orig_h

    if abs(skew_deg) >= MIN_SKEW_DEG:
        cx, cy = w1 / 2.0, h1 / 2.0
        rad = math.radians(skew_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        new_w = int(h1 * abs(sin_a) + w1 * abs(cos_a))
        new_h = int(h1 * abs(cos_a) + w1 * abs(sin_a))
        dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
        pts = np.column_stack([cos_a * dx + sin_a * dy + new_w / 2.0, -sin_a * dx + cos_a * dy + new_h / 2.0])
        w1, h1 = new_w, new_h

    if rot_deg == 90:
        pts = np.column_stack([h1 - 1.0 - pts[:, 1], pts[:, 0]])
    elif rot_deg == 180:
        pts = np.column_stack([w1 - 1.0 - pts[:, 0], h1 - 1.0 - pts[:, 1]])
    elif rot_deg == 270:
        pts = np.column_stack([pts[:, 1], w1 - 1.0 - pts[:, 0]])

    rect = cv2.minAreaRect(pts.astype(np.float32))
    box4 = cv2.boxPoints(rect)
    return [[float(p[0]), float(p[1])] for p in box4]


def extract_crops_for_split(cache, df_map, target_split, vocab_chars):
    """Extract real CLAHE+deskewed+oriented polygon crops strictly from train or val split."""
    samples = []
    for img_id, entry in cache.items():
        if entry['split'] != target_split:
            continue
        row = df_map.get(img_id)
        if row is None or pd.isna(row.get('anno_polygons')):
            continue

        img = cv2.imread(os.path.join(MCOCR_IMG_DIR, img_id))
        if img is None:
            continue

        q = entry['preproc']['quality']
        skew = q.get('skew_angle_deg', 0.0)
        rot = q.get('rotation_corrected_deg', 0)

        work, _ = preprocess_image(img, use_perspective=False, use_deskew=True, use_clahe=True)
        if rot == 90:
            work = cv2.rotate(work, cv2.ROTATE_90_CLOCKWISE)
        elif rot == 180:
            work = cv2.rotate(work, cv2.ROTATE_180)
        elif rot == 270:
            work = cv2.rotate(work, cv2.ROTATE_90_COUNTERCLOCKWISE)

        polys = ast.literal_eval(str(row['anno_polygons']))
        texts = str(row['anno_texts']).split('|||')
        for p_obj, raw_txt in zip(polys, texts):
            txt = raw_txt.strip()
            if not txt or len(txt) > 96:
                continue
            if any(ch not in vocab_chars for ch in txt):
                continue
            quad = _transform_poly_pts(p_obj, skew, rot)
            crop = crop_polygon(work, quad)
            if crop is None or crop.shape[0] < 8 or crop.shape[1] < 10:
                continue
            pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            samples.append((pil_crop, txt))
    return samples


def augment_pil_crop(pil_img):
    """Mild thermal-receipt photometric & blur jitter for training crops."""
    arr = np.asarray(pil_img, dtype=np.float32)
    if random.random() < 0.5:
        alpha = random.uniform(0.88, 1.14)
        beta = random.uniform(-12.0, 12.0)
        arr = np.clip(arr * alpha + beta, 0, 255)
    if random.random() < 0.25:
        arr = cv2.GaussianBlur(arr.astype(np.uint8), (3, 3), 0).astype(np.float32)
    return Image.fromarray(arr.astype(np.uint8))


def build_batches(samples, vocab, img_h, min_w, max_w, batch_size=BATCH_SIZE, augment=False):
    from vietocr.tool.translate import resize as v_resize

    processed = []
    for pil_img, txt in samples:
        im = augment_pil_crop(pil_img) if augment else pil_img
        w, h = im.size
        new_w, _ = v_resize(w, h, img_h, min_w, max_w)
        im_resized = im.resize((new_w, img_h), Image.LANCZOS)
        arr = np.asarray(im_resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
        toks = vocab.encode(txt)
        processed.append((new_w, arr, toks))

    if augment:
        # Sort roughly by width with local jitter so batches stay homogeneous without deterministic ordering
        processed.sort(key=lambda x: x[0] + random.randint(-12, 12))
    else:
        processed.sort(key=lambda x: x[0])

    batches = []
    for start in range(0, len(processed), batch_size):
        chunk = processed[start:start + batch_size]
        max_bw = max(item[0] for item in chunk)
        max_len = max(len(item[2]) for item in chunk)

        imgs = np.zeros((len(chunk), 3, img_h, max_bw), dtype=np.float32)
        tgts = np.zeros((len(chunk), max_len), dtype=np.int64)
        for idx, (bw, arr, toks) in enumerate(chunk):
            imgs[idx, :, :, :bw] = arr
            tgts[idx, :len(toks)] = toks
        batches.append((torch.from_numpy(imgs), torch.from_numpy(tgts)))

    if augment:
        random.shuffle(batches)
    return batches


def evaluate_val_cer(predictor, val_samples):
    predictor.model.eval()
    pil_list = [im for im, _ in val_samples]
    gt_list = [txt for _, txt in val_samples]

    preds = []
    step = 32
    with torch.no_grad():
        for i in range(0, len(pil_list), step):
            texts = predictor.predict_batch(pil_list[i:i + step], return_prob=False)
            preds.extend(texts)

    total_dist = 0
    total_chars = 0
    exact = 0
    for pred, gt in zip(preds, gt_list):
        p_s, g_s = str(pred).strip(), gt.strip()
        if p_s == g_s:
            exact += 1
        total_dist += levenshtein_distance(p_s, g_s)
        total_chars += max(1, len(g_s))

    cer = total_dist / float(max(1, total_chars))
    em = exact / float(max(1, len(gt_list)))
    return cer, em


def main():
    set_seed(SEED)
    os.makedirs(WEIGHTS_DIR, exist_ok=True)

    # Start cleanly from base pretrained VietOCR (ignore any existing fine-tuned file when re-running)
    from vietocr.tool.config import Cfg
    from vietocr.tool.predictor import Predictor

    cfg = Cfg.load_config_from_name('vgg_seq2seq')
    cfg['cnn']['pretrained'] = False
    cfg['device'] = DEVICE
    predictor = Predictor(cfg)

    vocab = predictor.vocab
    vocab_chars = set(vocab.c2i.keys())
    img_h = cfg['dataset']['image_height']
    min_w = cfg['dataset']['image_min_width']
    max_w = cfg['dataset']['image_max_width']

    raw_df = pd.read_csv(MCOCR_CSV)
    df_map = {str(r['img_id']): r for _, r in raw_df.iterrows()}
    with open(OCR_CACHE_PATH, encoding='utf-8') as f:
        cache = json.load(f)

    print("Extracting train & val crops (test split strictly untouched)...", flush=True)
    t0 = time.perf_counter()
    train_samples = extract_crops_for_split(cache, df_map, 'train', vocab_chars)
    val_samples = extract_crops_for_split(cache, df_map, 'val', vocab_chars)
    print(f"Extracted train crops: {len(train_samples)} | val crops: {len(val_samples)} in {time.perf_counter()-t0:.1f}s", flush=True)

    base_cer, base_em = evaluate_val_cer(predictor, val_samples)
    print(f"[Epoch 00 - Pretrained VietOCR] Val Crop CER: {base_cer:.4f} | Val Crop EM: {base_em:.4f}", flush=True)

    model = predictor.model
    # Freeze early VGG conv blocks so low-level edge filters do not overfit on 2.7k crops
    for param in list(model.cnn.model.features.parameters())[:10]:
        param.requires_grad = False

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=5e-6)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad, label_smoothing=0.05)

    best_cer = base_cer
    for epoch in range(1, EPOCHS + 1):
        ep_t0 = time.perf_counter()
        batches = build_batches(train_samples, vocab, img_h, min_w, max_w, batch_size=BATCH_SIZE, augment=(epoch <= EPOCHS - 2))
        model.train()
        total_loss = 0.0

        for imgs, tgts in batches:
            imgs = imgs.to(DEVICE)
            tgts = tgts.to(DEVICE)
            tgt_input = tgts[:, :-1].transpose(0, 1).contiguous()  # (T, B)
            tgt_output = tgts[:, 1:].contiguous()                  # (B, T)

            optimizer.zero_grad()
            logits = model(imgs, tgt_input, tgt_key_padding_mask=None)  # (B, T, V)
            loss = criterion(logits.reshape(-1, logits.shape[-1]), tgt_output.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / max(1, len(batches))
        val_cer, val_em = evaluate_val_cer(predictor, val_samples)
        dt = time.perf_counter() - ep_t0

        print(
            f"Epoch {epoch:02d}/{EPOCHS} ({dt:.1f}s) | Train Loss: {avg_loss:.4f} | "
            f"Val Crop CER: {val_cer:.4f} | Val Crop EM: {val_em:.4f}",
            flush=True,
        )

        if val_cer < best_cer:
            best_cer = val_cer
            # Save compact fp16 state_dict (~42.7 MB, GitHub-friendly <50 MB with <1e-4 diff)
            fp16_state = {
                k: (v.detach().cpu().half() if torch.is_floating_point(v) else v.detach().cpu())
                for k, v in model.state_dict().items()
            }
            torch.save(fp16_state, VIETOCR_FINETUNED_PATH)
            size_mb = os.path.getsize(VIETOCR_FINETUNED_PATH) / (1024 * 1024)
            print(f"--> Saved improved VietOCR checkpoint ({size_mb:.1f} MB, Val CER={best_cer:.4f})", flush=True)

    print(f"\nDone! Pretrained Val CER={base_cer:.4f} -> Best Fine-Tuned Val CER={best_cer:.4f}", flush=True)


if __name__ == '__main__':
    main()
