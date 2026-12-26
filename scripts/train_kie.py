import ast
import copy
import json
import math
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader

from src.config import (
    DEVICE,
    FIELD_NAMES,
    KIE_PTH_PATH,
    MCOCR_CSV,
    OCR_CACHE_PATH,
    RESULTS_DIR,
    SEED,
    WEIGHTS_DIR,
    seed_worker,
    set_seed,
)
from src.kie import (
    SELLER_NOISE,
    TOTAL_STRONG,
    TOTAL_WEAK,
    extract_fields_layout,
    extract_fields_raw,
    is_excluded_total_line,
    is_item_or_barcode_line,
    strip_accents,
)
from src.kie_model import (
    KIE_LABELS,
    LABEL_TO_IDX,
    NUM_KIE_CLASSES,
    ReceiptLineKIEModel,
    build_reading_order_box_items,
    decode_neural_predictions,
    extract_receipt_tensors,
)
from src.metrics import (
    MCOCR_LABEL_MAP,
    compute_cer,
    compute_exact_match,
    compute_token_f1,
    evaluate_predictions,
    normalize_field_value,
)
from src.preprocess import MAX_IMG_SIDE, MIN_SKEW_DEG
from src.schemas import OCRBox

# Training hyperparameters (code2.ipynb style: AdamW + Warmup + CosineAnnealingWarmRestarts + AMP + Cool-down)
EPOCHS = 35
BATCHSIZE = 16
LR = 2e-3
WEIGHT_DECAY = 1e-4
WARMUP_EPOCHS = 5
COOLDOWN_EPOCHS = 5


def _transform_gt_poly_to_preproc(poly_obj, skew_deg, rot_deg):
    """Map raw MC-OCR ground-truth polygon coords into preprocessed+oriented image space."""
    orig_w = poly_obj.get('width', 768)
    orig_h = poly_obj.get('height', 1024)
    seg = poly_obj.get('segmentation', [[]])[0]
    if len(seg) >= 4:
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

    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def _rect_ioa(rect_a, rect_b):
    ax1, ay1, ax2, ay2 = rect_a
    bx1, by1, bx2, by2 = rect_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / min(area_a, area_b)


def label_boxes_with_polygons_and_text(box_items, gt_dict, gt_boxes=None):
    """
    Supervise each OCR box using 2D spatial overlap against MC-OCR `anno_polygons`
    (98.6% spatial hit rate on train/val, immune to OCR typos & duplicate numbers),
    falling back to text alignment if polygon metadata is absent.
    Used ONLY on train/val splits; test split labels are never accessed during training.
    """
    field_to_label = {
        'seller': LABEL_TO_IDX['SELLER'],
        'address': LABEL_TO_IDX['ADDRESS'],
        'timestamp': LABEL_TO_IDX['TIMESTAMP'],
        'total': LABEL_TO_IDX['TOTAL'],
    }

    if gt_boxes:
        labels = []
        for item in box_items:
            rect = item['rect']
            best_cls = LABEL_TO_IDX['OTHER']
            best_ioa = 0.0
            for gt_rect, cls_idx in gt_boxes:
                ioa = _rect_ioa(rect, gt_rect)
                if ioa > best_ioa:
                    best_ioa = ioa
                    best_cls = cls_idx
            labels.append(best_cls if best_ioa >= 0.42 else LABEL_TO_IDX['OTHER'])
        return np.array(labels, dtype=np.int64)

    # Fallback weak text alignment when raw CSV polygons are not present
    labels = []
    for item in box_items:
        line_text = item['text']
        line_norm = strip_accents(line_text)
        row_norm = strip_accents(item.get('row_text', line_text))
        line_toks = set(line_norm.split())
        best_cls = LABEL_TO_IDX['OTHER']
        best_score = 0.0

        for field, cls_idx in field_to_label.items():
            gt_val = gt_dict.get(field, '')
            if not gt_val:
                continue
            if field == 'total':
                if is_excluded_total_line(row_norm):
                    score = 0.0
                else:
                    gt_digits = normalize_field_value(gt_val, 'total')
                    line_digits = normalize_field_value(line_text, 'total')
                    score = (1.0 if any(k in row_norm for k in TOTAL_STRONG + TOTAL_WEAK) else 0.72) if (gt_digits and gt_digits == line_digits) else 0.0
            elif field == 'timestamp':
                gt_ts = normalize_field_value(gt_val, 'timestamp')
                line_ts = normalize_field_value(line_text, 'timestamp')
                score = 1.0 if (gt_ts and gt_ts in line_ts) else compute_token_f1(line_text, gt_val, 'timestamp')
            else:
                if field == 'seller' and (is_item_or_barcode_line(line_text) or any(n in line_norm for n in SELLER_NOISE)):
                    continue
                gt_norm = strip_accents(gt_val)
                gt_toks = set(gt_norm.split())
                if not line_toks or not gt_toks:
                    score = 0.0
                else:
                    overlap = len(line_toks & gt_toks)
                    prec, rec = overlap / float(len(line_toks)), overlap / float(len(gt_toks))
                    tok_f1 = 2 * prec * rec / max(1e-6, prec + rec)
                    char_sim = max(0.0, 1.0 - compute_cer(line_norm, gt_norm))
                    score = max(tok_f1, char_sim)
            if score > best_score:
                best_score = score
                best_cls = cls_idx
        labels.append(best_cls if best_score >= 0.55 else LABEL_TO_IDX['OTHER'])
    return np.array(labels, dtype=np.int64)


def prepare_receipt_sample(entry, include_labels=True, gt_poly_row=None):
    ocr_data = entry['preproc']
    ocr_boxes = [OCRBox(**b) for b in ocr_data['boxes']]
    box_items, box_groups, _ = build_reading_order_box_items(ocr_boxes)
    if not box_items:
        return None

    char_ids, layout_feats = extract_receipt_tensors(
        box_items, box_groups, ocr_data['width'], ocr_data['height']
    )

    line_labels = None
    if include_labels:
        gt_boxes = None
        if gt_poly_row is not None and pd.notna(gt_poly_row.get('anno_polygons')):
            q = ocr_data['quality']
            skew = q.get('skew_angle_deg', 0.0)
            rot = q.get('rotation_corrected_deg', 0)
            polys = ast.literal_eval(str(gt_poly_row['anno_polygons']))
            lbls = str(gt_poly_row['anno_labels']).split('|||')
            field_to_cls = {
                'seller': LABEL_TO_IDX['SELLER'],
                'address': LABEL_TO_IDX['ADDRESS'],
                'timestamp': LABEL_TO_IDX['TIMESTAMP'],
                'total': LABEL_TO_IDX['TOTAL'],
            }
            gt_boxes = []
            for p_obj, raw_lbl in zip(polys, lbls):
                fname = MCOCR_LABEL_MAP.get(raw_lbl.strip().upper())
                if fname in field_to_cls:
                    gt_boxes.append((_transform_gt_poly_to_preproc(p_obj, skew, rot), field_to_cls[fname]))
        line_labels = label_boxes_with_polygons_and_text(box_items, entry['gt'], gt_boxes=gt_boxes)

    return {
        'img_id': entry['img_id'],
        'anno_quality': entry['anno_quality'],
        'quality': ocr_data['quality'],
        'gt': entry['gt'],
        'ocr_boxes': ocr_boxes,
        'visual_lines': box_items,
        'char_ids': char_ids,
        'layout_feats': layout_feats,
        'labels': line_labels,
        'raw_ocr': entry.get('raw'),
    }


class ReceiptKIEDataset(Dataset):
    def __init__(self, samples, heavy_aug=True):
        self.samples = samples
        self.heavy_aug = heavy_aug

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        char_ids = s['char_ids'].copy()
        layout_feats = s['layout_feats'].copy()
        labels = s['labels'].copy()

        # Lightweight augmentation during main training phase (turned off in cool-down epochs)
        if self.heavy_aug:
            # Small jitter on normalized coordinates (first 6 layout features)
            jitter = np.random.normal(0.0, 0.015, size=(layout_feats.shape[0], 6)).astype(np.float32)
            layout_feats[:, :6] = np.clip(layout_feats[:, :6] + jitter, 0.0, 1.5)
            # Random character masking (5%) to simulate OCR character drops
            mask = (np.random.rand(*char_ids.shape) < 0.05) & (char_ids > 1)
            char_ids[mask] = 1

        return torch.from_numpy(char_ids), torch.from_numpy(layout_feats), torch.from_numpy(labels)


def collate_receipts(batch):
    max_lines = max(item[0].shape[0] for item in batch)
    bsz = len(batch)
    char_len = batch[0][0].shape[1]
    feat_dim = batch[0][1].shape[1]

    char_pad = torch.zeros((bsz, max_lines, char_len), dtype=torch.long)
    feat_pad = torch.zeros((bsz, max_lines, feat_dim), dtype=torch.float32)
    label_pad = torch.full((bsz, max_lines), -100, dtype=torch.long)

    for i, (c, f, y) in enumerate(batch):
        n = c.shape[0]
        char_pad[i, :n] = c
        feat_pad[i, :n] = f
        label_pad[i, :n] = y
    return char_pad, feat_pad, label_pad


def update_ema(ema_model, model, decay=0.985):
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def train_one_epoch(model, ema_model, loader, criterion, optimizer, scaler):
    model.train()
    total_loss = 0.0

    for char_ids, layout_feats, labels in loader:
        char_ids = char_ids.to(DEVICE)
        layout_feats = layout_feats.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        with torch.autocast(device_type='cuda' if DEVICE == 'cuda' else 'cpu', enabled=(DEVICE == 'cuda')):
            logits = model(char_ids, layout_feats)  # (B, L, 5)
            loss = criterion(logits.reshape(-1, NUM_KIE_CLASSES), labels.reshape(-1))

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        update_ema(ema_model, model)

        total_loss += loss.item()
    return total_loss / max(1, len(loader))


def evaluate_neural_split(model, samples, criterion=None):
    model.eval()
    total_loss = 0.0
    preds, gts = [], []

    with torch.no_grad():
        for s in samples:
            char_t = torch.from_numpy(s['char_ids']).unsqueeze(0).to(DEVICE)
            feat_t = torch.from_numpy(s['layout_feats']).unsqueeze(0).to(DEVICE)
            logits = model(char_t, feat_t)

            if criterion is not None and s['labels'] is not None:
                lbl_t = torch.from_numpy(s['labels']).unsqueeze(0).to(DEVICE)
                total_loss += criterion(logits.reshape(-1, NUM_KIE_CLASSES), lbl_t.reshape(-1)).item()

            probs = torch.softmax(logits[0], dim=-1).cpu().numpy()
            fields = decode_neural_predictions(s['visual_lines'], probs)
            preds.append({f: getattr(fields, f).value or '' for f in FIELD_NAMES})
            gts.append(s['gt'])

    avg_loss = total_loss / max(1, len(samples))
    metrics = evaluate_predictions(preds, gts)
    return avg_loss, metrics, preds


def plot_training_curves(train_losses, val_losses, val_f1s, save_path):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(14, 5))

    # Subplot 1: Train & Val Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, label='Train Loss', color='blue', linewidth=2)
    plt.plot(epochs, val_losses, label='Val Loss', color='red', linestyle='--', linewidth=2)
    plt.axvline(x=EPOCHS - COOLDOWN_EPOCHS, color='gray', linestyle=':', label='Cool-down start')
    plt.title('ReceiptLineKIEModel Loss Curve (RTX 3060)')
    plt.xlabel('Epochs')
    plt.ylabel('Weighted Cross-Entropy Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)

    # Subplot 2: Val End-to-End Receipt Macro F1
    plt.subplot(1, 2, 2)
    plt.plot(epochs, val_f1s, label='Val Macro Token F1', color='green', marker='o', markersize=4, linewidth=2)
    plt.axvline(x=EPOCHS - COOLDOWN_EPOCHS, color='gray', linestyle=':')
    plt.title('Validation Receipt-Level Macro F1')
    plt.xlabel('Epochs')
    plt.ylabel('Macro F1')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_test_comparison(df, save_path):
    fields = ['macro_f1', 'seller_f1', 'address_f1', 'timestamp_f1', 'total_f1']
    labels = ['Macro F1', 'Seller F1', 'Address F1', 'Timestamp F1', 'Total F1']
    x = np.arange(len(labels))
    width = 0.20

    plt.figure(figsize=(13, 5))
    colors = ['#94a3b8', '#60a5fa', '#2563eb', '#16a34a']
    for i, (_, row) in enumerate(df.iterrows()):
        vals = [row[f] for f in fields]
        offset = (i - 1.5) * width
        plt.bar(x + offset, vals, width=width, label=row['method'], color=colors[i % len(colors)])

    plt.xticks(x, labels)
    plt.ylim(0, 1.05)
    plt.ylabel('Token F1 Score (higher is better)')
    plt.title('Held-Out Test Comparison on All 400 MC-OCR Receipts: Raw vs Rule vs Trained Neural KIE')
    plt.legend()
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    set_seed(SEED)
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    assert os.path.exists(OCR_CACHE_PATH), "Run `python -m scripts.build_ocr_cache` first."
    with open(OCR_CACHE_PATH, 'r', encoding='utf-8') as f:
        cache = json.load(f)

    poly_df_map = {}
    if os.path.exists(MCOCR_CSV):
        raw_df = pd.read_csv(MCOCR_CSV)
        poly_df_map = {str(r['img_id']): r for _, r in raw_df.iterrows()}

    # 1. Load cached train / val / strictly held-out test splits (polygons ONLY passed for train/val)
    train_samples, val_samples, test_samples = [], [], []
    for entry in cache.values():
        split = entry['split']
        gt_row = poly_df_map.get(entry['img_id']) if split != 'test' else None
        sample = prepare_receipt_sample(entry, include_labels=(split != 'test'), gt_poly_row=gt_row)
        if sample is None:
            continue
        if split == 'train':
            train_samples.append(sample)
        elif split == 'val':
            val_samples.append(sample)
        else:
            test_samples.append(sample)

    print(f"Prepared samples -> train: {len(train_samples)} | val: {len(val_samples)} | held-out test: {len(test_samples)}", flush=True)

    # Compute inverse-frequency class weights on train lines only
    all_train_labels = np.concatenate([s['labels'] for s in train_samples])
    counts = np.bincount(all_train_labels, minlength=NUM_KIE_CLASSES).astype(np.float32)
    class_weights = np.sqrt(counts.sum() / np.maximum(1.0, counts))
    class_weights = class_weights / class_weights.mean()
    print("Train line counts:", {KIE_LABELS[i]: int(counts[i]) for i in range(NUM_KIE_CLASSES)}, flush=True)

    train_ds = ReceiptKIEDataset(train_samples, heavy_aug=True)
    dl_gen = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_ds, batch_size=BATCHSIZE, shuffle=True,
        collate_fn=collate_receipts, worker_init_fn=seed_worker,
        generator=dl_gen,
    )

    # 2. Initialize model, EMA shadow model, optimizer, AMP scaler & Warmup + CosineAnnealingWarmRestarts scheduler
    model = ReceiptLineKIEModel().to(DEVICE)
    ema_model = copy.deepcopy(model).eval()
    print(f"ReceiptLineKIEModel params: {sum(p.numel() for p in model.parameters()):,} | device: {DEVICE}", flush=True)

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=DEVICE),
        ignore_index=-100,
        label_smoothing=0.05,
    )
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler('cuda', enabled=(DEVICE == 'cuda'))

    warmup_scheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=WARMUP_EPOCHS)
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, eta_min=1e-5)
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[WARMUP_EPOCHS]
    )

    # 3. Training loop with cool-down phase & EMA model selection on validation split
    train_losses, val_losses, val_f1s = [], [], []
    best_val_f1 = -1.0

    print("\nStarting PyTorch training on GPU...", flush=True)
    for epoch in range(EPOCHS):
        train_ds.heavy_aug = epoch < (EPOCHS - COOLDOWN_EPOCHS)
        train_loss = train_one_epoch(model, ema_model, train_loader, criterion, optimizer, scaler)
        val_loss, val_metrics, _ = evaluate_neural_split(model, val_samples, criterion)
        _, ema_metrics, _ = evaluate_neural_split(ema_model, val_samples, criterion)

        curr_lr = scheduler.get_last_lr()[0]
        scheduler.step()

        live_f1 = val_metrics['macro_f1']
        ema_f1 = ema_metrics['macro_f1']
        use_ema = ema_f1 > live_f1
        best_ep_metrics = ema_metrics if use_ema else val_metrics
        best_ep_f1 = best_ep_metrics['macro_f1']

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_f1s.append(best_ep_f1)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | LR: {curr_lr:.6f} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val Macro F1: {best_ep_f1:.4f} ({'EMA' if use_ema else 'live'} | Seller: {best_ep_metrics['seller_f1']:.4f}, Addr: {best_ep_metrics['address_f1']:.4f})",
            flush=True,
        )

        if best_ep_f1 > best_val_f1:
            best_val_f1 = best_ep_f1
            best_state = ema_model.state_dict() if use_ema else model.state_dict()
            torch.save(best_state, KIE_PTH_PATH)
            print(f"--> Saved best checkpoint to {KIE_PTH_PATH} (Val F1={best_val_f1:.4f})", flush=True)

    plot_training_curves(train_losses, val_losses, val_f1s, os.path.join(RESULTS_DIR, 'kie_train_curves.png'))

    # 4. Final evaluation on ALL 400 strictly held-out test receipts
    print(f"\n--- Full Held-Out Test Evaluation (n = {len(test_samples)} receipts) ---", flush=True)
    model.load_state_dict(torch.load(KIE_PTH_PATH, map_location=DEVICE, weights_only=True))

    gts = [s['gt'] for s in test_samples]
    raw_preds, rule_raw_preds, rule_preproc_preds = [], [], []

    for s in test_samples:
        # Unpreprocessed OCR outputs
        raw_boxes = [OCRBox(**b) for b in s['raw_ocr']['boxes']] if s['raw_ocr'] else s['ocr_boxes']
        raw_fields = extract_fields_raw([b.text for b in raw_boxes])
        raw_preds.append({f: getattr(raw_fields, f).value or '' for f in FIELD_NAMES})

        rule_raw_fields, _ = extract_fields_layout(raw_boxes)
        rule_raw_preds.append({f: getattr(rule_raw_fields, f).value or '' for f in FIELD_NAMES})

        # Preprocessed (CLAHE + deskew) + rule KIE
        rule_pre_fields, _ = extract_fields_layout(s['ocr_boxes'])
        rule_preproc_preds.append({f: getattr(rule_pre_fields, f).value or '' for f in FIELD_NAMES})

    _, neural_metrics, neural_preds = evaluate_neural_split(model, test_samples)

    comparison_rows = []
    for method, m in [
        ('raw_ocr_baseline', evaluate_predictions(raw_preds, gts)),
        ('rule_kie_no_preproc', evaluate_predictions(rule_raw_preds, gts)),
        ('rule_kie_preproc', evaluate_predictions(rule_preproc_preds, gts)),
        ('neural_kie_preproc', neural_metrics),
    ]:
        m['method'] = method
        comparison_rows.append(m)
        print(
            f"{method:22s} | Macro F1: {m['macro_f1']:.4f} | EM: {m['macro_em']:.4f} | CER: {m['macro_cer']:.4f} | "
            f"Seller: {m['seller_f1']:.4f} | Addr: {m['address_f1']:.4f} | TS: {m['timestamp_f1']:.4f} | Total: {m['total_f1']:.4f}",
            flush=True,
        )

    df_comp = pd.DataFrame(comparison_rows)
    lead = ['method', 'macro_f1', 'macro_em', 'macro_cer', 'seller_f1', 'address_f1', 'timestamp_f1', 'total_f1']
    df_comp = df_comp[lead + [c for c in df_comp.columns if c not in lead]]
    df_comp.to_csv(os.path.join(RESULTS_DIR, 'kie_comparison_400.csv'), index=False)
    plot_test_comparison(df_comp, os.path.join(RESULTS_DIR, 'kie_comparison_400.png'))

    # 5. Update error analysis across ALL 400 held-out receipts comparing raw vs best neural_kie
    print(f"\n--- Error Analysis on Full Held-Out Test Set (n = {len(test_samples)}) ---", flush=True)
    buckets, error_cases = {}, []
    for s, raw_p, neu_p in zip(test_samples, raw_preds, neural_preds):
        q = s['quality']
        if q['blur_score'] < 120.0:
            cond = 'blur'
        elif abs(q['skew_angle_deg']) >= 3.0:
            cond = 'rotated'
        elif q['glare_ratio'] >= 0.08:
            cond = 'glare'
        elif s['anno_quality'] < 0.62:
            cond = 'low_quality'
        else:
            cond = 'clean'

        b = buckets.setdefault(cond, {'raw': [], 'neural': [], 'gt': [], 'blur': [], 'glare': []})
        b['raw'].append(raw_p)
        b['neural'].append(neu_p)
        b['gt'].append(s['gt'])
        b['blur'].append(q['blur_score'])
        b['glare'].append(q['glare_ratio'])

        failed = {
            f: {'gt': s['gt'][f], 'pred': neu_p[f], 'cer': round(compute_cer(neu_p[f], s['gt'][f], f), 4)}
            for f in FIELD_NAMES if not compute_exact_match(neu_p[f], s['gt'][f], f)
        }
        if failed:
            error_cases.append({
                'img_id': s['img_id'], 'condition': cond, 'anno_image_quality': round(s['anno_quality'], 3),
                'blur_score': q['blur_score'], 'glare_ratio': q['glare_ratio'],
                'skew_angle_deg': q['skew_angle_deg'], 'failed_fields': failed,
            })

    err_rows = []
    for cond in ('clean', 'rotated', 'glare', 'blur', 'low_quality'):
        if cond not in buckets:
            continue
        d = buckets[cond]
        rm, nm = evaluate_predictions(d['raw'], d['gt']), evaluate_predictions(d['neural'], d['gt'])
        row = {
            'condition': cond, 'count': len(d['gt']),
            'avg_blur_score': round(sum(d['blur']) / len(d['blur']), 1),
            'avg_glare_ratio': round(sum(d['glare']) / len(d['glare']), 4),
            'raw_macro_f1': rm['macro_f1'], 'neural_macro_f1': nm['macro_f1'],
            'raw_macro_em': rm['macro_em'], 'neural_macro_em': nm['macro_em'],
            'neural_macro_cer': nm['macro_cer'], 'f1_gain': round(nm['macro_f1'] - rm['macro_f1'], 4),
        }
        err_rows.append(row)
        print(f"{cond:12s} (n={row['count']:3d}) | Raw F1: {row['raw_macro_f1']:.4f} -> Neural F1: {row['neural_macro_f1']:.4f} ({row['f1_gain']:+.4f}) | CER: {row['neural_macro_cer']:.4f}", flush=True)

    pd.DataFrame(err_rows).to_csv(os.path.join(RESULTS_DIR, 'error_summary.csv'), index=False)
    with open(os.path.join(RESULTS_DIR, 'error_cases.json'), 'w', encoding='utf-8') as f:
        json.dump(error_cases, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
