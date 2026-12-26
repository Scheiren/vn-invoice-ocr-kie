import argparse
import json
import os
import random
import cv2
import pandas as pd

from src.config import (
    FIELD_NAMES,
    MCOCR_CSV,
    MCOCR_IMG_DIR,
    RESULTS_DIR,
    SEED,
    TRAIN_SPLIT_SIZE,
    VAL_SPLIT_SIZE,
    set_seed,
)
from src.kie import extract_fields_raw
from src.metrics import compute_cer, compute_exact_match, evaluate_predictions, load_mcocr_csv
from src.pipeline import InvoiceOCRPipeline


def get_held_out_split(all_records, split='test', limit=200):
    """
    Deterministic, leak-free split aligned with scripts/build_ocr_cache.py and train_kie.py:
      - train: [0 : TRAIN_SPLIT_SIZE]
      - val / dev: [TRAIN_SPLIT_SIZE : TRAIN_SPLIT_SIZE + VAL_SPLIT_SIZE]
      - test: [TRAIN_SPLIT_SIZE + VAL_SPLIT_SIZE :] (400 strictly held-out receipts)
    """
    shuffled = list(all_records)
    random.Random(SEED).shuffle(shuffled)

    val_end = TRAIN_SPLIT_SIZE + VAL_SPLIT_SIZE
    if split == 'train':
        chosen = shuffled[:TRAIN_SPLIT_SIZE]
    elif split in ('val', 'dev'):
        chosen = shuffled[TRAIN_SPLIT_SIZE:val_end]
    else:
        chosen = shuffled[val_end:]

    if limit and limit < len(chosen):
        return chosen[:limit]
    return chosen


def classify_condition(quality_metrics, anno_quality):
    if quality_metrics.blur_score < 120.0:
        return 'blur'
    if abs(quality_metrics.skew_angle_deg) >= 3.0:
        return 'rotated'
    if quality_metrics.glare_ratio >= 0.08:
        return 'glare'
    if anno_quality < 0.62:
        return 'low_quality'
    return 'clean'


def fields_to_dict(fields):
    return {field: getattr(fields, field).value or '' for field in FIELD_NAMES}


def plot_ablation_chart(df, save_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.bar(df['config'], df['macro_f1'], color='#2563eb', alpha=0.85, label='Macro F1')
    plt.plot(df['config'], df['macro_em'], color='#16a34a', marker='o', linewidth=2, label='Macro EM')
    plt.xticks(rotation=20, ha='right')
    plt.ylim(0, 1.05)
    plt.ylabel('Score')
    plt.title('Held-Out MC-OCR Preprocessing & KIE Ablation')
    plt.legend()
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)

    plt.subplot(1, 2, 2)
    plt.bar(df['config'], df['macro_cer'], color='#dc2626', alpha=0.85)
    plt.xticks(rotation=20, ha='right')
    plt.ylabel('Macro CER (lower is better)')
    plt.title('Character Error Rate on Held-Out MC-OCR')
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def run_ablation_and_errors(pipeline, records, img_dir, write_error_log=True):
    rows = []
    gts = [rec['gt'] for rec in records]

    # 1. Single unpreprocessed OCR pass -> evaluate BOTH raw_ocr_baseline & layout_no_preproc
    raw_preds = []
    layout_preds = []
    raw_latencies = []
    for rec in records:
        img = cv2.imread(os.path.join(img_dir, rec['img_id']))
        res = pipeline.run(img, use_preprocess=False, layout_kie=True)
        layout_preds.append(fields_to_dict(res.fields))
        raw_fields = extract_fields_raw([b.text for b in res.ocr_boxes])
        raw_preds.append(fields_to_dict(raw_fields))
        raw_latencies.append(res.latency_ms)

    avg_raw_lat = round(sum(raw_latencies) / max(1, len(raw_latencies)), 2)
    for name, preds in [('raw_ocr_baseline', raw_preds), ('layout_no_preproc', layout_preds)]:
        m = evaluate_predictions(preds, gts)
        m['config'] = name
        m['avg_latency_ms'] = avg_raw_lat
        rows.append(m)
        print(f"{name:20s} | F1: {m['macro_f1']:.4f} | EM: {m['macro_em']:.4f} | CER: {m['macro_cer']:.4f} | {avg_raw_lat:.1f} ms", flush=True)

    # 2. Preprocessing variants (reusing full_pipeline outputs directly for error analysis)
    preproc_variants = [
        ('+perspective', dict(use_perspective=True, use_deskew=False, use_clahe=False)),
        ('+deskew', dict(use_perspective=False, use_deskew=True, use_clahe=False)),
        ('+clahe', dict(use_perspective=False, use_deskew=False, use_clahe=True)),
        ('full_pipeline', dict(use_perspective=True, use_deskew=True, use_clahe=True)),
    ]

    full_results = []
    for name, flags in preproc_variants:
        preds = []
        latencies = []
        for rec in records:
            img = cv2.imread(os.path.join(img_dir, rec['img_id']))
            res = pipeline.run(img, use_preprocess=True, layout_kie=True, **flags)
            preds.append(fields_to_dict(res.fields))
            latencies.append(res.latency_ms)
            if name == 'full_pipeline':
                full_results.append(res)

        m = evaluate_predictions(preds, gts)
        m['config'] = name
        m['avg_latency_ms'] = round(sum(latencies) / max(1, len(latencies)), 2)
        rows.append(m)
        print(
            f"{name:20s} | F1: {m['macro_f1']:.4f} | EM: {m['macro_em']:.4f} | "
            f"CER: {m['macro_cer']:.4f} | {m['avg_latency_ms']:.1f} ms",
            flush=True,
        )

    df = pd.DataFrame(rows)
    lead_cols = ['config', 'macro_f1', 'macro_em', 'macro_cer', 'avg_latency_ms']
    df = df[lead_cols + [c for c in df.columns if c not in lead_cols]]
    df.to_csv(os.path.join(RESULTS_DIR, 'ablation.csv'), index=False)
    plot_ablation_chart(df, os.path.join(RESULTS_DIR, 'ablation.png'))

    if not write_error_log:
        return

    # 3. Error analysis by visual degradation bucket (no duplicate OCR passes)
    print("\n--- Error Analysis by Measured Degradation ---", flush=True)
    buckets = {}
    error_cases = []
    for rec, raw_pred, full_res in zip(records, raw_preds, full_results):
        cond = classify_condition(full_res.quality, rec['quality'])
        full_pred = fields_to_dict(full_res.fields)

        if cond not in buckets:
            buckets[cond] = {'raw': [], 'full': [], 'gt': [], 'blur': [], 'glare': []}
        buckets[cond]['raw'].append(raw_pred)
        buckets[cond]['full'].append(full_pred)
        buckets[cond]['gt'].append(rec['gt'])
        buckets[cond]['blur'].append(full_res.quality.blur_score)
        buckets[cond]['glare'].append(full_res.quality.glare_ratio)

        failed_fields = {}
        for field in FIELD_NAMES:
            if not compute_exact_match(full_pred[field], rec['gt'][field], field_name=field):
                failed_fields[field] = {
                    'gt': rec['gt'][field],
                    'pred': full_pred[field],
                    'cer': round(compute_cer(full_pred[field], rec['gt'][field], field_name=field), 4),
                }
        if failed_fields:
            error_cases.append({
                'img_id': rec['img_id'],
                'condition': cond,
                'anno_image_quality': round(rec['quality'], 3),
                'blur_score': full_res.quality.blur_score,
                'glare_ratio': full_res.quality.glare_ratio,
                'skew_angle_deg': full_res.quality.skew_angle_deg,
                'perspective_corrected': full_res.quality.perspective_corrected,
                'failed_fields': failed_fields,
            })

    summary = []
    for cond in ('clean', 'rotated', 'glare', 'blur', 'low_quality'):
        if cond not in buckets:
            continue
        data = buckets[cond]
        raw_m = evaluate_predictions(data['raw'], data['gt'])
        full_m = evaluate_predictions(data['full'], data['gt'])
        row = {
            'condition': cond,
            'count': len(data['gt']),
            'avg_blur_score': round(sum(data['blur']) / len(data['blur']), 1),
            'avg_glare_ratio': round(sum(data['glare']) / len(data['glare']), 4),
            'raw_macro_f1': raw_m['macro_f1'],
            'full_macro_f1': full_m['macro_f1'],
            'raw_macro_em': raw_m['macro_em'],
            'full_macro_em': full_m['macro_em'],
            'full_macro_cer': full_m['macro_cer'],
            'f1_gain': round(full_m['macro_f1'] - raw_m['macro_f1'], 4),
        }
        summary.append(row)
        print(
            f"{cond:12s} (n={row['count']:3d}) | Raw F1: {row['raw_macro_f1']:.4f} -> "
            f"Full F1: {row['full_macro_f1']:.4f} ({row['f1_gain']:+.4f}) | CER: {row['full_macro_cer']:.4f}",
            flush=True,
        )

    pd.DataFrame(summary).to_csv(os.path.join(RESULTS_DIR, 'error_summary.csv'), index=False)
    with open(os.path.join(RESULTS_DIR, 'error_cases.json'), 'w', encoding='utf-8') as f:
        json.dump(error_cases, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description='Evaluate OCR & KIE ablations on held-out Kaggle MC-OCR 2021.')
    parser.add_argument('--csv', default=MCOCR_CSV)
    parser.add_argument('--img-dir', default=MCOCR_IMG_DIR)
    parser.add_argument('--split', choices=['train', 'val', 'dev', 'test'], default='test')
    parser.add_argument('--limit', type=int, default=200, help='Number of receipts from split (0 = all in split)')
    parser.add_argument('--det-backend', default='auto')
    parser.add_argument('--rec-backend', default='auto')
    parser.add_argument('--kie-mode', choices=['auto', 'neural', 'rule'], default='rule')
    parser.add_argument('--skip-error-log', action='store_true', help='Only update ablation.csv/png without overwriting 400-receipt error logs')
    args = parser.parse_args()

    set_seed(SEED)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_records = load_mcocr_csv(args.csv, img_dir=args.img_dir, require_all_fields=True)
    records = get_held_out_split(all_records, split=args.split, limit=args.limit)
    pipeline = InvoiceOCRPipeline(
        det_backend=args.det_backend,
        rec_backend=args.rec_backend,
        kie_mode=args.kie_mode,
    )
    print(
        f"Evaluating split='{args.split}' ({len(records)} held-out receipts / {len(all_records)} total) "
        f"| backend: {pipeline.backend_label}",
        flush=True,
    )

    print("\n--- Preprocessing & KIE Ablations ---")
    run_ablation_and_errors(pipeline, records, args.img_dir, write_error_log=not args.skip_error_log)


if __name__ == '__main__':
    main()
