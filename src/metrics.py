import os
import re
import unicodedata
import pandas as pd

from src.config import FIELD_NAMES

MCOCR_LABEL_MAP = {
    'SELLER': 'seller',
    'ADDRESS': 'address',
    'TIMESTAMP': 'timestamp',
    'TOTAL_COST': 'total',
}
DATE_EXTRACT_RE = re.compile(
    r'\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}(?:[\s\-_,]+\d{1,2}:\d{2}(?::\d{2})?)?'
)


def normalize_text(text):
    if text is None:
        return ''
    cleaned = unicodedata.normalize('NFC', str(text)).strip().lower()
    return re.sub(r'\s+', ' ', cleaned)


def normalize_field_value(text, field_name=None):
    """Normalize predicted and ground-truth field strings for fair MC-OCR scoring."""
    raw = str(text or '')
    if field_name == 'total':
        nums = re.findall(r'\d{1,3}(?:[.,]\d{3})+|\d{4,8}', raw)
        if nums:
            return re.sub(r'[^\d]', '', nums[-1])
        return re.sub(r'[^\d]', '', raw)

    if field_name == 'timestamp':
        match = DATE_EXTRACT_RE.search(raw)
        if match:
            return re.sub(r'[\s\-_,]+', ' ', match.group(0).strip())

    return normalize_text(raw)


def levenshtein_distance(s1, s2):
    if s1 == s2:
        return 0
    if not s1:
        return len(s2)
    if not s2:
        return len(s1)

    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, start=1):
        curr = [i]
        for j, c2 in enumerate(s2, start=1):
            cost = 0 if c1 == c2 else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(pred, target, field_name=None):
    """Character Error Rate = edit_distance / len(target)."""
    pred_norm = normalize_field_value(pred, field_name)
    target_norm = normalize_field_value(target, field_name)
    if not target_norm:
        return 0.0 if not pred_norm else 1.0
    return levenshtein_distance(pred_norm, target_norm) / len(target_norm)


def compute_exact_match(pred, target, field_name=None):
    pred_norm = normalize_field_value(pred, field_name)
    target_norm = normalize_field_value(target, field_name)
    return int(pred_norm == target_norm and target_norm != '')


def compute_token_f1(pred, target, field_name=None):
    if field_name == 'total':
        return float(compute_exact_match(pred, target, field_name='total'))

    pred_tokens = normalize_field_value(pred, field_name).split()
    target_tokens = normalize_field_value(target, field_name).split()
    if not target_tokens and not pred_tokens:
        return 1.0
    if not target_tokens or not pred_tokens:
        return 0.0

    target_counts = {}
    for tok in target_tokens:
        target_counts[tok] = target_counts.get(tok, 0) + 1

    overlap = 0
    for tok in pred_tokens:
        if target_counts.get(tok, 0) > 0:
            overlap += 1
            target_counts[tok] -= 1

    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(target_tokens)
    return 2.0 * precision * recall / (precision + recall)


def load_mcocr_csv(csv_path, img_dir=None, require_all_fields=True):
    """Load real Kaggle MC-OCR 2021 ground-truth annotations from mcocr_train_df.csv."""
    df = pd.read_csv(csv_path)
    records = []

    for _, row in df.iterrows():
        img_id = str(row['img_id'])
        if img_dir and not os.path.exists(os.path.join(img_dir, img_id)):
            continue
        if pd.isna(row.get('anno_texts')) or pd.isna(row.get('anno_labels')):
            continue

        texts = str(row['anno_texts']).split('|||')
        labels = str(row['anno_labels']).split('|||')

        grouped = {field: [] for field in FIELD_NAMES}
        for txt, lbl in zip(texts, labels):
            field_name = MCOCR_LABEL_MAP.get(lbl.strip().upper())
            if field_name and txt.strip():
                grouped[field_name].append(txt.strip())

        gt = {field: ' '.join(vals) for field, vals in grouped.items()}
        if require_all_fields and not all(gt[field] for field in FIELD_NAMES):
            continue

        records.append({
            'img_id': img_id,
            'quality': float(row.get('anno_image_quality', 0.7)),
            'gt': gt,
        })
    return records


def evaluate_predictions(pred_records, gt_records):
    """Compute per-field and macro Exact Match, CER, and Token F1."""
    assert len(pred_records) == len(gt_records), "Prediction and GT lengths must match"
    num_samples = max(1, len(gt_records))

    summary = {}
    field_ems = []
    field_cers = []
    field_f1s = []

    for field in FIELD_NAMES:
        ems = []
        cers = []
        f1s = []
        for pred, gt in zip(pred_records, gt_records):
            p_val = pred.get(field) or ''
            t_val = gt.get(field) or ''
            ems.append(compute_exact_match(p_val, t_val, field_name=field))
            cers.append(compute_cer(p_val, t_val, field_name=field))
            f1s.append(compute_token_f1(p_val, t_val, field_name=field))

        avg_em = sum(ems) / num_samples
        avg_cer = sum(cers) / num_samples
        avg_f1 = sum(f1s) / num_samples

        summary[f'{field}_em'] = round(avg_em, 4)
        summary[f'{field}_cer'] = round(avg_cer, 4)
        summary[f'{field}_f1'] = round(avg_f1, 4)

        field_ems.append(avg_em)
        field_cers.append(avg_cer)
        field_f1s.append(avg_f1)

    summary['macro_em'] = round(sum(field_ems) / len(FIELD_NAMES), 4)
    summary['macro_cer'] = round(sum(field_cers) / len(FIELD_NAMES), 4)
    summary['macro_f1'] = round(sum(field_f1s) / len(FIELD_NAMES), 4)
    return summary
