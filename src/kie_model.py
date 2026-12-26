import os
import re
import numpy as np
import torch
from torch import nn

from src.config import DEVICE, KIE_PTH_PATH
from src.kie import (
    ADDRESS_CITY_KWS,
    ADDRESS_STRONG_KWS,
    CONTACT_NOISE,
    MONEY_PATTERN,
    SELLER_NOISE,
    TIMESTAMP_PATTERNS,
    TOTAL_STRONG,
    TOTAL_WEAK,
    WATERMARK_NOISE,
    extract_timestamp_from_line,
    find_seller,
    find_timestamp,
    find_total,
    is_excluded_total_line,
    is_item_or_barcode_line,
    parse_vnd_amount,
    sort_boxes_reading_order,
    strip_accents,
)
from src.schemas import FieldResult, InvoiceFields

# 5-class box/line-level KIE taxonomy
KIE_LABELS = ['OTHER', 'SELLER', 'ADDRESS', 'TIMESTAMP', 'TOTAL']
LABEL_TO_IDX = {name: i for i, name in enumerate(KIE_LABELS)}
NUM_KIE_CLASSES = len(KIE_LABELS)

MAX_CHAR_LEN = 64
NUM_LAYOUT_FEATS = 26

# Compact Vietnamese + ASCII character vocabulary (0 = padding, 1 = unknown)
_CHARS = (
    " !\"#$%&'()*+,-./0123456789:;<=>?@"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    "ÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚÝàáâãèéêìíòóôõùúýĂăĐđĨĩŨũƠơƯư"
    "ẠạẢảẤấẦầẨẩẪẫẬậẮắẰằẲẳẴẵẶặẸẹẺẻẼẽẾếỀềỂểỄễỆệỈỉỊị"
    "ỌọỎỏỐốỒồỔổỖỗỘộỚớỜờỞởỠỡỢợỤụỦủỨứỪừỬửỮữỰựỲỳỴỵỶỷỸỹ"
)
CHAR_TO_ID = {ch: i + 2 for i, ch in enumerate(_CHARS)}
CHAR_VOCAB_SIZE = len(_CHARS) + 2


def encode_line_chars(text, max_len=MAX_CHAR_LEN):
    """Map characters in an OCR box/line to fixed-length integer IDs."""
    ids = [CHAR_TO_ID.get(ch, 1) for ch in text[:max_len]]
    if len(ids) < max_len:
        ids.extend([0] * (max_len - len(ids)))
    return ids


def _item_bbox(box_group):
    xs = [pt[0] for b in box_group for pt in b.bbox]
    ys = [pt[1] for b in box_group for pt in b.bbox]
    return min(xs), min(ys), max(xs), max(ys)


def build_reading_order_box_items(ocr_boxes):
    """
    Order individual OCR boxes top-to-bottom by visual row, left-to-right within each row,
    attaching row-level context so box-level KIE separates 2-column headers ('VinCommerce' | Address)
    while retaining full horizontal row context ('Tổng tiền:' | '74,000').
    """
    rows = sort_boxes_reading_order(ocr_boxes, split_header_columns=False)
    items = []
    groups = []
    num_rows = len(rows)

    for r_idx, row in enumerate(rows):
        row_text = ' '.join(b.text.strip() for b in row if b.text.strip())
        row_len = len(row)
        for c_idx, box in enumerate(row):
            x1, y1, x2, y2 = _item_bbox([box])
            items.append({
                'text': box.text.strip(),
                'conf': float(box.confidence),
                'y': 0.5 * (y1 + y2),
                'row_idx': r_idx,
                'num_rows': num_rows,
                'col_idx': c_idx,
                'row_len': row_len,
                'row_text': row_text,
                'rect': (x1, y1, x2, y2),
            })
            groups.append([box])

    return items, groups, rows


def extract_receipt_tensors(visual_items, grouped_boxes, img_w, img_h):
    """
    Convert reading-order OCR items (individual boxes or lines) into:
      - char_ids:     np.ndarray (N, MAX_CHAR_LEN) int64
      - layout_feats: np.ndarray (N, 26) float32
    """
    num_items = len(visual_items)
    w = float(max(1, img_w))
    h = float(max(1, img_h))

    char_ids = np.zeros((num_items, MAX_CHAR_LEN), dtype=np.int64)
    layout_feats = np.zeros((num_items, NUM_LAYOUT_FEATS), dtype=np.float32)
    bboxes = [_item_bbox(grp) for grp in grouped_boxes]

    for i, (item, (x1, y1, x2, y2)) in enumerate(zip(visual_items, bboxes)):
        text = item['text']
        norm = strip_accents(text)
        row_text = item.get('row_text', text)
        row_norm = strip_accents(row_text)

        row_idx = item.get('row_idx', i)
        num_rows = max(1, item.get('num_rows', num_items))
        col_idx = item.get('col_idx', 0)
        row_len = max(1, item.get('row_len', 1))

        n_chars = max(1, len(text))
        n_alpha = sum(ch.isalpha() for ch in text)
        n_upper = sum(ch.isupper() for ch in text)
        n_digit = sum(ch.isdigit() for ch in text)

        dx_prev = (x1 - bboxes[i - 1][2]) / w if i > 0 else 0.0
        dy_prev = (y1 - bboxes[i - 1][3]) / h if i > 0 else 0.0
        dx_next = (bboxes[i + 1][0] - x2) / w if i + 1 < num_items else 0.0
        dy_next = (bboxes[i + 1][1] - y2) / h if i + 1 < num_items else 0.0

        char_ids[i] = encode_line_chars(text)
        layout_feats[i] = [
            min(1.5, x1 / w),
            min(1.5, y1 / h),
            min(1.5, x2 / w),
            min(1.5, y2 / h),
            min(1.5, 0.5 * (x1 + x2) / w),
            min(1.5, (x2 - x1) / w),
            min(1.5, (y2 - y1) / h),
            i / float(max(1, num_items - 1)),
            row_idx / float(max(1, num_rows - 1)),
            col_idx / float(max(1, row_len - 1)),
            1.0 if row_len > 1 else 0.0,
            float(item['conf']),
            min(1.5, len(text) / 50.0),
            n_alpha / float(n_chars),
            n_upper / float(max(1, n_alpha)),
            n_digit / float(n_chars),
            1.0 if MONEY_PATTERN.search(text) else 0.0,
            1.0 if MONEY_PATTERN.search(row_text) else 0.0,
            1.0 if any(re.search(p, row_text, flags=re.IGNORECASE) for p in TIMESTAMP_PATTERNS) else 0.0,
            1.0 if any(k in norm for k in ADDRESS_STRONG_KWS + ADDRESS_CITY_KWS) else 0.0,
            1.0 if any(k in norm for k in TOTAL_STRONG + TOTAL_WEAK) else 0.0,
            1.0 if any(k in row_norm for k in TOTAL_STRONG + TOTAL_WEAK) else 0.0,
            1.0 if is_excluded_total_line(row_norm) else 0.0,
            1.0 if (is_item_or_barcode_line(text) or is_item_or_barcode_line(row_text)) else 0.0,
            1.0 if any(k in norm for k in SELLER_NOISE) else 0.0,
            float(np.clip(dy_prev * 10.0, -1.0, 2.0)),
        ]
        # Blend horizontal intra-row separation into multi-box flag safely
        if row_len > 1:
            layout_feats[i, 10] = float(np.clip(1.0 + max(dx_prev, dx_next), 0.5, 2.0))
        _ = dy_next

    return char_ids, layout_feats


class ReceiptLineKIEModel(nn.Module):
    """
    PyTorch neural KIE box/line classifier combining:
      1. Multi-scale character-level 1D CNN encoder (k=3 & k=5) over Vietnamese text
      2. 26D 2D-spatial, row-context, vertical-gap & lexical feature projection
      3. Receipt-level 2-layer Bidirectional GRU + Residual 4-Head Self-Attention
    """

    def __init__(self, vocab_size=CHAR_VOCAB_SIZE, layout_dim=NUM_LAYOUT_FEATS, num_classes=NUM_KIE_CLASSES):
        super().__init__()
        self.char_emb = nn.Embedding(vocab_size, 32, padding_idx=0)
        self.char_cnn_k3 = nn.Sequential(
            nn.Conv1d(32, 48, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(48, 48, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.char_cnn_k5 = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
        )
        self.layout_proj = nn.Sequential(
            nn.Linear(layout_dim, 48),
            nn.LayerNorm(48),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
        )
        # 48*2 (k3 max+avg) + 32*2 (k5 max+avg) = 160 char dims + 48 layout dims = 208
        self.line_gru = nn.GRU(
            input_size=160 + 48,
            hidden_size=128,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.2,
        )
        self.line_attn = nn.MultiheadAttention(
            embed_dim=256,
            num_heads=4,
            dropout=0.15,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(256)
        self.classifier = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(256, num_classes),
        )

    def forward(self, char_ids, layout_feats):
        bsz, seq_len, char_len = char_ids.shape
        flat_chars = char_ids.view(bsz * seq_len, char_len)

        emb = self.char_emb(flat_chars).transpose(1, 2)  # (B*L, 32, C)
        c3 = self.char_cnn_k3(emb)                       # (B*L, 48, C)
        c5 = self.char_cnn_k5(emb)                       # (B*L, 32, C)
        char_vec = torch.cat(
            [c3.max(dim=-1).values, c3.mean(dim=-1), c5.max(dim=-1).values, c5.mean(dim=-1)],
            dim=-1,
        ).view(bsz, seq_len, 160)

        layout_vec = self.layout_proj(layout_feats)      # (B, L, 48)
        fused = torch.cat([char_vec, layout_vec], dim=-1)

        seq_out, _ = self.line_gru(fused)                # (B, L, 256)

        pad_mask = (char_ids.sum(dim=-1) == 0) & (layout_feats.abs().sum(dim=-1) == 0)
        if pad_mask.any():
            all_masked = pad_mask.all(dim=-1)
            if all_masked.any():
                pad_mask = pad_mask.clone()
                pad_mask[all_masked, 0] = False
            attn_out, _ = self.line_attn(seq_out, seq_out, seq_out, key_padding_mask=pad_mask, need_weights=False)
        else:
            attn_out, _ = self.line_attn(seq_out, seq_out, seq_out, need_weights=False)

        ctx_out = self.attn_norm(seq_out + attn_out)     # (B, L, 256)
        logits = self.classifier(ctx_out)                # (B, L, 5)
        return logits


def _select_row_coherent_items(cand_idxs, items, probs, cls_idx, max_items=3, max_row_gap=1):
    """
    Group candidate box indices that lie on the same or adjacent visual rows (row_gap <= max_row_gap),
    returning the cluster with the highest summed class probability (capped at max_items).
    Works identically on both box-level items (with 'row_idx') and legacy line-level dicts.
    """
    if not cand_idxs:
        return []

    clusters = [[cand_idxs[0]]]
    for idx in cand_idxs[1:]:
        prev = clusters[-1][-1]
        r_prev = items[prev].get('row_idx', prev)
        r_curr = items[idx].get('row_idx', idx)
        if (r_curr - r_prev) <= max_row_gap:
            clusters[-1].append(idx)
        else:
            clusters.append([idx])

    best_cluster = []
    best_score = -1.0
    for cl in clusters:
        trimmed = cl[:max_items]
        score = sum(float(probs[i, cls_idx]) for i in trimmed)
        if score > best_score:
            best_score = score
            best_cluster = trimmed
    return best_cluster


def decode_neural_predictions(visual_items, probs):
    """
    Decode per-box (or per-line) class probabilities (N, 5) into structured InvoiceFields.
    Separates 2-column headers cleanly at box granularity while enforcing row-coherent spans
    and excluding barcode/item rows, camera watermarks, and cash-tendered rows.
    """
    if not visual_items:
        return InvoiceFields()

    pred_classes = probs.argmax(axis=-1)
    num_items = len(visual_items)
    total_rows = max((it.get('row_idx', idx) for idx, it in enumerate(visual_items)), default=0) + 1

    # Build deduplicated row lines for rule fallbacks
    fallback_lines = []
    seen_rows = set()
    for idx, it in enumerate(visual_items):
        r_idx = it.get('row_idx', idx)
        if r_idx not in seen_rows:
            seen_rows.add(r_idx)
            fallback_lines.append({
                'text': it.get('row_text', it['text']),
                'conf': float(it['conf']),
                'y': float(it['y']),
            })

    def _row_of(idx: int) -> int:
        return visual_items[idx].get('row_idx', idx)

    def _is_clean_seller_item(idx: int) -> bool:
        txt = visual_items[idx]['text'].strip()
        if len(txt) < 2 or sum(ch.isalpha() for ch in txt) < 2:
            return False
        if is_item_or_barcode_line(txt):
            return False
        norm = strip_accents(txt)
        if any(noise in norm for noise in SELLER_NOISE):
            return False
        return True

    def _is_clean_address_item(idx: int) -> bool:
        txt = visual_items[idx]['text'].strip()
        norm = strip_accents(txt)
        if any(wm in norm for wm in WATERMARK_NOISE):
            return False
        if any(bad in norm for bad in ('hoa don', 'hoa on', 'ban hang', 'phieu thanh toan', 'cam on', 'chao mung', 'thu ngan')):
            return False
        has_addr = any(k in norm for k in ADDRESS_STRONG_KWS + ADDRESS_CITY_KWS)
        if any(norm.startswith(c) for c in CONTACT_NOISE) and not has_addr:
            return False
        return len(txt) >= 3

    # 1. SELLER: upper header rows (top 40% of rows), box-level so 2-col 'VinCommerce' is isolated cleanly
    max_seller_row = max(4, int(total_rows * 0.40))
    seller_cands = [
        i for i in range(num_items)
        if _row_of(i) <= max_seller_row
        and pred_classes[i] == LABEL_TO_IDX['SELLER']
        and probs[i, LABEL_TO_IDX['SELLER']] >= 0.48
        and _is_clean_seller_item(i)
    ]
    seller_idxs = _select_row_coherent_items(seller_cands, visual_items, probs, LABEL_TO_IDX['SELLER'], max_items=3, max_row_gap=1)
    seller_idx_set = set(seller_idxs)

    # 2. ADDRESS: upper 65% of rows, excluding chosen SELLER boxes, bridging up to 4 address boxes
    max_addr_row = max(6, int(total_rows * 0.65))
    addr_cands = [
        i for i in range(num_items)
        if i not in seller_idx_set
        and _row_of(i) <= max_addr_row
        and pred_classes[i] == LABEL_TO_IDX['ADDRESS']
        and probs[i, LABEL_TO_IDX['ADDRESS']] >= 0.45
        and _is_clean_address_item(i)
    ]
    addr_idxs = _select_row_coherent_items(addr_cands, visual_items, probs, LABEL_TO_IDX['ADDRESS'], max_items=4, max_row_gap=1)
    if not addr_idxs:
        clean_addr = [i for i in range(num_items) if i not in seller_idx_set and _row_of(i) <= max_addr_row and _is_clean_address_item(i)]
        if clean_addr:
            addr_idxs = [max(clean_addr, key=lambda i: float(probs[i, LABEL_TO_IDX['ADDRESS']]))]
        else:
            addr_idxs = [int(np.argmax(probs[:, LABEL_TO_IDX['ADDRESS']]))]

    addr_parts = []
    for i in addr_idxs:
        raw_txt = visual_items[i]['text'].strip()
        # Strip verbose 'Địa chỉ:' label when followed by address text, while keeping compact 'ĐC:' when part of box
        cleaned = re.sub(r'^(?:địa\s*ch[ỉi]?|dia\s*ch[i]?)\s*[:.\-]\s*', '', raw_txt, flags=re.IGNORECASE).strip()
        part = cleaned or raw_txt
        if part and part not in addr_parts:
            addr_parts.append(part)
    addr_conf = round(float(np.mean([probs[i, LABEL_TO_IDX['ADDRESS']] for i in addr_idxs])), 4)
    address_res = FieldResult(value=' '.join(addr_parts), confidence=addr_conf, source_line=' | '.join(addr_parts))

    if seller_idxs:
        seller_parts = list(dict.fromkeys(visual_items[i]['text'].strip() for i in seller_idxs))
        seller_conf = round(float(np.mean([probs[i, LABEL_TO_IDX['SELLER']] for i in seller_idxs])), 4)
        seller_res = FieldResult(value=' '.join(seller_parts), confidence=seller_conf, source_line=' | '.join(seller_parts))
    else:
        clean_hdr = [i for i in range(num_items) if _row_of(i) <= max_seller_row and _is_clean_seller_item(i)]
        if clean_hdr:
            best_i = max(clean_hdr, key=lambda i: float(probs[i, LABEL_TO_IDX['SELLER']]))
            if float(probs[best_i, LABEL_TO_IDX['SELLER']]) >= 0.18:
                txt = visual_items[best_i]['text'].strip()
                seller_res = FieldResult(
                    value=txt,
                    confidence=round(float(probs[best_i, LABEL_TO_IDX['SELLER']]), 4),
                    source_line=txt,
                )
            else:
                seller_res = find_seller(fallback_lines, address_res.source_line)
        else:
            seller_res = find_seller(fallback_lines, address_res.source_line)

    # 3. TIMESTAMP: check box text first, then full row_text (joins split ['Ngày: 10/08/2020', '17:12'] boxes)
    ts_order = np.argsort(-probs[:, LABEL_TO_IDX['TIMESTAMP']])
    best_ts_score = None
    timestamp_res = FieldResult()
    for i in ts_order[:5]:
        idx = int(i)
        p_ts = float(probs[idx, LABEL_TO_IDX['TIMESTAMP']])
        if p_ts < 0.15:
            continue
        box_txt = visual_items[idx]['text']
        row_txt = visual_items[idx].get('row_text', box_txt)
        val_box = extract_timestamp_from_line(box_txt)
        val_row = extract_timestamp_from_line(row_txt)
        # Prefer row_txt if it adds time (':') missing from single box
        if val_row and ':' in val_row and (not val_box or ':' not in val_box):
            val = val_row
            src_txt = row_txt
        else:
            val = val_box or val_row
            src_txt = box_txt if val_box else row_txt
        if val:
            has_time = 1 if ':' in val else 0
            score = (has_time, p_ts)
            if best_ts_score is None or score > best_ts_score:
                best_ts_score = score
                timestamp_res = FieldResult(value=val, confidence=round(p_ts, 4), source_line=src_txt)
    if not timestamp_res.value:
        timestamp_res = find_timestamp(fallback_lines)

    # 4. TOTAL: check box text then row_text while rejecting cash-tendered rows via full row_text
    tot_order = np.argsort(-probs[:, LABEL_TO_IDX['TOTAL']])
    total_res, total_vnd = FieldResult(), None
    for i in tot_order[:6]:
        idx = int(i)
        p_tot = float(probs[idx, LABEL_TO_IDX['TOTAL']])
        if p_tot < 0.15:
            continue
        box_txt = visual_items[idx]['text']
        row_txt = visual_items[idx].get('row_text', box_txt)
        if is_excluded_total_line(strip_accents(row_txt)):
            continue
        parsed = parse_vnd_amount(box_txt)
        src = box_txt
        if parsed is None:
            parsed = parse_vnd_amount(row_txt)
            src = row_txt
        if parsed is None:
            cur_row = _row_of(idx)
            for nxt_idx in range(idx + 1, min(num_items, idx + 4)):
                if _row_of(nxt_idx) == cur_row + 1:
                    nxt_row_txt = visual_items[nxt_idx].get('row_text', visual_items[nxt_idx]['text'])
                    if not is_excluded_total_line(strip_accents(nxt_row_txt)):
                        parsed = parse_vnd_amount(nxt_row_txt)
                        if parsed is not None:
                            src = f"{row_txt} | {nxt_row_txt}"
                            break
        if parsed is not None:
            total_vnd, raw_str = parsed
            total_res = FieldResult(value=raw_str, confidence=round(p_tot, 4), source_line=src)
            break
    if total_vnd is None:
        total_res, total_vnd = find_total(fallback_lines)

    return InvoiceFields(
        seller=seller_res,
        address=address_res,
        timestamp=timestamp_res,
        total=total_res,
        total_amount_vnd=total_vnd,
    )


class NeuralKIEExtractor:
    """Inference wrapper around trained PyTorch ReceiptLineKIEModel (box-level with row context)."""

    def __init__(self, weights_path=KIE_PTH_PATH, device=DEVICE):
        self.device = device
        self.weights_path = weights_path
        self.model = ReceiptLineKIEModel().to(device)
        if os.path.exists(weights_path):
            state = torch.load(weights_path, map_location=device, weights_only=True)
            self.model.load_state_dict(state)
        self.model.eval()

    def extract(self, ocr_boxes, img_w, img_h):
        box_items, box_groups, rows = build_reading_order_box_items(ocr_boxes)
        if not box_items:
            return InvoiceFields(), []

        char_ids, layout_feats = extract_receipt_tensors(box_items, box_groups, img_w, img_h)
        char_t = torch.from_numpy(char_ids).unsqueeze(0).to(self.device)
        feat_t = torch.from_numpy(layout_feats).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(char_t, feat_t)[0]  # (N, 5)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        fields = decode_neural_predictions(box_items, probs)
        raw_lines = [' '.join(b.text.strip() for b in row) for row in rows]
        return fields, raw_lines
