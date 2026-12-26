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
    TOTAL_EXCLUDE,
    TOTAL_STRONG,
    TOTAL_WEAK,
    WATERMARK_NOISE,
    _build_visual_lines_from_rows,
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

# 5-class line-level KIE taxonomy
KIE_LABELS = ['OTHER', 'SELLER', 'ADDRESS', 'TIMESTAMP', 'TOTAL']
LABEL_TO_IDX = {name: i for i, name in enumerate(KIE_LABELS)}
NUM_KIE_CLASSES = len(KIE_LABELS)

MAX_CHAR_LEN = 64
NUM_LAYOUT_FEATS = 20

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
    """Map characters in a visual line to fixed-length integer IDs."""
    ids = [CHAR_TO_ID.get(ch, 1) for ch in text[:max_len]]
    if len(ids) < max_len:
        ids.extend([0] * (max_len - len(ids)))
    return ids


def _line_bbox(boxes):
    xs = [pt[0] for b in boxes for pt in b.bbox]
    ys = [pt[1] for b in boxes for pt in b.bbox]
    return min(xs), min(ys), max(xs), max(ys)


def extract_receipt_tensors(visual_lines, grouped_boxes, img_w, img_h):
    """
    Convert a receipt's reading-order visual lines into:
      - char_ids:     np.ndarray (L, MAX_CHAR_LEN) int64
      - layout_feats: np.ndarray (L, 20) float32
    """
    num_lines = len(visual_lines)
    w = float(max(1, img_w))
    h = float(max(1, img_h))

    char_ids = np.zeros((num_lines, MAX_CHAR_LEN), dtype=np.int64)
    layout_feats = np.zeros((num_lines, NUM_LAYOUT_FEATS), dtype=np.float32)
    line_bboxes = [_line_bbox(row_boxes) for row_boxes in grouped_boxes]

    for i, (line, (x1, y1, x2, y2)) in enumerate(zip(visual_lines, line_bboxes)):
        text = line['text']
        norm = strip_accents(text)

        n_chars = max(1, len(text))
        n_alpha = sum(ch.isalpha() for ch in text)
        n_upper = sum(ch.isupper() for ch in text)
        n_digit = sum(ch.isdigit() for ch in text)

        gap_prev = (y1 - line_bboxes[i - 1][3]) / h if i > 0 else 0.0
        gap_next = (line_bboxes[i + 1][1] - y2) / h if i + 1 < num_lines else 0.0

        char_ids[i] = encode_line_chars(text)
        layout_feats[i] = [
            min(1.5, x1 / w),
            min(1.5, y1 / h),
            min(1.5, x2 / w),
            min(1.5, y2 / h),
            min(1.5, (x2 - x1) / w),
            min(1.5, (y2 - y1) / h),
            i / float(max(1, num_lines - 1)),
            float(line['conf']),
            min(1.5, len(text) / 60.0),
            n_upper / float(max(1, n_alpha)),
            n_digit / float(n_chars),
            1.0 if MONEY_PATTERN.search(text) else 0.0,
            1.0 if any(re.search(p, text, flags=re.IGNORECASE) for p in TIMESTAMP_PATTERNS) else 0.0,
            1.0 if any(k in norm for k in ADDRESS_STRONG_KWS + ADDRESS_CITY_KWS) else 0.0,
            1.0 if any(k in norm for k in TOTAL_STRONG + TOTAL_WEAK) else 0.0,
            1.0 if is_excluded_total_line(norm) else 0.0,
            1.0 if is_item_or_barcode_line(text) else 0.0,
            1.0 if any(k in norm for k in SELLER_NOISE) else 0.0,
            float(np.clip(gap_prev * 10.0, -0.5, 2.0)),
            float(np.clip(gap_next * 10.0, -0.5, 2.0)),
        ]

    return char_ids, layout_feats


class ReceiptLineKIEModel(nn.Module):
    """
    PyTorch neural KIE line classifier combining:
      1. Multi-scale character-level 1D CNN encoder (k=3 & k=5) over Vietnamese line text
      2. 20D spatial layout, vertical gap & lexical feature projection
      3. Receipt-level 2-layer Bidirectional GRU + Residual Multi-Head Self-Attention
         so every line attends both sequentially and globally across the receipt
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
            nn.Linear(layout_dim, 40),
            nn.LayerNorm(40),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
        )
        # 48*2 (k3 max+avg) + 32*2 (k5 max+avg) = 160 char dims + 40 layout dims = 200
        self.line_gru = nn.GRU(
            input_size=160 + 40,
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
        # char_ids: (B, L, C) | layout_feats: (B, L, F)
        bsz, seq_len, char_len = char_ids.shape
        flat_chars = char_ids.view(bsz * seq_len, char_len)

        emb = self.char_emb(flat_chars).transpose(1, 2)  # (B*L, 32, C)
        c3 = self.char_cnn_k3(emb)                       # (B*L, 48, C)
        c5 = self.char_cnn_k5(emb)                       # (B*L, 32, C)
        char_vec = torch.cat(
            [c3.max(dim=-1).values, c3.mean(dim=-1), c5.max(dim=-1).values, c5.mean(dim=-1)],
            dim=-1,
        ).view(bsz, seq_len, 160)

        layout_vec = self.layout_proj(layout_feats)      # (B, L, 40)
        fused = torch.cat([char_vec, layout_vec], dim=-1)

        seq_out, _ = self.line_gru(fused)                # (B, L, 256)

        # Mask padded sequence positions cleanly during batched training
        pad_mask = (char_ids.sum(dim=-1) == 0) & (layout_feats.abs().sum(dim=-1) == 0)
        if pad_mask.any():
            # Never mask all tokens in a row (guards against NaN softmax)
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


def _select_contiguous_span(idxs, probs, cls_idx, max_len=2, skip_idxs=None):
    """
    Pick the highest-scoring contiguous span (len <= max_len).
    Optional `skip_idxs` lets multi-line right-column ADDRESS spans bridge over
    an interleaved left-column SELLER box (e.g. VinCommerce 2-column headers).
    """
    if not idxs:
        return []
    skip_set = set(skip_idxs or ())
    best_span = [idxs[0]]
    best_score = float(probs[idxs[0], cls_idx])
    for pos, start_idx in enumerate(idxs):
        span = [start_idx]
        score = float(probs[start_idx, cls_idx])
        if score > best_score:
            best_score = score
            best_span = list(span)
        cur = start_idx
        for nxt in idxs[pos + 1:]:
            if len(span) >= max_len:
                break
            between = range(cur + 1, nxt)
            if all(b in skip_set for b in between):
                span.append(nxt)
                cur = nxt
                score += float(probs[nxt, cls_idx])
                if score > best_score:
                    best_score = score
                    best_span = list(span)
            else:
                break
    return best_span


def decode_neural_predictions(visual_lines, probs):
    """
    Decode per-line class probabilities (L, 5) into structured InvoiceFields.
    Guards against non-contiguous line merging, barcode/item rows, camera watermarks,
    and low-confidence neural predictions (falling back cleanly to rule extractors).
    """
    if not visual_lines:
        return InvoiceFields()

    pred_classes = probs.argmax(axis=-1)
    num_lines = len(visual_lines)

    def _is_clean_seller_line(idx: int) -> bool:
        txt = visual_lines[idx]['text'].strip()
        if len(txt) < 3 or sum(ch.isalpha() for ch in txt) < 2:
            return False
        if is_item_or_barcode_line(txt):
            return False
        norm = strip_accents(txt)
        if any(noise in norm for noise in SELLER_NOISE):
            return False
        return True

    def _is_clean_address_line(idx: int) -> bool:
        txt = visual_lines[idx]['text'].strip()
        norm = strip_accents(txt)
        if any(wm in norm for wm in WATERMARK_NOISE):
            return False
        if any(bad in norm for bad in ('hoa don', 'hoa on', 'ban hang', 'phieu thanh toan', 'cam on', 'chao mung', 'thu ngan')):
            return False
        has_addr = any(k in norm for k in ADDRESS_STRONG_KWS + ADDRESS_CITY_KWS)
        if any(norm.startswith(c) for c in CONTACT_NOISE) and not has_addr:
            return False
        return len(txt) >= 3

    # 1. SELLER: contiguous high-confidence top-header SELLER lines (excluding item/barcode/noise rows)
    top_limit = min(num_lines, max(5, int(num_lines * 0.38)))
    seller_candidates = [
        i for i in range(top_limit)
        if pred_classes[i] == LABEL_TO_IDX['SELLER']
        and probs[i, LABEL_TO_IDX['SELLER']] >= 0.58
        and _is_clean_seller_line(i)
    ]
    seller_idxs = _select_contiguous_span(seller_candidates, probs, LABEL_TO_IDX['SELLER'], max_len=2)
    seller_idx_set = set(seller_idxs)

    # 2. ADDRESS: contiguous high-confidence ADDRESS lines in upper 65% (bridging interleaved 2-col SELLER box)
    addr_limit = min(num_lines, max(6, int(num_lines * 0.65)))
    addr_candidates = [
        i for i in range(addr_limit)
        if i not in seller_idx_set
        and pred_classes[i] == LABEL_TO_IDX['ADDRESS']
        and probs[i, LABEL_TO_IDX['ADDRESS']] >= 0.55
        and _is_clean_address_line(i)
    ]
    addr_idxs = _select_contiguous_span(
        addr_candidates, probs, LABEL_TO_IDX['ADDRESS'], max_len=3, skip_idxs=seller_idx_set
    )
    if not addr_idxs:
        clean_addr = [i for i in range(addr_limit) if i not in seller_idx_set and _is_clean_address_line(i)]
        if clean_addr:
            best_i = max(clean_addr, key=lambda i: float(probs[i, LABEL_TO_IDX['ADDRESS']]))
            addr_idxs = [best_i]
        else:
            addr_idxs = [int(np.argmax(probs[:addr_limit, LABEL_TO_IDX['ADDRESS']]))]

    addr_parts = []
    for i in addr_idxs:
        cleaned = re.sub(
            r'^(?:địa\s*ch[ỉi]?|dia\s*ch[i]?|đ/c|d/c|dc)\s*[:.\-]?\s*',
            '',
            visual_lines[i]['text'],
            flags=re.IGNORECASE,
        ).strip()
        part = cleaned or visual_lines[i]['text'].strip()
        if part and part not in addr_parts:
            addr_parts.append(part)
    addr_conf = round(float(np.mean([probs[i, LABEL_TO_IDX['ADDRESS']] for i in addr_idxs])), 4)
    address_res = FieldResult(value=' '.join(addr_parts), confidence=addr_conf, source_line=' | '.join(addr_parts))

    if seller_idxs:
        seller_parts = list(dict.fromkeys(visual_lines[i]['text'].strip() for i in seller_idxs))
        seller_conf = round(float(np.mean([probs[i, LABEL_TO_IDX['SELLER']] for i in seller_idxs])), 4)
        seller_res = FieldResult(value=' '.join(seller_parts), confidence=seller_conf, source_line=' | '.join(seller_parts))
    else:
        clean_header = [i for i in range(top_limit) if _is_clean_seller_line(i)]
        if clean_header:
            best_i = max(clean_header, key=lambda i: float(probs[i, LABEL_TO_IDX['SELLER']]))
            if float(probs[best_i, LABEL_TO_IDX['SELLER']]) >= 0.20:
                txt = visual_lines[best_i]['text'].strip()
                seller_res = FieldResult(
                    value=txt,
                    confidence=round(float(probs[best_i, LABEL_TO_IDX['SELLER']]), 4),
                    source_line=txt,
                )
            else:
                seller_res = find_seller(visual_lines, address_res.source_line)
        else:
            seller_res = find_seller(visual_lines, address_res.source_line)

    # 3. TIMESTAMP: prefer full date+time among confident P(TIMESTAMP) lines (rule fallback)
    ts_order = np.argsort(-probs[:, LABEL_TO_IDX['TIMESTAMP']])
    best_ts_score = None
    timestamp_res = FieldResult()
    for i in ts_order[:4]:
        idx = int(i)
        p_ts = float(probs[idx, LABEL_TO_IDX['TIMESTAMP']])
        if p_ts < 0.15:
            continue
        line_txt = visual_lines[idx]['text']
        val = extract_timestamp_from_line(line_txt)
        if val:
            has_time = 1 if ':' in val else 0
            score = (has_time, p_ts)
            if best_ts_score is None or score > best_ts_score:
                best_ts_score = score
                timestamp_res = FieldResult(
                    value=val,
                    confidence=round(p_ts, 4),
                    source_line=line_txt,
                )
    if not timestamp_res.value:
        timestamp_res = find_timestamp(visual_lines)

    # 4. TOTAL: pick highest confident P(TOTAL) line with valid VND amount (excluding cash tendered; rule fallback)
    tot_order = np.argsort(-probs[:, LABEL_TO_IDX['TOTAL']])
    total_res, total_vnd = FieldResult(), None
    for i in tot_order[:5]:
        idx = int(i)
        p_tot = float(probs[idx, LABEL_TO_IDX['TOTAL']])
        if p_tot < 0.15:
            continue
        line_txt = visual_lines[idx]['text']
        norm = strip_accents(line_txt)
        if is_excluded_total_line(norm):
            continue
        parsed = parse_vnd_amount(line_txt)
        src = line_txt
        if parsed is None and idx + 1 < len(visual_lines):
            parsed = parse_vnd_amount(visual_lines[idx + 1]['text'])
            if parsed is not None:
                src = f"{line_txt} | {visual_lines[idx + 1]['text']}"
        if parsed is not None:
            total_vnd, raw_str = parsed
            total_res = FieldResult(
                value=raw_str,
                confidence=round(p_tot, 4),
                source_line=src,
            )
            break
    if total_vnd is None:
        total_res, total_vnd = find_total(visual_lines)

    return InvoiceFields(
        seller=seller_res,
        address=address_res,
        timestamp=timestamp_res,
        total=total_res,
        total_amount_vnd=total_vnd,
    )


class NeuralKIEExtractor:
    """Inference wrapper around trained PyTorch ReceiptLineKIEModel."""

    def __init__(self, weights_path=KIE_PTH_PATH, device=DEVICE):
        self.device = device
        self.weights_path = weights_path
        self.model = ReceiptLineKIEModel().to(device)
        if os.path.exists(weights_path):
            state = torch.load(weights_path, map_location=device, weights_only=True)
            self.model.load_state_dict(state)
        self.model.eval()

    def extract(self, ocr_boxes, img_w, img_h):
        grouped = sort_boxes_reading_order(ocr_boxes)
        visual_lines = _build_visual_lines_from_rows(grouped)
        if not visual_lines:
            return InvoiceFields(), []

        char_ids, layout_feats = extract_receipt_tensors(visual_lines, grouped, img_w, img_h)
        char_t = torch.from_numpy(char_ids).unsqueeze(0).to(self.device)
        feat_t = torch.from_numpy(layout_feats).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(char_t, feat_t)[0]  # (L, 5)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        fields = decode_neural_predictions(visual_lines, probs)
        raw_lines = [line['text'] for line in visual_lines]
        return fields, raw_lines
