import os
import re
import numpy as np
import torch
from torch import nn

from src.config import DEVICE, KIE_PTH_PATH
from src.kie import (
    ADDRESS_CITY_KWS,
    ADDRESS_STRONG_KWS,
    MONEY_PATTERN,
    TIMESTAMP_PATTERNS,
    TOTAL_EXCLUDE,
    TOTAL_STRONG,
    TOTAL_WEAK,
    _build_visual_lines,
    find_timestamp,
    find_total,
    parse_vnd_amount,
    strip_accents,
)
from src.schemas import FieldResult, InvoiceFields

# 5-class line-level KIE taxonomy
KIE_LABELS = ['OTHER', 'SELLER', 'ADDRESS', 'TIMESTAMP', 'TOTAL']
LABEL_TO_IDX = {name: i for i, name in enumerate(KIE_LABELS)}
NUM_KIE_CLASSES = len(KIE_LABELS)

MAX_CHAR_LEN = 64
NUM_LAYOUT_FEATS = 16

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
      - layout_feats: np.ndarray (L, 16) float32
    """
    num_lines = len(visual_lines)
    w = float(max(1, img_w))
    h = float(max(1, img_h))

    char_ids = np.zeros((num_lines, MAX_CHAR_LEN), dtype=np.int64)
    layout_feats = np.zeros((num_lines, NUM_LAYOUT_FEATS), dtype=np.float32)

    for i, (line, row_boxes) in enumerate(zip(visual_lines, grouped_boxes)):
        text = line['text']
        norm = strip_accents(text)
        x1, y1, x2, y2 = _line_bbox(row_boxes)

        n_chars = max(1, len(text))
        n_alpha = sum(ch.isalpha() for ch in text)
        n_upper = sum(ch.isupper() for ch in text)
        n_digit = sum(ch.isdigit() for ch in text)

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
            1.0 if any(re.search(p, text) for p in TIMESTAMP_PATTERNS) else 0.0,
            1.0 if any(k in norm for k in ADDRESS_STRONG_KWS + ADDRESS_CITY_KWS) else 0.0,
            1.0 if any(k in norm for k in TOTAL_STRONG + TOTAL_WEAK) else 0.0,
            1.0 if any(k in norm for k in TOTAL_EXCLUDE) else 0.0,
        ]

    return char_ids, layout_feats


class ReceiptLineKIEModel(nn.Module):
    """
    PyTorch neural KIE line classifier combining:
      1. Character-level 1D CNN encoder over Vietnamese line text
      2. 2D spatial layout + lexical feature projection
      3. Receipt-level 2-layer Bidirectional GRU so each line attends to neighboring lines
    """

    def __init__(self, vocab_size=CHAR_VOCAB_SIZE, layout_dim=NUM_LAYOUT_FEATS, num_classes=NUM_KIE_CLASSES):
        super().__init__()
        self.char_emb = nn.Embedding(vocab_size, 32, padding_idx=0)
        self.char_cnn = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.layout_proj = nn.Sequential(
            nn.Linear(layout_dim, 32),
            nn.LayerNorm(32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
        )
        self.line_gru = nn.GRU(
            input_size=128 + 32,
            hidden_size=128,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.2,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(256, num_classes),
        )

    def forward(self, char_ids, layout_feats):
        # char_ids: (B, L, C) | layout_feats: (B, L, F)
        bsz, seq_len, char_len = char_ids.shape
        flat_chars = char_ids.view(bsz * seq_len, char_len)

        emb = self.char_emb(flat_chars).transpose(1, 2)  # (B*L, 32, C)
        conv = self.char_cnn(emb)                        # (B*L, 64, C)
        char_max = conv.max(dim=-1).values               # (B*L, 64)
        char_avg = conv.mean(dim=-1)                     # (B*L, 64)
        char_vec = torch.cat([char_max, char_avg], dim=-1).view(bsz, seq_len, 128)

        layout_vec = self.layout_proj(layout_feats)      # (B, L, 32)
        fused = torch.cat([char_vec, layout_vec], dim=-1)

        seq_out, _ = self.line_gru(fused)                # (B, L, 256)
        logits = self.classifier(seq_out)                # (B, L, 5)
        return logits


def decode_neural_predictions(visual_lines, probs):
    """
    Decode per-line class probabilities (L, 5) into structured InvoiceFields.
    Handles multi-line SELLER and ADDRESS headers cleanly.
    """
    if not visual_lines:
        return InvoiceFields()

    pred_classes = probs.argmax(axis=-1)

    # 1. SELLER: keep high-confidence top-header SELLER lines (prevents over-merging from class weights)
    num_lines = len(visual_lines)
    top_limit = max(5, int(num_lines * 0.45))
    seller_idxs = [
        i for i in range(min(num_lines, top_limit))
        if pred_classes[i] == LABEL_TO_IDX['SELLER'] and probs[i, LABEL_TO_IDX['SELLER']] >= 0.60
    ]
    if not seller_idxs:
        best_i = int(np.argmax(probs[:min(num_lines, top_limit), LABEL_TO_IDX['SELLER']]))
        seller_idxs = [best_i]
    seller_parts = [visual_lines[i]['text'].strip() for i in seller_idxs[:2]]
    seller_conf = round(float(np.mean([probs[i, LABEL_TO_IDX['SELLER']] for i in seller_idxs[:2]])), 4)
    seller_res = FieldResult(value=' '.join(seller_parts), confidence=seller_conf, source_line=' | '.join(seller_parts))

    # 2. ADDRESS: keep high-confidence ADDRESS lines in upper 65% of receipt and strip 'Địa chỉ:' prefix
    addr_limit = max(6, int(num_lines * 0.65))
    addr_idxs = [
        i for i in range(min(num_lines, addr_limit))
        if pred_classes[i] == LABEL_TO_IDX['ADDRESS'] and probs[i, LABEL_TO_IDX['ADDRESS']] >= 0.55
    ]
    if not addr_idxs:
        best_i = int(np.argmax(probs[:min(num_lines, addr_limit), LABEL_TO_IDX['ADDRESS']]))
        addr_idxs = [best_i]
    addr_parts = []
    for i in addr_idxs[:2]:
        cleaned = re.sub(
            r'^(?:địa\s*ch[ỉi]?|dia\s*ch[i]?|đ/c|d/c|dc)\s*[:.\-]?\s*',
            '',
            visual_lines[i]['text'],
            flags=re.IGNORECASE,
        ).strip()
        addr_parts.append(cleaned or visual_lines[i]['text'].strip())
    addr_conf = round(float(np.mean([probs[i, LABEL_TO_IDX['ADDRESS']] for i in addr_idxs[:2]])), 4)
    address_res = FieldResult(value=' '.join(addr_parts), confidence=addr_conf, source_line=' | '.join(addr_parts))

    # 3. TIMESTAMP: take top P(TIMESTAMP) line and parse date/time substring (rule fallback)
    ts_order = np.argsort(-probs[:, LABEL_TO_IDX['TIMESTAMP']])
    timestamp_res = FieldResult()
    for i in ts_order[:4]:
        line_txt = visual_lines[int(i)]['text']
        for pat in TIMESTAMP_PATTERNS:
            m = re.search(pat, line_txt)
            if m:
                timestamp_res = FieldResult(
                    value=m.group(0).strip(),
                    confidence=round(float(probs[int(i), LABEL_TO_IDX['TIMESTAMP']]), 4),
                    source_line=line_txt,
                )
                break
        if timestamp_res.value:
            break
    if not timestamp_res.value:
        timestamp_res = find_timestamp(visual_lines)

    # 4. TOTAL: pick highest P(TOTAL) line with valid VND amount (excluding cash tendered; rule fallback)
    tot_order = np.argsort(-probs[:, LABEL_TO_IDX['TOTAL']])
    total_res, total_vnd = FieldResult(), None
    for i in tot_order[:5]:
        idx = int(i)
        line_txt = visual_lines[idx]['text']
        norm = strip_accents(line_txt)
        if any(bad in norm for bad in TOTAL_EXCLUDE):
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
                confidence=round(float(probs[idx, LABEL_TO_IDX['TOTAL']]), 4),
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
        from src.kie import sort_boxes_reading_order

        grouped = sort_boxes_reading_order(ocr_boxes)
        visual_lines = _build_visual_lines(ocr_boxes)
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
