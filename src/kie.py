import re
import statistics
import unicodedata
from typing import List, Tuple

from src.schemas import FieldResult, InvoiceFields, OCRBox

# Vietnamese receipt regex patterns
TIMESTAMP_PATTERNS = [
    r'\b\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}[\s\-_,]+\d{1,2}:\d{2}(?::\d{2})?\b',
    r'\b\d{4}[/\-\.]\d{1,2}[/\-\.]\d{1,2}[\s\-_,]+\d{1,2}:\d{2}(?::\d{2})?\b',
    r'\b\d{1,2}:\d{2}(?::\d{2})?[\s\-_,]+\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}\b',
    r'\bng[aà]y\s+\d{1,2}\s+th[aá]ng\s+\d{1,2}\s+n[aă]m\s+\d{2,4}\b',
    r'\b\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4}\b',
]
MONEY_PATTERN = re.compile(
    r'(?<![\d.,])([1-9]\d{0,2}(?:[.,]\d{3})+|[1-9]\d{0,2}(?:\s(?:000|500))+(?![.,]\d)|[1-9]\d{3,7})(?:\s*(?:đ|d|vnd|vnđ))?(?!\d)',
    re.IGNORECASE,
)
BARCODE_PATTERN = re.compile(r'\b\d{8,}\b')

# Keyword rules (matched on accent-stripped lowercase text)
TOTAL_STRONG = (
    'tong thanh toan', 'tong cong thanh toan', 'tong tien thanh toan',
    'tong tien phai t.toan', 'phai t.toan', 't.toan',
    'thanh toan', 'tong cong', 'tong tien', 'tong so tien', 'cong tien',
    'cong phai tra', 'so tien thanh toan',
    'total', 'grand total', 'phai thanh toan', 'khach phai tra', 'phai tra',
)
TOTAL_WEAK = ('thanh tien', 'cong tien hang', 'tong tien hang', 'tam tinh', 'subtotal', 'tong:')
TOTAL_HARD_EXCLUDE = (
    'tien khach dua', 'tien khach tra', 'khach dua', 'tien thua',
    'tien tra lai', 'chiet khau', 'giam gia', 'thue', 'vat', 'change',
    'discount', 'diem', 'tich luy', 'ma the', 'so gd', 'sdt', 'dt:', 'hotline',
    'phieu thanh toan', 'hoa don thanh toan', 'hinh thuc thanh toan',
    'phuong thuc thanh toan', 'so tai khoan', 'stk:', 'stk ', 'mst:', 'mst ',
)
TOTAL_SOFT_EXCLUDE = ('tien mat', 'cash')
TOTAL_EXCLUDE = TOTAL_HARD_EXCLUDE + TOTAL_SOFT_EXCLUDE
ADDRESS_STRONG_KWS = (
    'dia chi', 'dia ch:', 'd/c', 'dc:', 'duong ', 'pho ', 'phuong ', 'p.',
    'quan ', 'q.', 'huyen ', 'xa ', 'thon ', 'cho ', 'ngo ', 'hem ', 'to ',
    'khu pho', 'kp.', 'tp.', 'thi tran', 'tx.', 'so ',
)
ADDRESS_CITY_KWS = (
    'ha noi', 'ho chi minh', 'hcm', 'da nang', 'hai phong', 'gia lam',
    'long bien', 'cau giay', 'dong da', 'ha dong', 'thanh xuan',
    'binh thanh', 'go vap', 'tan binh',
)
WATERMARK_NOISE = (
    'chup bang', 'shot on', 'galaxy m', 'galaxy a', 'galaxy s', 'redmi note',
    'xiaomi', 'ai quad camera', 'triple camera',
)
CONTACT_NOISE = (
    'mst', 'ma so thue', 'dien thoai', 'dt:', 'dt ', 'sdt', 'tel', 'hotline', 'website', 'www.',
)
SELLER_NOISE = (
    'hoa don', 'hoa on', 'ban hang', 'ban hang', 'phieu thanh toan', 'phieu tinh tien',
    'bien lai', 'receipt', 'invoice',
    'ngay', 'gio', 'thu ngan', 'so hd', 'so gd',
    'ban so', 'kiosk', 'cam on', 'chao mung',
) + CONTACT_NOISE + WATERMARK_NOISE


def strip_accents(text):
    """Remove Vietnamese diacritics and lowercase for robust keyword matching."""
    text = text.replace('đ', 'd').replace('Đ', 'D')
    normalized = unicodedata.normalize('NFKD', text)
    chars = [ch for ch in normalized if not unicodedata.combining(ch)]
    return ''.join(chars).lower()


def is_item_or_barcode_line(text: str) -> bool:
    """Detect product/barcode/price table lines so they are not mistaken for store headers."""
    if BARCODE_PATTERN.search(text):
        return True
    if '/kg' in text.lower() or '/hop' in strip_accents(text):
        return True
    # Multiple prices on one line (e.g. "UnitPrice Qty Total") strongly indicates an item row
    if len(MONEY_PATTERN.findall(text)) >= 2:
        return True
    return False


def parse_vnd_amount(text):
    """Extract rightmost valid VND amount from a line -> (int_amount, raw_string) or None."""
    # Strip date/time substrings first so years like 2020/2026 are never parsed as VND amounts
    cleaned = text
    for pat in TIMESTAMP_PATTERNS:
        cleaned = re.sub(pat, ' ', cleaned)

    matches = list(MONEY_PATTERN.finditer(cleaned))
    if not matches:
        return None

    for match in reversed(matches):
        raw_amount = match.group(1)
        full_token = match.group(0)
        digits = re.sub(r'[^\d]', '', raw_amount)
        if not digits:
            continue

        value = int(digits)
        if not (1000 <= value <= 500_000_000):
            continue

        # Reject bare 4-digit calendar years (e.g. "2021", "2026") lacking separators/currency
        has_sep_or_unit = (
            '.' in raw_amount
            or ',' in raw_amount
            or len(full_token.strip()) > len(raw_amount)
        )
        if not has_sep_or_unit and 1990 <= value <= 2035 and value % 500 != 0:
            continue

        return value, raw_amount
    return None


def _box_position(bbox):
    xs = [pt[0] for pt in bbox]
    ys = [pt[1] for pt in bbox]
    x_left = min(xs)
    x_right = max(xs)
    y_center = 0.5 * (min(ys) + max(ys))
    height = max(1.0, max(ys) - min(ys))
    return x_left, x_right, y_center, height


def _split_row_columns(row_boxes: List[OCRBox], row_h: float) -> List[List[OCRBox]]:
    """
    Split a 2-column header row (e.g. left-column 'VinCommerce' logo beside right-column address)
    when consecutive boxes have a wide horizontal gap (> 1.8 * row_h) and both sides are text columns
    rather than a key-value label + standalone price.
    """
    if len(row_boxes) < 2:
        return [row_boxes]

    segments: List[List[OCRBox]] = [[row_boxes[0]]]
    for box in row_boxes[1:]:
        prev_box = segments[-1][-1]
        _, prev_x2, _, _ = _box_position(prev_box.bbox)
        cur_x1, _, _, _ = _box_position(box.bbox)
        gap = cur_x1 - prev_x2

        left_text = ' '.join(b.text.strip() for b in segments[-1])
        right_text = box.text.strip()
        left_alpha = sum(ch.isalpha() for ch in left_text)
        right_alpha = sum(ch.isalpha() for ch in right_text)
        right_nonspace = max(1, len(right_text.replace(' ', '')))
        right_is_text_col = right_alpha >= 3 and (
            parse_vnd_amount(right_text) is None or (right_alpha / right_nonspace) >= 0.45
        )

        if gap > 1.8 * row_h and left_alpha >= 3 and right_is_text_col:
            segments.append([box])
        else:
            segments[-1].append(box)
    return segments


def sort_boxes_reading_order(boxes: List[OCRBox], split_header_columns: bool = True) -> List[List[OCRBox]]:
    """Group 2D OCR boxes into visual lines (top-to-bottom), then sort left-to-right."""
    items = []
    for box in boxes:
        if not box.text.strip():
            continue
        x_left, _, y_center, height = _box_position(box.bbox)
        items.append((box, x_left, y_center, height))

    if not items:
        return []

    # Cap outlier heights relative to median so one tall/vertical box cannot swallow the whole receipt
    median_h = statistics.median(it[3] for it in items)
    max_eff_h = max(12.0, median_h * 2.2)

    # Sort roughly top-to-bottom first
    items.sort(key=lambda item: (item[2], item[1]))

    rows = []
    row_y_centers = []
    row_eff_heights = []

    for box, x_left, y_center, height in items:
        eff_h = min(height, max_eff_h)
        placed = False
        for i in range(len(rows)):
            same_line_tol = 0.55 * max(row_eff_heights[i], eff_h)
            if abs(y_center - row_y_centers[i]) <= same_line_tol:
                rows[i].append((box, x_left))
                count = len(rows[i])
                row_y_centers[i] = (row_y_centers[i] * (count - 1) + y_center) / count
                row_eff_heights[i] = (row_eff_heights[i] * (count - 1) + eff_h) / count
                placed = True
                break

        if not placed:
            rows.append([(box, x_left)])
            row_y_centers.append(y_center)
            row_eff_heights.append(eff_h)

    # Final top-to-bottom sort after running-mean row centers stabilize
    indexed_rows = sorted(zip(row_y_centers, row_eff_heights, rows), key=lambda triple: triple[0])
    min_y = indexed_rows[0][0]
    max_y = indexed_rows[-1][0]
    header_y_cutoff = min_y + 0.42 * max(1.0, max_y - min_y)

    ordered_rows = []
    for row_y, row_h, row in indexed_rows:
        row.sort(key=lambda item: item[1])
        sorted_boxes = [box for box, _ in row]
        if split_header_columns and row_y <= header_y_cutoff and len(sorted_boxes) >= 2:
            ordered_rows.extend(_split_row_columns(sorted_boxes, row_h))
        else:
            ordered_rows.append(sorted_boxes)
    return ordered_rows


def _build_visual_lines_from_rows(grouped_rows: List[List[OCRBox]]):
    """Convert already-sorted reading-order box rows into {text, conf, y} dicts."""
    lines = []
    for row in grouped_rows:
        text = ' '.join(box.text.strip() for box in row)
        avg_conf = round(sum(box.confidence for box in row) / len(row), 4)
        avg_y = sum(_box_position(box.bbox)[2] for box in row) / len(row)
        lines.append({'text': text, 'conf': avg_conf, 'y': avg_y})
    return lines


def _build_visual_lines(boxes: List[OCRBox]):
    """Convert grouped OCR boxes into simple dicts: {text, conf, y_center}."""
    return _build_visual_lines_from_rows(sort_boxes_reading_order(boxes))


def is_excluded_total_line(norm_text: str) -> bool:
    """Reject cash-tendered/change/header lines while keeping lines with explicit payable keywords + CASH(VND)."""
    if any(bad in norm_text for bad in TOTAL_HARD_EXCLUDE):
        return True
    if any(soft in norm_text for soft in TOTAL_SOFT_EXCLUDE):
        return not any(kw in norm_text for kw in TOTAL_STRONG)
    return False


def clean_timestamp_match(raw_val: str) -> str:
    """Normalize tight time-date separators (e.g. '09:39:25-14/08/2020' -> '09:39:25 14/08/2020')."""
    val = raw_val.strip()
    # Prevent seconds-day hyphen ('25-14/08') from confusing date extractors
    val = re.sub(r'(\d{1,2}:\d{2}(?::\d{2})?)\s*[-_,]+\s*(\d{1,2}[/\-\.])', r'\1 \2', val)
    return val


GIO_TIME_RE = re.compile(
    r'gi[oờơ](?:\s*(?:v[aà]o|ra|in))?\s*[:.\-]?\s*(\d{1,2}[:.]\d{2}(?::\d{2})?)',
    re.IGNORECASE,
)


def extract_timestamp_from_line(text: str):
    """Extract normalized receipt date/time from a line, joining split 'Ngày ... Giờ: HH:MM' forms."""
    for idx, pattern in enumerate(TIMESTAMP_PATTERNS):
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        value = clean_timestamp_match(match.group(0))
        # If only date matched, check whether a 'Giờ: HH:MM' time appears later on the same line
        if ':' not in value and idx == len(TIMESTAMP_PATTERNS) - 1:
            t_match = GIO_TIME_RE.search(text)
            if t_match:
                t_val = t_match.group(1).replace('.', ':')
                value = f"{value} {t_val}"
        return value
    return None


def find_timestamp(lines):
    """Find receipt date/time (prefers full date + time over date-only)."""
    best_score = None
    best_result = FieldResult()

    for line in lines:
        value = extract_timestamp_from_line(line['text'])
        if not value:
            continue
        has_time = 1 if ':' in value else 0
        score = (has_time, line['conf'])
        if best_score is None or score > best_score:
            best_score = score
            best_result = FieldResult(value=value, confidence=line['conf'], source_line=line['text'])

    return best_result


def find_total(lines):
    """Find final payable total (ignores cash tendered / change / loyalty points)."""
    max_y = max(line['y'] for line in lines) or 1.0
    candidates = []

    for idx, line in enumerate(lines):
        text = line['text']
        conf = line['conf']
        norm = strip_accents(text)

        if is_excluded_total_line(norm):
            continue

        is_strong = any(kw in norm for kw in TOTAL_STRONG)
        is_weak = any(kw in norm for kw in TOTAL_WEAK)

        parsed = parse_vnd_amount(text)
        source_line = text

        # Handle split-line total where keyword is on line idx and amount is on line idx + 1
        if (is_strong or is_weak) and parsed is None and idx + 1 < len(lines):
            next_line = lines[idx + 1]
            parsed = parse_vnd_amount(next_line['text'])
            if parsed is not None:
                source_line = f"{text} | {next_line['text']}"
                conf = round(0.5 * (conf + next_line['conf']), 4)

        if parsed is None:
            continue

        rel_y = line['y'] / max_y
        if is_strong:
            priority = 3
        elif is_weak:
            priority = 2
        elif rel_y >= 0.50:
            priority = 1
        else:
            continue

        amount_vnd, raw_str = parsed
        candidates.append((priority, rel_y, amount_vnd, raw_str, conf, source_line))

    if not candidates:
        return FieldResult(), None

    candidates.sort(key=lambda c: (c[0], c[1], c[2]), reverse=True)
    _, _, best_vnd, best_raw, best_conf, best_src = candidates[0]
    return FieldResult(value=best_raw, confidence=best_conf, source_line=best_src), best_vnd


def _looks_like_address(text, line_idx):
    norm = strip_accents(text)
    if any(wm in norm for wm in WATERMARK_NOISE):
        return False
    if any(prefix in norm for prefix in ('dia chi', 'dia ch:', 'd/c', 'dc:')):
        return True

    has_digit = any(ch.isdigit() for ch in text)
    has_street = any(kw in norm for kw in ADDRESS_STRONG_KWS)
    has_city = any(kw in norm for kw in ADDRESS_CITY_KWS)

    # Reject pure phone/website/MST lines that lack street or city cues
    if any(norm.startswith(c) for c in CONTACT_NOISE) and not (has_street or has_city):
        return False

    # Protect line 0 brand names that include a city (e.g. "LOTTE MART HÀ NỘI")
    if line_idx == 0:
        return has_digit and has_street
    return has_street or (has_digit and has_city)


def find_address(lines):
    """Find store address in the upper half of the receipt (supports 2-line wrap)."""
    max_y = max(line['y'] for line in lines) or 1.0

    for idx, line in enumerate(lines):
        if line['y'] / max_y > 0.55 and idx > 6:
            break
        if not _looks_like_address(line['text'], idx):
            continue

        cleaned = re.sub(
            r'^(?:địa\s*ch[ỉi]?|dia\s*ch[i]?|đ/c|d/c|dc)\s*[:.\-]?\s*',
            '',
            line['text'],
            flags=re.IGNORECASE,
        ).strip()
        parts = [cleaned or line['text'].strip()]
        confs = [line['conf']]

        # Check if address continues onto the next line
        if idx + 1 < len(lines):
            next_line = lines[idx + 1]
            next_norm = strip_accents(next_line['text'])
            has_addr_kw = any(kw in next_norm for kw in ADDRESS_STRONG_KWS + ADDRESS_CITY_KWS)
            is_noise = any(kw in next_norm for kw in SELLER_NOISE)
            is_date = bool(re.search(TIMESTAMP_PATTERNS[-1], next_line['text']))
            if has_addr_kw and not is_noise and not is_date:
                parts.append(next_line['text'].strip())
                confs.append(next_line['conf'])

        joined = ', '.join(dict.fromkeys(parts))
        mean_conf = round(sum(confs) / len(confs), 4)
        return FieldResult(value=joined, confidence=mean_conf, source_line=' | '.join(parts))

    return FieldResult()


def find_seller(lines, address_source):
    """Pick the top store/brand header line that is not an address, item row, or metadata."""
    addr_norm = strip_accents(address_source) if address_source else ''
    for line in lines[:6]:
        cleaned = line['text'].strip()
        norm = strip_accents(cleaned)

        if len(cleaned) < 3 or sum(ch.isalpha() for ch in cleaned) < 3:
            continue
        if addr_norm and norm in addr_norm:
            continue
        if is_item_or_barcode_line(cleaned):
            continue
        if any(noise in norm for noise in SELLER_NOISE):
            continue
        if any(prefix in norm for prefix in ('dia chi', 'd/c', 'dc:')):
            continue

        return FieldResult(value=cleaned, confidence=line['conf'], source_line=cleaned)

    first = lines[0]
    return FieldResult(value=first['text'].strip(), confidence=first['conf'], source_line=first['text'])


def extract_fields_layout(boxes: List[OCRBox]) -> Tuple[InvoiceFields, List[str]]:
    """
    Layout + rule-based Vietnamese KIE flow:
      1. Group 2D OCR boxes into reading-order lines
      2. Extract timestamp, total, address, and seller
    """
    lines = _build_visual_lines(boxes)
    if not lines:
        return InvoiceFields(), []

    timestamp_res = find_timestamp(lines)
    total_res, total_vnd = find_total(lines)
    address_res = find_address(lines)
    seller_res = find_seller(lines, address_res.source_line)

    fields = InvoiceFields(
        seller=seller_res,
        address=address_res,
        timestamp=timestamp_res,
        total=total_res,
        total_amount_vnd=total_vnd,
    )
    raw_lines = [line['text'] for line in lines]
    return fields, raw_lines


def extract_fields_raw(raw_texts: List[str]) -> InvoiceFields:
    """Naive raw-OCR baseline (ignores 2D reading order and cash-tendered exclusions)."""
    lines = [text.strip() for text in raw_texts if text and text.strip()]
    if not lines:
        return InvoiceFields()

    seller = FieldResult(value=lines[0], confidence=0.5, source_line=lines[0])

    address = FieldResult()
    for line in lines:
        norm = strip_accents(line)
        if any(kw in norm for kw in ('dia chi', 'duong', 'quan', 'phuong', 'ha noi', 'hcm')):
            address = FieldResult(value=line, confidence=0.5, source_line=line)
            break

    timestamp = FieldResult()
    for line in lines:
        match = re.search(TIMESTAMP_PATTERNS[-1], line)
        if match:
            timestamp = FieldResult(value=match.group(0), confidence=0.5, source_line=line)
            break

    total = FieldResult()
    total_vnd = None
    max_amount = -1
    for line in lines:
        parsed = parse_vnd_amount(line)
        if parsed and parsed[0] > max_amount:
            max_amount, raw_str = parsed
            total_vnd = max_amount
            total = FieldResult(value=raw_str, confidence=0.5, source_line=line)

    return InvoiceFields(
        seller=seller,
        address=address,
        timestamp=timestamp,
        total=total,
        total_amount_vnd=total_vnd,
    )
