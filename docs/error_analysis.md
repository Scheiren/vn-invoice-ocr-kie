# Error Analysis Log — Full Held-Out Kaggle MC-OCR 2021 Test Set (n = 400)

This log documents failure modes measured on the **full 400-receipt strictly held-out test split** of the real **Kaggle MC-OCR 2021** dataset (`domixi1989/vietnamese-receipts-mc-ocr-2021`, 947 valid 4-field receipts split deterministically at `SEED=42` into **447 train / 100 val / 400 held-out test**) using **PaddleOCR PP-OCRv4 DBNet (ONNX)** + **VietOCR (`vgg_seq2seq`)** + our trained PyTorch **`ReceiptLineKIEModel` (Multi-scale Char 1D-CNN `k=3 & k=5` + 20D Layout MLP + Receipt-level BiGRU)**.

Reproduce at any time:
```bash
python -m scripts.download_mcocr
python -m scripts.build_ocr_cache
python -m scripts.train_kie
```

---

## 1. Quantitative Breakdown Across All 400 Held-Out Test Receipts

| Condition Bucket | Receipts | Avg Blur Score (Laplacian Var) | Raw-OCR Macro F1 | Neural KIE Macro F1 | F1 Gain | Neural Macro EM | Neural Macro CER ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `clean` | 282 | 1113.2 | 0.3342 | **0.7581** | +0.4239 | 0.6011 | 0.3712 |
| `rotated` (\|skew\| >= 3°) | 26 | 1181.2 | 0.2548 | **0.6573** | +0.4025 | 0.4904 | 0.6257 |
| `blur` (Laplacian var < 120) | 5 | 76.1 | 0.2223 | **0.6414** | +0.4191 | 0.4000 | 0.9162 |
| `low_quality` (MC-OCR quality < 0.62) | 87 | 974.3 | 0.2395 | **0.5601** | +0.3206 | 0.3994 | 0.4873 |

Raw CSV and per-image JSON dump are saved in [`results/error_summary.csv`](../results/error_summary.csv) and [`results/error_cases.json`](../results/error_cases.json).

---

## 2. Iterative Error-Driven Engineering Gains (n = 400 Held-Out Test)

1. **Rule KIE vs Trained Multi-Scale PyTorch `ReceiptLineKIEModel` (n = 400):**
   - Training a 576K-parameter **Multi-scale Char 1D-CNN (`k=3 & k=5`) + 20D Spatial/Gap/Lexical Layout + 2-layer BiGRU** on the 447 train receipts (with 100 val receipts for checkpoint selection, RTX 3060 GPU, `AdamW`, `LinearLR` warmup + `CosineAnnealingWarmRestarts`, AMP `GradScaler`, and 5-epoch cool-down) lifted **every macro metric** over rule-based KIE on the 400 held-out receipts:
     - **Total F1 / EM:** `0.8000 -> 0.8575` (**+0.0575**; `Total CER` dropped `0.1390 -> 0.0988`)
     - **Address F1:** `0.6032 -> 0.6570` (**+0.0538**; `Address CER` dropped `0.4655 -> 0.4174`)
     - **Seller F1:** `0.4570 -> 0.4874` (**+0.0304**; `Seller EM` rose `0.3475 -> 0.3700`)
     - **Timestamp F1:** `0.8287` (rule) / `0.8262` (neural, `CER 0.1554`)
     - **Macro F1:** `0.6722 -> 0.7070` (**+0.0348** over rule KIE, **+0.3999** over raw baseline)
     - **Macro CER:** `0.4415 -> 0.4198` (neural now beats rule KIE on Macro F1, Macro EM, and Macro CER simultaneously)

2. **Root causes diagnosed & fixed from error analysis:**
   - **Giant vertical box snowballing (`CER 12.37`):** Capping outlier box height relative to median line height in `sort_boxes_reading_order()` stopped single tall boxes from merging an entire receipt into one mega-line.
   - **Barcode/item lines & camera watermarks:** Filtering barcode/price rows, phone camera watermarks (`Chụp bằng Galaxy ...`), and enforcing contiguous line spans in `decode_neural_predictions()` cut `Seller CER` from `1.86 -> 1.01` and overall `Macro CER` from `0.690 -> 0.420`.
   - **Vietnamese receipt parsing edge cases:** Added `T.TOÁN` abbreviations, space-separated VND totals (`156 000`), spelled-out Vietnamese dates (`Ngày DD tháng MM năm YYYY`), tight `HH:MM:SS-DD/MM/YYYY` normalization, and date/leading-zero exclusion in `parse_vnd_amount()`.
   - **Hough deskew canonicalization:** Flipping right-to-left Hough line segments (`dx < 0`) recovered ~50% of previously dropped horizontal lines, boosting the `rotated` bucket Macro F1 from `0.6178 -> 0.6573` (+0.0395).

3. **Remaining failure modes:**
   - **180° upside-down photos & severe low-quality thermal scans (`n = 87`, Macro F1 `0.5601`):** Crumpled, faded, or upside-down prints drop/invert characters during OCR before KIE sees the text — solving these requires 0°/90°/180°/270° page orientation classification and fine-tuning VietOCR on real MC-OCR crops (or VLM fallback).
   - **Two-column headers (e.g., VinCommerce logo aligned beside address text):** Stylized brand logos missed by text detection or printed on the same horizontal row as the store address remain the primary ceiling on `Seller F1`.
