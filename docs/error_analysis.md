# Error Analysis Log — Full Held-Out Kaggle MC-OCR 2021 Test Set (n = 400)

This log documents failure modes and iterative engineering gains measured on the **full 400-receipt strictly held-out test split** of the real **Kaggle MC-OCR 2021** dataset (`domixi1989/vietnamese-receipts-mc-ocr-2021`, 947 valid 4-field receipts split deterministically at `SEED=42` into **447 train / 100 val / 400 held-out test**) using **OpenCV CLAHE + Deskew**, **0°/90°/180°/270° Page Orientation Recovery**, **PaddleOCR PP-OCRv4 DBNet (ONNX)**, **Domain-Fine-Tuned VietOCR (`vgg_seq2seq`)**, and our **Box-Level PyTorch `ReceiptLineKIEModel` (Multi-Scale Char 1D-CNN `k=3 & k=5` + 26D Row-Context Layout MLP + 2-Layer BiGRU + Residual 4-Head Self-Attention)**.

Reproduce at any time:
```bash
python -m scripts.download_mcocr
python -m scripts.finetune_vietocr
python -m scripts.build_ocr_cache
python -m scripts.train_kie
```

---

## 1. Quantitative Breakdown Across All 400 Held-Out Test Receipts

| Condition Bucket | Receipts | Avg Blur Score (Laplacian Var) | Raw-OCR Macro F1 | Neural KIE Macro F1 | F1 Gain | Neural Macro EM | Neural Macro CER ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `clean` | 282 | 1113.2 | 0.3483 | **0.9131** | +0.5648 | 0.7846 | 0.0844 |
| `rotated` (\|skew\| >= 3°) | 26 | 1181.2 | 0.2960 | **0.7972** | +0.5012 | 0.6635 | 0.2011 |
| `blur` (Laplacian var < 120) | 5 | 76.1 | 0.2141 | **0.8056** | +0.5915 | 0.5500 | 0.1447 |
| `low_quality` (MC-OCR quality < 0.62) | 87 | 974.3 | 0.2669 | **0.7619** | +0.4950 | 0.5546 | 0.2497 |

Raw CSV and per-image JSON dump are saved in [`results/error_summary.csv`](../results/error_summary.csv) and [`results/error_cases.json`](../results/error_cases.json).

---

## 2. Iterative Error-Driven Engineering Progression (n = 400 Held-Out Test)

Every design decision was diagnosed strictly on the **100-receipt validation split** and evaluated on the **exact same 400 held-out test receipts** (zero test leakage):

| Engineering Iteration (n = 400 Held-Out Test) | Macro F1 | Macro EM | Macro CER ↓ | Seller F1 | Address F1 | Timestamp F1 | Total F1 | Total CER ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0. `raw_ocr_baseline` (naive regex, no preproc) | 0.3071 | 0.1719 | 0.8737 | 0.0013 | 0.1678 | 0.6291 | 0.4300 | 0.4492 |
| 1. Line-BiGRU v1 (16D layout, weak text labels, `07268ad`) | 0.6847 | 0.5306 | 0.6898 | 0.4745 | 0.6300 | 0.8168 | 0.8175 | 0.1349 |
| 2. + Outlier-Capped Rows, Multi-Scale CNN (20D), Decoder Guards | 0.7070 | 0.5475 | 0.4198 | 0.4874 | 0.6570 | 0.8262 | 0.8575 | 0.0988 |
| 3. + 90°/180°/270° Orientation Recovery, 2-Col Split, 4-Head Self-Attn + EMA | 0.7358 | 0.5694 | 0.2912 | 0.5221 | 0.6883 | 0.8504 | 0.8825 | 0.0751 |
| 4. + Box-Level Reading-Order KIE (26D Row-Context) + 2D `anno_polygons` IoU Supervision | 0.7865 | 0.6212 | 0.1556 | 0.7044 | 0.6994 | 0.8495 | **0.8925** | **0.0750** |
| **5. + Domain-Fine-Tuned `VietOCR` on 2,714 Train Receipt Crops (`Val Crop CER: 15.37% -> 5.30%`)** | **0.8713** | **0.7237** | **0.1287** | **0.9064** | **0.8154** | **0.8785** | 0.8850 | 0.0838 |

### Why Each Breakthrough Worked
1. **Oracle Ceiling Diagnosis -> Box-Level KIE + 2D Polygon Supervision (+5.07 pts Macro F1, +18.23 pts Seller F1):**
   - Measuring the mathematical oracle upper bound on `val` showed that **any line-level classifier** was capped at `0.528 Seller F1` because 2-column headers (such as `VinCommerce` logos printed horizontally beside stacked addresses) merge distinct labels into the same horizontal row.
   - Classifying individual reading-order OCR boxes enriched with 26D row-context features (`row_has_total_kw`, `row_is_excluded_total`, intra-row column position) and supervising with exact 2D `anno_polygons` spatial overlap (98.6% hit rate on `train/val`) lifted `Seller F1` from `0.5221 -> 0.7044` (`Seller EM: 0.39 -> 0.58`) and cut `Macro CER` nearly in half (`0.2912 -> 0.1556`).
2. **Domain-Fine-Tuning `VietOCR` on Real MC-OCR Train Crops (+8.48 pts Macro F1, +20.20 pts Seller F1, +11.60 pts Address F1):**
   - Pretrained `VietOCR` (`vgg_seq2seq`) suffered `15.37%` character error rate on crumpled/faded Vietnamese thermal receipts (e.g., misreading `VinCommerce` as `MnCommerce` or `PHỐ MỎ` as `PHỔ MÒ`).
   - Fine-tuning `VietOCR` strictly on the 2,714 `train` polygon crops (freezing early VGG conv layers, early-stopping on 614 `val` crops) slashed `Val Crop CER` to **`5.30%`** (-65.5% relative), boosting held-out `Seller F1` to **`90.64%`** (`Seller EM: 81.50%`), `Address F1` to **`81.54%`**, and overall `Macro F1` to **`87.13%`** (`91.31%` on clean receipts).
3. **0°/90°/180°/270° Orientation Recovery (+8.0 pts on `rotated` bucket):**
   - Combining vertical-box aspect voting with RapidOCR's ONNX `text_cls` 0°/180° classifier automatically uprighted 31 sideways and upside-down receipts across the dataset (`rotated` Macro F1 rose from `0.6178 -> 0.7972`).

### Remaining Failure Modes (`~12.9%` Macro CER)
- **Severely degraded thermal receipts (`low_quality`, n = 87, Macro F1 `0.7619`):** Physical paper creases, torn corners, and completely faded ink account for most remaining errors where DBNet misses faint bounding boxes altogether.
- **Ambiguous multi-branch/agent headers:** Receipts listing both a parent corporation and a local kiosk/franchise name occasionally differ from single-entity ground-truth annotations.
