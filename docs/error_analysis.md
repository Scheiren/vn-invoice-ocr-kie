# Error Analysis Log — Full Held-Out Kaggle MC-OCR 2021 Test Set (n = 400)

This log documents failure modes measured on the **full 400-receipt strictly held-out test split** of the real **Kaggle MC-OCR 2021** dataset (`domixi1989/vietnamese-receipts-mc-ocr-2021`, 947 valid 4-field receipts split deterministically at `SEED=42` into **447 train / 100 val / 400 held-out test**) using **OpenCV CLAHE + Deskew**, **0°/90°/180°/270° Page Orientation Recovery**, **PaddleOCR PP-OCRv4 DBNet (ONNX)**, **VietOCR (`vgg_seq2seq`)**, and our trained PyTorch **`ReceiptLineKIEModel` (Multi-Scale Char 1D-CNN `k=3 & k=5` + 20D Layout MLP + 2-Layer BiGRU + Residual 4-Head Self-Attention)**.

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
| `clean` | 282 | 1113.2 | 0.3342 | **0.7919** | +0.4577 | 0.6285 | 0.2261 |
| `rotated` (\|skew\| >= 3°) | 26 | 1181.2 | 0.2548 | **0.6981** | +0.4433 | 0.5288 | 0.3987 |
| `blur` (Laplacian var < 120) | 5 | 76.1 | 0.2223 | **0.6973** | +0.4750 | 0.4500 | 0.7439 |
| `low_quality` (MC-OCR quality < 0.62) | 87 | 974.3 | 0.2395 | **0.5676** | +0.3281 | 0.3966 | 0.4442 |

Raw CSV and per-image JSON dump are saved in [`results/error_summary.csv`](../results/error_summary.csv) and [`results/error_cases.json`](../results/error_cases.json).

---

## 2. Iterative Error-Driven Engineering Progression (n = 400 Held-Out Test)

| Iteration (All Strictly Evaluated on Same 400 Held-Out Receipts) | Macro F1 | Macro EM | Macro CER ↓ | Seller F1 | Address F1 | Timestamp F1 | Total F1 | Total CER ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`raw_ocr_baseline`) | 0.3071 | 0.1719 | 0.8737 | 0.0013 | 0.1678 | 0.6291 | 0.4300 | 0.4492 |
| Initial BiGRU (16D layout, `07268ad`) | 0.6847 | 0.5306 | 0.6898 | 0.4745 | 0.6300 | 0.8168 | 0.8175 | 0.1349 |
| + Outlier-Capped Clustering, Multi-Scale CNN (20D), Decoder Guards | 0.7070 | 0.5475 | 0.4198 | 0.4874 | 0.6570 | 0.8262 | 0.8575 | 0.0988 |
| **+ 90°/180°/270° Orientation Recovery, 2-Col Header Split, BiGRU + Multi-Head Self-Attention + EMA** | **0.7358** | **0.5694** | **0.2912** | **0.5221** | **0.6883** | **0.8504** | **0.8825** | **0.0751** |

### Root Causes Diagnosed on Validation Split & Fixed
1. **90°/180°/270° sideways & upside-down photos:** 31 receipts across the dataset (15 in test) had vertical boxes or upside-down text (`MINIMART ANAN` read backwards as `NYNVIDVWINIW`). Adding vertical-box ratio detection + RapidOCR's ONNX `text_cls` 0°/180° angle classifier recovered all 31 receipts automatically (`rotated` bucket F1 jumped `0.6178 -> 0.6981`, +0.0803).
2. **2-column receipt headers (`VinCommerce` logo left, stacked address right):** Splitting wide horizontal header gaps (`gap > 1.8 * row_h`) while preserving key-value `Label ... Amount` rows decoupled store logos from stacked addresses and bridged interleaved right-column address spans (`Seller F1: 0.4745 -> 0.5221`, `Seller CER: 1.86 -> 0.65`, `Address F1: 0.6300 -> 0.6883`).
3. **Outlier box snowballing (`CER 12.37`):** Capping box clustering height relative to median line height prevented a single vertical artifact box from collapsing an entire receipt into one line.
4. **Vietnamese receipt formatting edge cases:** Added `T.TOÁN` abbreviations, space-separated VND (`156 000`), spelled-out Vietnamese dates (`Ngày DD tháng MM năm YYYY`), split `Ngày ... Giờ: HH:MM` joining, barcode/watermark filtering, and date/leading-zero exclusion in `parse_vnd_amount()` (`Total F1: 0.8175 -> 0.8825`, `Total CER: 0.1349 -> 0.0751`).
5. **Global line-to-line reasoning (`BiGRU + Residual 4-Head Self-Attention`):** Added 4-head self-attention with key-padding masks and EMA checkpoint selection so each line directly compares against all other lines on the receipt.

### Remaining Failure Modes
- **Severely crumpled/faded thermal prints (`low_quality`, n = 87, Macro F1 `0.5676`):** OCR character corruption occurs before KIE runs — further gains require fine-tuning VietOCR on real MC-OCR crops or routing low-confidence/blurry images to a VLM fallback.
- **Stylized graphic logos missed by text detection:** Brand logos rendered as artwork (non-text fonts) occasionally produce zero DBNet boxes, capping `Seller EM` at `0.3900`.
