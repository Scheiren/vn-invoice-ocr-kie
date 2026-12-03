# Error Analysis Log — Full Held-Out Kaggle MC-OCR 2021 Test Set (n = 400)

This log documents failure modes measured on the **full 400-receipt strictly held-out test split** of the real **Kaggle MC-OCR 2021** dataset (`domixi1989/vietnamese-receipts-mc-ocr-2021`, 947 valid 4-field receipts split deterministically at `SEED=42` into **447 train / 100 val / 400 held-out test**) using **PaddleOCR PP-OCRv4 DBNet (ONNX)** + **VietOCR (`vgg_seq2seq`)** + our trained PyTorch **`ReceiptLineKIEModel` (Char 1D-CNN + 2D Layout MLP + Receipt-level BiGRU)**.

Reproduce at any time:
```bash
python -m scripts.download_mcocr
python -m scripts.build_ocr_cache
python -m scripts.train_kie
```

---

## 1. Quantitative Breakdown Across All 400 Held-Out Test Receipts

| Condition Bucket | Receipts | Avg Blur Score (Laplacian Var) | Raw-OCR Macro F1 | Neural KIE Macro F1 | F1 Gain | Neural Macro EM | Neural Macro CER |
|---|---:|---:|---:|---:|---:|---:|---:|
| `clean` | 282 | 1113.2 | 0.3150 | **0.7404** | +0.4254 | 0.5860 | 0.6831 |
| `rotated` (\|skew\| >= 3°) | 26 | 1181.3 | 0.2630 | **0.6178** | +0.3548 | 0.4712 | 0.5544 |
| `blur` (Laplacian var < 120) | 5 | 76.0 | 0.1704 | **0.6253** | +0.4549 | 0.4000 | 0.8807 |
| `low_quality` (MC-OCR quality < 0.62) | 87 | 974.3 | 0.1924 | **0.5276** | +0.3352 | 0.3764 | 0.7409 |

Raw CSV and per-image JSON dump are saved in [`results/error_summary.csv`](../results/error_summary.csv) and [`results/error_cases.json`](../results/error_cases.json).

---

## 2. Rule KIE vs Trained PyTorch `ReceiptLineKIEModel` Error Analysis (n = 400)

1. **Why we trained `ReceiptLineKIEModel` after analyzing rule KIE errors:**
   - Rule-based KIE plateaued at **Macro F1 `0.6477`** (`EM 0.5019`) on the 400 held-out receipts, struggling on multi-line `SELLER` headers, wrapped `ADDRESS` lines, and receipts whose final `TOTAL` uses non-standard labels.
   - Training a 546K-parameter **Char 1D-CNN + 2D Layout + BiGRU** line classifier on the 447 train receipts (with 100 val receipts for checkpoint selection, RTX 3060 GPU, `AdamW`, `LinearLR` warmup + `CosineAnnealingWarmRestarts`, AMP `GradScaler`, and 5-epoch cool-down) lifted **every single field** on the 400 held-out receipts:
     - **Total F1:** `0.7350 -> 0.8175` (**+0.0825**; `Total CER` dropped `0.2012 -> 0.1349`)
     - **Address F1:** `0.5923 -> 0.6300` (**+0.0377**; `Address CER` dropped `0.6297 -> 0.5973`)
     - **Seller F1:** `0.4478 -> 0.4745` (**+0.0267**; `Seller EM` rose `0.3450 -> 0.3700`)
     - **Timestamp F1:** `0.8158 -> 0.8168` (`EM 0.7500`, `CER 0.1633`)
     - **Macro F1:** `0.6477 -> 0.6847` (**+0.0370** over rule KIE, **+0.4015** over raw baseline)

2. **Remaining failure modes & honest CER tradeoff:**
   - **Uncapped Seller CER (`1.86`):** Even though `Seller F1` (`0.4745`) and `Seller EM` (`0.3700`) both beat rule KIE, merging 2 lines on receipts whose ground-truth seller is a short 1-word brand (e.g., `VINMART`) inflates uncapped `edit_distance / len(target)` above `1.0`, pulling Macro CER up (`0.525 -> 0.690`).
   - **Low-quality receipts (`n = 87`, Macro F1 `0.5276`):** Crumpled/faded thermal prints drop characters during OCR before KIE ever sees the text — fixing these requires fine-tuning VietOCR on real MC-OCR crops or routing low-quality images to a VLM fallback.
   - **Preprocessing ablation finding (200-receipt sweep):** Unconditional 4-point `perspective_correct` slightly degraded CER (`0.490 -> 0.541`) on cluttered desk backgrounds, so default inference uses **OpenCV CLAHE + deskew** (`perspective` opt-in).
