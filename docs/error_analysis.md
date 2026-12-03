# Error Analysis Log — Held-Out Kaggle MC-OCR 2021 (n = 200)

This log documents failure modes measured on a **200-receipt strictly held-out test split** of the real **Kaggle MC-OCR 2021** dataset (`domixi1989/vietnamese-receipts-mc-ocr-2021`, `mcocr_train_df.csv`, 947 valid 4-field receipts split deterministically at `SEED=42` into 147 dev + 800 held-out test; first 200 test receipts evaluated) using **PaddleOCR PP-OCRv4 DBNet (ONNX Runtime)** + **VietOCR (`vgg_seq2seq`)**.

Reproduce at any time:
```bash
python -m scripts.download_mcocr
python -m scripts.evaluate --split test --limit 200
```

---

## 1. Quantitative Breakdown by Measured Degradation Bucket

| Condition Bucket | Receipts | Avg Blur Score (Laplacian Var) | Raw-OCR Macro F1 | Full Pipeline Macro F1 | F1 Gain | Full Macro EM | Full Macro CER |
|---|---:|---:|---:|---:|---:|---:|---:|
| `clean` | 128 | 1058.3 | 0.3029 | **0.6908** | +0.3879 | 0.5176 | 0.4086 |
| `rotated` (\|skew\| >= 3°) | 22 | 1507.1 | 0.2648 | **0.5847** | +0.3199 | 0.4545 | 0.6200 |
| `blur` (Laplacian var < 120) | 4 | 71.3 | 0.2208 | **0.5136** | +0.2928 | 0.3750 | 0.5238 |
| `glare` (glare ratio >= 0.08) | 1 | 719.0 | 0.1667 | **0.5000** | +0.3333 | 0.5000 | 0.5000 |
| `low_quality` (MC-OCR quality < 0.62) | 45 | 981.2 | 0.2122 | **0.4276** | +0.2154 | 0.2944 | 0.6486 |

Raw CSV and per-image JSON dump are saved in [`results/error_summary.csv`](../results/error_summary.csv) and [`results/error_cases.json`](../results/error_cases.json).

---

## 2. Key Ablation & Failure Findings on 200 Held-Out Receipts

1. **Where the accuracy gain actually comes from:**
   - **2D Layout & Rule-based KIE** contributes the largest jump (**+0.310 Macro F1**: `0.2760 -> 0.5857`) by clustering OCR boxes into visual lines and excluding cash-tendered / change / loyalty-point distractors.
   - **OpenCV Preprocessing** contributes an additional **+0.030 Macro F1** (`0.5857 -> 0.6167` with `+clahe`, `0.6154` with `full_pipeline`), with **CLAHE** giving the cleanest individual lift on faded thermal paper (`+0.031 F1`, reducing latency to `641.9 ms`).
   - **Honest negative finding on Perspective Warp:** Running unconditional 4-point contour warping (`+perspective` alone: `F1 0.5852`, `CER 0.5411`) occasionally crops inaccurately on cluttered table backgrounds and slightly worsens CER compared to no perspective warp, because PaddleOCR DBNet + polygon cropping already handles mild perspective distortion.

2. **Per-field bottleneck analysis (`full_pipeline`, n = 200):**
   - **Timestamp (`F1 0.7618`, `EM 0.7000`) & Total (`F1 0.7050`, `EM 0.7050`)**: Strongest fields thanks to structured Vietnamese date/currency patterns and exclusion rules.
   - **Address (`F1 0.6015`, `EM 0.1500`)**: High token overlap (`0.60`) but low exact match (`0.15`) because long multi-line Vietnamese addresses accumulate minor punctuation/diacritic errors and occasional wrapped lines.
   - **Seller (`F1 0.3933`, `EM 0.2750`)**: Hardest field for pure rules because MC-OCR annotates multi-line store + legal-entity headers (e.g., `BIG C DI AN` + `CTY TNHH EB BINH DUONG`) and stylized store logos that OCR drops or splits.

3. **Concrete next engineering steps:**
   - Replace rule-based `SELLER` / `ADDRESS` classification with a lightweight **LayoutLM / GNN token classifier** trained on the 147-receipt `dev` split (or full train split).
   - Gate `perspective_correct` behind stricter quad rectangularity checks so it only fires on high-confidence trapezoidal captures, keeping `+clahe` + `+deskew` as the default fast path.
   - Normalize Vietnamese old/new tone-mark placement (`HOÁ <-> HÓA`) in post-processing.
