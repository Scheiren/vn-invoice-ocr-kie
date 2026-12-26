# Vietnamese Invoice OCR & Key Information Extraction (KIE)

[![CI](https://github.com/Scheiren/vn-invoice-ocr-kie/actions/workflows/ci.yml/badge.svg)](https://github.com/Scheiren/vn-invoice-ocr-kie/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU-005ced)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688)
![License](https://img.shields.io/badge/License-MIT-green)

End-to-end Vietnamese receipt OCR and structured Key Information Extraction pipeline built and evaluated on **all 947 valid 4-field receipts** of the real **Kaggle MC-OCR 2021** dataset (**447 train / 100 val / 400 strictly held-out test**). Combines **OpenCV preprocessing**, **automatic 0°/90°/180°/270° page orientation recovery**, **PaddleOCR DBNet (ONNX)** detection, **VietOCR** recognition, and a custom **PyTorch Multi-Scale Char-CNN + 20D Layout BiGRU + Multi-Head Self-Attention line classifier (`ReceiptLineKIEModel`)** trained on an RTX 3060 GPU, served via **FastAPI, Pydantic, Streamlit, pytest + GitHub Actions CI, and Docker Compose**.

---

## Live Extraction Example (Real Kaggle MC-OCR 2021)

![Demo Extraction on Real MC-OCR Receipt](results/demo_extraction.png)

<details>
<summary>Validated Pydantic JSON output from <code>POST /extract</code> (<code>mcocr_public_145013tlipr.jpg</code>)</summary>

```json
{
  "fields": {
    "seller": { "value": "MINIMART ANAN", "confidence": 0.9779, "source_line": "MINIMART ANAN" },
    "address": { "value": "Chợ Sủi Phú Thị Gia Lâm", "confidence": 0.9592, "source_line": "Chợ Sủi Phú Thị Gia Lâm" },
    "timestamp": { "value": "10/08/2020-17:12", "confidence": 0.9706, "source_line": "SỐ GD: 000AC2212008001287 Ngày: 10/08/2020-17:12" },
    "total": { "value": "42,000", "confidence": 0.9506, "source_line": "Tổng cộng: 42,000" },
    "total_amount_vnd": 42000
  },
  "backend": "det:paddle_onnx+rec:vietocr+kie:neural",
  "preprocess_used": true
}
```

</details>

---

## Architecture

```mermaid
flowchart LR
    A["Real MC-OCR Receipt"] --> B["OpenCV Preprocess\n(EXIF, Resize, Deskew, CLAHE)"]
    B --> C["Text Detection & Orientation\n(PaddleOCR DBNet + 0°/90°/180°/270° Cls ONNX)"]
    C --> D["Text Recognition\n(VietOCR vgg_seq2seq / ONNX CNN opt-in)"]
    D --> E["2-Col Reading Order +\nPyTorch Neural KIE\n(Multi-Scale Char-CNN + 20D Layout +\nBiGRU + Multi-Head Self-Attention)"]
    E --> F["Pydantic JSON\n(seller, address, timestamp, total)"]
    F --> G["FastAPI (/extract, /health)\n& Streamlit UI"]
```

---

## Benchmarks & Results (Real Kaggle MC-OCR 2021)

Dataset: [`domixi1989/vietnamese-receipts-mc-ocr-2021`](https://www.kaggle.com/datasets/domixi1989/vietnamese-receipts-mc-ocr-2021) — all **947 valid 4-field receipts** deterministically split at `SEED=42` into **447 train / 100 val / 400 strictly held-out test**.

### 1. Full 400-Receipt Held-Out Test Comparison: Raw vs Rule vs Trained PyTorch Neural KIE (`scripts/train_kie.py`)

Custom **840K-parameter `ReceiptLineKIEModel`** (`src/kie_model.py`: Multi-scale Vietnamese Char 1D-CNN `k=3 & k=5` + 20D spatial/gap/lexical layout projection + 2-layer Bidirectional GRU + Residual 4-Head Self-Attention) trained for 35 epochs on **RTX 3060 GPU** with `AdamW`, `LinearLR` warmup (5 epochs) + `CosineAnnealingWarmRestarts` (`SequentialLR`), EMA weight tracking, mixed precision (`torch.amp.GradScaler`), gradient clipping (`max_norm=1.0`), class-weighted `CrossEntropyLoss` + label smoothing, and a 5-epoch augmentation cool-down phase:

| Method (Full Held-Out Test, n = 400) | Macro F1 | Macro EM | Macro CER ↓ | Seller F1 | Address F1 | Timestamp F1 | Total F1 | Total CER ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw_ocr_baseline` (no preproc + naive regex) | 0.3071 | 0.1719 | 0.8737 | 0.0013 | 0.1678 | 0.6291 | 0.4300 | 0.4492 |
| `rule_kie_no_preproc` (no preproc + 2D layout/rules) | 0.6365 | 0.4969 | 0.4395 | 0.3328 | 0.6110 | 0.8197 | 0.7825 | 0.1485 |
| `rule_kie_preproc` (CLAHE + deskew + 90°/180°/270° orient + 2-col rules) | 0.6975 | 0.5456 | 0.3382 | 0.4765 | 0.6305 | **0.8504** | 0.8325 | 0.1161 |
| **`neural_kie_preproc` (Full Preproc + Trained PyTorch BiGRU-SelfAttn)** | **0.7358** | **0.5694** | **0.2912** | **0.5221** | **0.6883** | **0.8504** | **0.8825** | **0.0751** |

- **Trained Neural KIE vs Rule KIE (n = 400 held-out):** Beats rule-based KIE on **every macro metric** (+0.0383 Macro F1, +0.0238 Macro EM, **-0.0470 Macro CER**), with **+0.0500 Total F1** (`Total CER` cut to **0.0751**), **+0.0578 Address F1** (`Address CER` cut `0.3526 -> 0.3043`), and **+0.0456 Seller F1** (`Seller CER` cut `0.7501 -> 0.6516`).
- **Key error-driven improvements:** Adding 0°/90°/180°/270° page orientation recovery (31 rotated receipts recovered across the dataset), 2-column header splitting (separating left-column logos like `VinCommerce` from right-column stacked addresses), outlier-capped row clustering, and residual Multi-Head Self-Attention lifted held-out Macro F1 from `0.6847 -> 0.7358` and cut Macro CER by **57.8% relative** (`0.6898 -> 0.2912`).

![Neural KIE Training Curves](results/kie_train_curves.png)
![Held-Out 400-Receipt Comparison](results/kie_comparison_400.png)

### 2. Preprocessing Ablation (`scripts/evaluate.py --split test --limit 200`)

| Preprocessing Variant (Rule KIE, n = 200) | Macro F1 | Macro EM | Macro CER | Avg Latency |
|---|---:|---:|---:|---:|
| `raw_ocr_baseline` | 0.2760 | 0.1412 | 0.8915 | 694.9 ms |
| `layout_no_preproc` | 0.5857 | 0.4387 | 0.4900 | 694.9 ms |
| `+perspective` (4-pt contour warp) | 0.5852 | 0.4350 | 0.5411 | 653.5 ms |
| `+deskew` (Hough + `minAreaRect`) | 0.5956 | 0.4437 | 0.5262 | 684.0 ms |
| `+clahe` (LAB L-channel contrast norm) | **0.6167** | **0.4600** | 0.5052 | **641.9 ms** |
| `full_pipeline` (`+perspective +deskew +clahe`) | 0.6154 | 0.4575 | **0.4886** | 671.5 ms |

*Finding:* Unconditional 4-point perspective warp degrades CER (`0.490 -> 0.541`) on cluttered backgrounds, so default inference uses **CLAHE + deskew** (`perspective` opt-in).

![Preprocessing Ablation](results/ablation.png)

### 3. ONNX Runtime CPU Export & End-to-End Profiling (`scripts/onnx_export_bench.py`)

Exported **VietOCR's pretrained VGG19 CNN encoder** (`vietocr_cnn.onnx`, 76.9 MB, `max_abs_diff = 1.37e-6` vs unmodified `Vgg.forward`) and integrated it into `TextRecognizer(backend='vietocr_onnx')`:

| Benchmark (CPU) | PyTorch CPU (mean / p95) | ONNX Runtime CPU (mean / p95) | Speedup | Exact Parity |
|---|---:|---:|---:|---:|
| `VietOCR` VGG19 CNN (32x256, B=1) | 30.43 ms / 33.32 ms | **22.53 ms / 27.62 ms** | **1.35x** | `1.37e-6` |
| `VietOCR` VGG19 CNN (32x256, B=8) | 172.65 ms / 183.62 ms | **147.93 ms / 162.16 ms** | **1.17x** | `1.37e-6` |
| Live End-to-End Pipeline (10 MC-OCR receipts) | **2461.27 ms / 4736.53 ms** | 2738.33 ms / 5247.76 ms | 0.90x | **10/10 receipts** |

*Profiling decision:* While ONNX Runtime accelerates the isolated VGG19 CNN by **1.17x–1.35x** on CPU with 10/10 identical receipt outputs, hybrid `ORT-CNN + PyTorch-Seq2Seq` runs slightly slower end-to-end (`0.90x`) due to autoregressive decoding and OpenMP/ORT thread contention. Default inference therefore keeps PaddleOCR DBNet in ONNX Runtime (`RapidOCR`) and VietOCR in PyTorch (`vietocr_onnx` remains selectable for benchmarking).

![ONNX CPU Benchmark](results/onnx_benchmark.png)

### 4. Error Analysis Log
See [`docs/error_analysis.md`](docs/error_analysis.md) for breakdown across `clean` (n=282), `rotated` (n=26), `blur` (n=5), and `low_quality` (n=87) receipts on the full 400-receipt held-out test set.

---

## Project Structure

```text
.
├── .github/workflows/ci.yml     # GitHub Actions CI (pytest on push/PR)
├── app/
│   ├── api.py                   # FastAPI service (/health, /extract)
│   └── streamlit_app.py         # Interactive Streamlit demo UI
├── src/
│   ├── config.py                # Constants, MC-OCR split config, set_seed()
│   ├── schemas.py               # Pydantic v2 response models
│   ├── preprocess.py            # OpenCV resize, perspective, deskew, CLAHE
│   ├── ocr.py                   # PaddleOCR DBNet ONNX + VietOCR (PyTorch & ONNX CNN)
│   ├── kie.py                   # 2D layout/rule Vietnamese KIE & raw baseline
│   ├── kie_model.py             # Trained PyTorch ReceiptLineKIEModel (Char-CNN + Layout BiGRU)
│   ├── pipeline.py              # End-to-end InvoiceOCRPipeline
│   └── metrics.py               # CER, Exact Match, Token F1, MC-OCR CSV loader
├── scripts/
│   ├── download_mcocr.py        # Download MC-OCR CSV + 1,155 real receipts from Kaggle
│   ├── build_ocr_cache.py       # Cache OCR outputs for all 947 receipts (447/100/400 split)
│   ├── train_kie.py             # Train ReceiptLineKIEModel on GPU + evaluate all 400 test receipts
│   ├── onnx_export_bench.py     # Export VietOCR CNN to ONNX + component & E2E CPU benchmark
│   └── evaluate.py              # Preprocessing ablation sweep
├── tests/
│   ├── test_pipeline.py         # Preprocessing, rule/neural KIE, Pydantic, metrics & ONNX tests
│   └── test_api.py              # FastAPI /health & /extract tests on real MC-OCR receipt
├── docs/error_analysis.md       # Public error log on all 400 held-out MC-OCR receipts
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── LICENSE
```

---

## Quickstart

```bash
# 1. Install dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps vietocr

# 2. Download real Kaggle MC-OCR 2021 (only CSV + 1,155 receipt images)
python -m scripts.download_mcocr

# 3. Cache OCR, train PyTorch Neural KIE on GPU & evaluate all 400 held-out test receipts
python -m scripts.build_ocr_cache
python -m scripts.train_kie
python -m scripts.onnx_export_bench

# 4. Run FastAPI & Streamlit locally
uvicorn app.api:app --host 0.0.0.0 --port 8000
streamlit run app/streamlit_app.py

# 5. Run tests or launch via Docker Compose
pytest -v
docker compose up --build
```

---

## Author
**Nguyễn Vũ Hoàng Anh** — B.Eng. in Data Engineering, PTIT | [github.com/Scheiren](https://github.com/Scheiren)
