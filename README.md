# Vietnamese Invoice OCR & Key Information Extraction (KIE)

[![CI](https://github.com/Scheiren/vn-invoice-ocr-kie/actions/workflows/ci.yml/badge.svg)](https://github.com/Scheiren/vn-invoice-ocr-kie/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU-005ced)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688)
![License](https://img.shields.io/badge/License-MIT-green)

End-to-end Vietnamese receipt OCR and structured Key Information Extraction pipeline built and evaluated on **all 947 valid 4-field receipts** of the real **Kaggle MC-OCR 2021** dataset (**447 train / 100 val / 400 strictly held-out test**). Combines **OpenCV preprocessing**, **PaddleOCR DBNet (ONNX)** detection, **VietOCR** recognition, and a custom **PyTorch Char-CNN + 2D Layout BiGRU line classifier (`ReceiptLineKIEModel`)** trained on an RTX 3060 GPU, served via **FastAPI, Pydantic, Streamlit, pytest + GitHub Actions CI, and Docker Compose**.

---

## Live Extraction Example (Real Kaggle MC-OCR 2021)

![Demo Extraction on Real MC-OCR Receipt](results/demo_extraction.png)

<details>
<summary>Validated Pydantic JSON output from <code>POST /extract</code> (<code>mcocr_public_145013tlipr.jpg</code>)</summary>

```json
{
  "fields": {
    "seller": { "value": "MINIMART ANAN", "confidence": 0.9172, "source_line": "MINIMART ANAN" },
    "address": { "value": "Chợ Sủi Phú Thị Gia Lâm", "confidence": 0.8971, "source_line": "Chợ Sủi Phú Thị Gia Lâm" },
    "timestamp": { "value": "10/08/2020-17:12", "confidence": 0.8802, "source_line": "SỐ GD: 000AC2212008001287 Ngày: 10/08/2020-17:12" },
    "total": { "value": "42,000", "confidence": 0.9193, "source_line": "Tổng tiền 42,000" },
    "total_amount_vnd": 42000
  },
  "backend": "det:paddle_onnx+rec:vietocr+kie:neural",
  "preprocess_used": true,
  "latency_ms": 744.74
}
```

</details>

---

## Architecture

```mermaid
flowchart LR
    A["Real MC-OCR Receipt"] --> B["OpenCV Preprocess\n(Resize, Deskew, CLAHE)"]
    B --> C["Text Detection\n(PaddleOCR PP-OCRv4 DBNet ONNX)"]
    C --> D["Text Recognition\n(VietOCR vgg_seq2seq / ONNX CNN opt-in)"]
    D --> E["Trained PyTorch Neural KIE\n(Char 1D-CNN + 2D Layout + BiGRU)"]
    E --> F["Pydantic JSON\n(seller, address, timestamp, total)"]
    F --> G["FastAPI (/extract, /health)\n& Streamlit UI"]
```

---

## Benchmarks & Results (Real Kaggle MC-OCR 2021)

Dataset: [`domixi1989/vietnamese-receipts-mc-ocr-2021`](https://www.kaggle.com/datasets/domixi1989/vietnamese-receipts-mc-ocr-2021) — all **947 valid 4-field receipts** deterministically split at `SEED=42` into **447 train / 100 val / 400 strictly held-out test**.

### 1. Full 400-Receipt Held-Out Test Comparison: Raw vs Rule vs Trained PyTorch Neural KIE (`scripts/train_kie.py`)

Custom **546K-parameter `ReceiptLineKIEModel`** (`src/kie_model.py`: Vietnamese Char 1D-CNN + 16D spatial/lexical layout projection + 2-layer Bidirectional GRU) trained for 35 epochs on **RTX 3060 GPU** with `AdamW`, `LinearLR` warmup (5 epochs) + `CosineAnnealingWarmRestarts` (`SequentialLR`), mixed precision (`torch.amp.GradScaler`), gradient clipping (`max_norm=1.0`), class-weighted `CrossEntropyLoss` + label smoothing, and a 5-epoch augmentation cool-down phase:

| Method (Full Held-Out Test, n = 400) | Macro F1 | Macro EM | Seller F1 | Address F1 | Timestamp F1 | Total F1 | Total CER |
|---|---:|---:|---:|---:|---:|---:|---:|
| `raw_ocr_baseline` (no preproc + naive regex) | 0.2832 | 0.1512 | 0.0013 | 0.1682 | 0.6156 | 0.3475 | 0.6722 |
| `rule_kie_no_preproc` (no preproc + 2D layout/rules) | 0.6120 | 0.4750 | 0.3217 | 0.6015 | 0.7925 | 0.7325 | 0.1984 |
| `rule_kie_preproc` (CLAHE + deskew + 2D layout/rules) | 0.6477 | 0.5019 | 0.4478 | 0.5923 | 0.8158 | 0.7350 | 0.2012 |
| **`neural_kie_preproc` (CLAHE + deskew + Trained PyTorch BiGRU)** | **0.6847** | **0.5306** | **0.4745** | **0.6300** | **0.8168** | **0.8175** | **0.1349** |

- **Trained Neural KIE vs Rule KIE (n = 400 held-out):** Beats rule-based KIE on **every field** (+0.037 Macro F1, +0.029 Macro EM, **+0.083 Total F1**, **+0.038 Address F1**, **+0.027 Seller F1**; Total CER cut by 33% from `0.201 -> 0.135`).
- *Note on uncapped CER:* Macro CER uses standard uncapped `edit_distance / len(target)`; merging 2 candidate lines on short 1-word `seller` names raises `Seller CER` (`1.11 -> 1.86`) even while both `Seller F1` (`0.448 -> 0.475`) and `Seller EM` (`0.345 -> 0.370`) improve.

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
| `VietOCR` VGG19 CNN (32x256, B=1) | 25.25 ms / 31.00 ms | **16.33 ms / 22.95 ms** | **1.55x** | `1.37e-6` |
| `VietOCR` VGG19 CNN (32x256, B=8) | 146.95 ms / 179.43 ms | **120.07 ms / 139.94 ms** | **1.22x** | `1.37e-6` |
| Live End-to-End Pipeline (10 MC-OCR receipts) | **1971.5 ms / 3335.6 ms** | 2233.7 ms / 3766.7 ms | 0.88x | **10/10 receipts** |

*Profiling decision:* While ONNX Runtime accelerates the isolated VGG19 CNN by **1.22x–1.55x** on CPU with 10/10 identical receipt outputs, hybrid `ORT-CNN + PyTorch-Seq2Seq` runs slower end-to-end (`0.88x`) due to autoregressive decoding and OpenMP/ORT thread contention. Default inference therefore keeps PaddleOCR DBNet in ONNX Runtime (`RapidOCR`) and VietOCR in PyTorch (`vietocr_onnx` remains selectable for benchmarking).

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
