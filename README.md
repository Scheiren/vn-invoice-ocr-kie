# Vietnamese Invoice OCR & Key Information Extraction (KIE)

[![CI](https://github.com/Scheiren/vn-invoice-ocr-kie/actions/workflows/ci.yml/badge.svg)](https://github.com/Scheiren/vn-invoice-ocr-kie/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU-005ced)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688)
![License](https://img.shields.io/badge/License-MIT-green)

End-to-end Vietnamese receipt OCR and structured Key Information Extraction pipeline evaluated on a **200-receipt held-out test split** of the real **Kaggle MC-OCR 2021** dataset (4 fields: `seller`, `address`, `timestamp`, `total`). Built with **Python, PyTorch, OpenCV, PaddleOCR (DBNet ONNX), VietOCR, ONNX Runtime, FastAPI, Pydantic, Streamlit, pytest, and Docker Compose**.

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
  "backend": "det:paddle_onnx+rec:vietocr",
  "preprocess_used": true,
  "latency_ms": 744.74
}
```

</details>

---

## Architecture

```mermaid
flowchart LR
    A["Real MC-OCR Receipt"] --> B["OpenCV Preprocess\n(Resize, Perspective, Deskew, CLAHE)"]
    B --> C["Text Detection\n(PaddleOCR PP-OCRv4 DBNet ONNX)"]
    C --> D["Text Recognition\n(VietOCR vgg_seq2seq / ONNX CNN option)"]
    D --> E["2D Layout & Rule KIE\n(Reading-Order + VN Regex)"]
    E --> F["Pydantic JSON\n(seller, address, timestamp, total)"]
    F --> G["FastAPI (/extract, /health)\n& Streamlit UI"]
```

---

## Benchmarks & Ablation Results (Real Kaggle MC-OCR 2021)

Dataset: [`domixi1989/vietnamese-receipts-mc-ocr-2021`](https://www.kaggle.com/datasets/domixi1989/vietnamese-receipts-mc-ocr-2021) (947 valid 4-field receipts split deterministically at `SEED=42` into **147 dev** + **800 held-out test**; reported below on the first **200 strictly held-out test receipts**).

### 1. Held-Out Preprocessing & KIE Ablation (`scripts/evaluate.py --split test --limit 200`)

Backend: `det:paddle_onnx` (RapidOCR CPU) + `rec:vietocr` (`vgg_seq2seq` on RTX 3060 GPU).

| Pipeline Variant | Macro F1 | Macro EM | Macro CER | Avg Latency |
|---|---:|---:|---:|---:|
| `raw_ocr_baseline` (no preproc + naive regex) | 0.2760 | 0.1412 | 0.8915 | 694.9 ms |
| `layout_no_preproc` (+ 2D layout & rule KIE) | 0.5857 | 0.4387 | 0.4900 | 694.9 ms |
| `+perspective` (4-pt contour warp) | 0.5852 | 0.4350 | 0.5411 | 653.5 ms |
| `+deskew` (Hough + `minAreaRect`) | 0.5956 | 0.4437 | 0.5262 | 684.0 ms |
| `+clahe` (LAB L-channel contrast norm) | **0.6167** | **0.4600** | 0.5052 | **641.9 ms** |
| `full_pipeline` (perspective + deskew + CLAHE + layout KIE) | 0.6154 | 0.4575 | **0.4886** | 671.5 ms |

**Key Takeaways (n = 200 held-out):**
- **2D Layout & Rule KIE** drives most of the accuracy gain (**+0.310 Macro F1**: `0.2760 -> 0.5857`), while **OpenCV preprocessing** adds **+0.031 F1** (`0.5857 -> 0.6167` with CLAHE alone; `0.6154` full).
- **Per-field F1 (`full_pipeline`):** **Timestamp** `0.7618` | **Total** `0.7050` | **Address** `0.6015` | **Seller** `0.3933`.
- Unconditional `+perspective` slightly degrades CER (`0.4900 -> 0.5411`) when cluttered backgrounds cause bad contour crops, while `+clahe` gives the cleanest accuracy and latency balance.
- *Note on CER:* CER uses standard uncapped `edit_distance / len(target)`, so multi-line or noisy `seller` predictions (`Seller CER = 1.06`) can exceed `1.0` and pull Macro CER upward.

![Preprocessing Ablation](results/ablation.png)

### 2. ONNX Runtime CPU Export & Live Profiling (`scripts/onnx_export_bench.py`)

Exported **VietOCR's real pretrained VGG19 CNN encoder** (`vietocr_cnn.onnx`, 76.9 MB, `max_abs_diff = 1.37e-6` vs unmodified `Vgg.forward`) and integrated it directly into `TextRecognizer(backend='vietocr_onnx')` via `ONNXVietOCRCNN` in [src/ocr.py](src/ocr.py):

| Benchmark (CPU) | PyTorch CPU (mean / p95) | ONNX Runtime CPU (mean / p95) | Speedup | Exact Parity |
|---|---:|---:|---:|---:|
| `VietOCR` VGG19 CNN (32x256, B=1) | 25.25 ms / 31.00 ms | **16.33 ms / 22.95 ms** | **1.55x** | `1.37e-6` |
| `VietOCR` VGG19 CNN (32x256, B=8) | 146.95 ms / 179.43 ms | **120.07 ms / 139.94 ms** | **1.22x** | `1.37e-6` |
| Live End-to-End Pipeline (10 MC-OCR receipts) | **1971.5 ms / 3335.6 ms** | 2233.7 ms / 3766.7 ms | 0.88x | **10/10 receipts** |

**Profiling Insight:** While ONNX Runtime accelerates the isolated VietOCR VGG19 CNN by **1.22x–1.55x** on CPU with 10/10 identical receipt outputs, swapping *only* the CNN encoder in a hybrid `ORT-CNN + PyTorch-Seq2Seq` CPU loop slows end-to-end latency (`0.88x`) due to autoregressive Seq2Seq decoding dominating runtime plus PyTorch/ORT OpenMP thread contention. Default inference therefore keeps PaddleOCR DBNet in ONNX Runtime (`RapidOCR`) and VietOCR in PyTorch (`vietocr_onnx` remains selectable via API/UI for benchmarking).

![ONNX CPU Benchmark](results/onnx_benchmark.png)

### 3. Error Analysis Log
See [`docs/error_analysis.md`](docs/error_analysis.md) for quantitative breakdown across `clean` (n=128), `rotated` (n=22), `blur` (n=4), `glare` (n=1), and `low_quality` (n=45) held-out MC-OCR receipts.

---

## Project Structure

```text
.
├── .github/workflows/ci.yml     # GitHub Actions CI (pytest on push/PR)
├── app/
│   ├── api.py                   # FastAPI service (/health, /extract)
│   └── streamlit_app.py         # Interactive Streamlit demo UI
├── src/
│   ├── config.py                # Constants, MC-OCR paths, set_seed()
│   ├── schemas.py               # Pydantic v2 response models
│   ├── preprocess.py            # OpenCV resize, perspective, deskew, CLAHE
│   ├── ocr.py                   # PaddleOCR DBNet ONNX + VietOCR (PyTorch & ONNX CNN)
│   ├── kie.py                   # 2D layout/rule Vietnamese KIE & raw baseline
│   ├── pipeline.py              # End-to-end InvoiceOCRPipeline
│   └── metrics.py               # CER, Exact Match, Token F1, MC-OCR CSV loader
├── scripts/
│   ├── download_mcocr.py        # Download MC-OCR CSV + 1,155 real receipts from Kaggle
│   ├── onnx_export_bench.py     # Export VietOCR CNN to ONNX + component & E2E CPU benchmark
│   └── evaluate.py              # Held-out preprocessing ablations + error analysis
├── tests/
│   ├── test_pipeline.py         # Preprocessing, KIE, Pydantic, metrics & ONNX wrapper tests
│   └── test_api.py              # FastAPI /health & /extract tests on real MC-OCR receipt
├── docs/error_analysis.md       # Public error log on 200 held-out MC-OCR receipts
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

# 3. Run ONNX export/benchmark & 200-receipt held-out evaluation
python -m scripts.onnx_export_bench
python -m scripts.evaluate --split test --limit 200   # --limit 0 for all 800 held-out test receipts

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
