# Vietnamese Invoice OCR & Key Information Extraction (KIE)

[![CI](https://github.com/Scheiren/vn-invoice-ocr-kie/actions/workflows/ci.yml/badge.svg)](https://github.com/Scheiren/vn-invoice-ocr-kie/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU-005ced)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688)
![License](https://img.shields.io/badge/License-MIT-green)

End-to-end Vietnamese receipt OCR and structured Key Information Extraction pipeline built and evaluated on **all 947 valid 4-field receipts** of the real **Kaggle MC-OCR 2021** dataset (**447 train / 100 val / 400 strictly held-out test**). Combines **OpenCV preprocessing**, **automatic 0°/90°/180°/270° page orientation recovery**, **PaddleOCR DBNet (ONNX)** detection, **domain-fine-tuned VietOCR (`vgg_seq2seq`)** recognition, and a custom **box-level PyTorch Multi-Scale Char-CNN + 26D Spatial/Row-Context BiGRU + Multi-Head Self-Attention KIE classifier (`ReceiptLineKIEModel`)** trained on an RTX 3060 GPU (**87.13% Macro F1 / 72.37% Macro EM / 12.87% Macro CER** on the 400 held-out test receipts), served via **FastAPI, Pydantic, Streamlit, pytest + GitHub Actions CI, and Docker Compose**.

---

## Live Extraction Example (Real Kaggle MC-OCR 2021)

![Demo Extraction on Real MC-OCR Receipt](results/demo_extraction.png)

<details>
<summary>Validated Pydantic JSON output from <code>POST /extract</code> (<code>mcocr_public_145013tlipr.jpg</code>)</summary>

```json
{
  "fields": {
    "seller": { "value": "MINIMART ANAN", "confidence": 0.9812, "source_line": "MINIMART ANAN" },
    "address": { "value": "Chợ Sủi Phú Thị Gia Lâm", "confidence": 0.9765, "source_line": "Chợ Sủi Phú Thị Gia Lâm" },
    "timestamp": { "value": "10/08/2020 - 17:12", "confidence": 0.9608, "source_line": "Số GD: 000AC2212008001287 Ngày: 10/08/2020 - 17:12" },
    "total": { "value": "42,000", "confidence": 0.9663, "source_line": "Tổng tiền: 42,000" },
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
    C --> D["Domain-Fine-Tuned VietOCR\n(vgg_seq2seq on MC-OCR Train Crops)"]
    D --> E["Box-Level PyTorch Neural KIE\n(Multi-Scale Char-CNN + 26D Row-Context +\nBiGRU + Multi-Head Self-Attention)"]
    E --> F["Pydantic JSON\n(seller, address, timestamp, total)"]
    F --> G["FastAPI (/extract, /health)\n& Streamlit UI"]
```

---

## Benchmarks & Results (Real Kaggle MC-OCR 2021)

Dataset: [`domixi1989/vietnamese-receipts-mc-ocr-2021`](https://www.kaggle.com/datasets/domixi1989/vietnamese-receipts-mc-ocr-2021) — all **947 valid 4-field receipts** deterministically split at `SEED=42` into **447 train / 100 val / 400 strictly held-out test**.

### 1. Full 400-Receipt Held-Out Test Comparison: Raw vs Rule vs Trained PyTorch Neural KIE (`scripts/train_kie.py`)

Two-stage domain training strictly on the **447 train / 100 val** splits (zero test leakage) on **RTX 3060 GPU**:
1. **Domain-Fine-Tuned `VietOCR` (`scripts/finetune_vietocr.py` -> `weights/vietocr_mcocr.pth`, 42.7 MB FP16):** Fine-tuned `vgg_seq2seq` on 2,714 real MC-OCR train polygon crops (validated on 614 val crops), cutting **validation crop CER nearly 3x from `15.37% -> 5.30%`** (`Crop EM: 35.50% -> 64.66%`).
2. **Box-Level 846K-Parameter `ReceiptLineKIEModel` (`src/kie_model.py` -> `weights/kie_line_classifier.pth`):** Multi-scale Vietnamese Char 1D-CNN (`k=3 & k=5`) + 26D 2D-spatial/row-context/lexical projection + 2-layer Bidirectional GRU + Residual 4-Head Self-Attention supervised via 2D `anno_polygons` spatial overlap (98.6% alignment hit rate):

| Method (Full Held-Out Test, n = 400) | Macro F1 | Macro EM | Macro CER ↓ | Seller F1 | Address F1 | Timestamp F1 | Total F1 | Total CER ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw_ocr_baseline` (no preproc + naive regex) | 0.3255 | 0.1825 | 0.8656 | 0.0023 | 0.2048 | 0.6748 | 0.4200 | 0.4603 |
| `rule_kie_no_preproc` (no preproc + 2D layout/rules) | 0.7204 | 0.5913 | 0.3982 | 0.5566 | 0.6906 | 0.8443 | 0.7900 | 0.1416 |
| `rule_kie_preproc` (CLAHE + deskew + 90°/180°/270° orient + rules) | 0.7542 | 0.6156 | 0.3126 | 0.5812 | 0.7295 | **0.8787** | 0.8275 | 0.1250 |
| **`neural_kie_preproc` (Full Preproc + Fine-Tuned VietOCR + Box-BiGRU-SelfAttn)** | **0.8713** | **0.7237** | **0.1287** | **0.9064** | **0.8154** | 0.8785 | **0.8850** | **0.0838** |

- **Trained Box-Level Neural KIE vs Rule KIE (n = 400 held-out):** **+11.71 pts Macro F1** (`0.7542 -> 0.8713`), **+10.81 pts Macro EM** (`0.6156 -> 0.7237`), and **58.8% lower Macro CER** (`0.3126 -> 0.1287`), lifting **`Seller F1` by +32.52 pts** (`0.5812 -> 0.9064`, `Seller EM: 81.50%`), **`Address F1` by +8.59 pts** (`0.7295 -> 0.8154`), and **`Total F1/EM` to `88.50%`**.
- **Clean receipts (`n = 282`):** Reaches **`91.31% Macro F1`** (`78.46% Macro EM`, **`8.44% Macro CER`**), while crumpled/faded **`low_quality` receipts (`n = 87`)** reach **`76.19% Macro F1`** (up from `52.76%`).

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
│   ├── finetune_vietocr.py      # Domain-fine-tune VietOCR on 2,714 train polygon crops (GPU)
│   ├── build_ocr_cache.py       # Cache OCR outputs for all 947 receipts (447/100/400 split)
│   ├── train_kie.py             # Train box-level ReceiptLineKIEModel on GPU + eval 400 test receipts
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
