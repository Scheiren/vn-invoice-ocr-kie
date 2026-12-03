import os
import time
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import yaml

from src.config import (
    MCOCR_CSV,
    MCOCR_IMG_DIR,
    ONNX_DIR,
    REC_IMG_SIZE,
    RESULTS_DIR,
    SEED,
    VIETOCR_CFG_PATH,
    VIETOCR_ONNX_PATH,
    set_seed,
)
from src.metrics import load_mcocr_csv
from src.ocr import VietOCRCNNExport
from src.pipeline import InvoiceOCRPipeline

OPSET_VERSION = 17
WARMUP_RUNS = 5
BENCH_RUNS = 30
E2E_RECEIPTS = 10


def load_vietocr_cnn():
    """Load real pretrained VietOCR (vgg_seq2seq) CNN feature extractor on CPU."""
    from vietocr.tool.config import Cfg
    from vietocr.tool.predictor import Predictor

    if os.path.exists(VIETOCR_CFG_PATH):
        with open(VIETOCR_CFG_PATH, encoding='utf-8') as f:
            cfg = Cfg(yaml.safe_load(f))
    else:
        cfg = Cfg.load_config_from_name('vgg_seq2seq')
        cfg['cnn']['pretrained'] = False

    cfg['device'] = 'cpu'
    vgg = Predictor(cfg).model.cnn.model.cpu().eval()
    export_mod = VietOCRCNNExport(vgg).eval()
    # Verify wrapper matches unmodified VietOCR Vgg.forward before exporting
    check_x = torch.randn(1, 3, REC_IMG_SIZE[0], REC_IMG_SIZE[1])
    with torch.no_grad():
        assert float((vgg(check_x) - export_mod(check_x)).abs().max()) < 1e-6
    return export_mod


def export_and_verify(model, dummy_input, onnx_path):
    """Export VietOCR VGG19 CNN to ONNX and verify max output diff against ONNX Runtime CPU."""
    model = model.cpu().eval()
    dummy_input = dummy_input.cpu()

    with torch.no_grad():
        pt_out = model(dummy_input).numpy()

    export_kwargs = dict(
        export_params=True,
        opset_version=OPSET_VERSION,
        do_constant_folding=True,
        input_names=['crops'],
        output_names=['features'],
        dynamic_axes={'crops': {0: 'batch', 3: 'w'}, 'features': {0: 'seq', 1: 'batch'}},
    )
    try:
        torch.onnx.export(model, dummy_input, onnx_path, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy_input, onnx_path, **export_kwargs)

    onnx.checker.check_model(onnx.load(onnx_path))

    sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    ort_out = sess.run(None, {'crops': dummy_input.numpy()})[0]

    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"[ONNX OK] {os.path.basename(onnx_path)} | {size_mb:.2f} MB | max_abs_diff={max_diff:.2e}", flush=True)
    assert max_diff < 1e-3, f"ONNX parity failed: {max_diff}"


def measure_latency_ms(fn, warmup=WARMUP_RUNS, runs=BENCH_RUNS):
    for _ in range(warmup):
        fn()

    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times)
    return round(float(arr.mean()), 2), round(float(np.percentile(arr, 95)), 2)


def benchmark_component(name, pt_model, onnx_path, sample_tensor):
    pt_model = pt_model.cpu().eval()
    sample_np = sample_tensor.numpy()

    with torch.no_grad():
        pt_mean, pt_p95 = measure_latency_ms(lambda: pt_model(sample_tensor))

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=['CPUExecutionProvider'])
    input_name = sess.get_inputs()[0].name
    ort_mean, ort_p95 = measure_latency_ms(lambda: sess.run(None, {input_name: sample_np}))

    speedup = round(pt_mean / max(0.01, ort_mean), 2)
    print(f"{name:30s} | PyTorch CPU: {pt_mean:7.2f} ms | ONNX CPU: {ort_mean:7.2f} ms | Speedup: {speedup:.2f}x", flush=True)
    return {
        'benchmark': name,
        'pytorch_mean_ms': pt_mean,
        'pytorch_p95_ms': pt_p95,
        'onnx_mean_ms': ort_mean,
        'onnx_p95_ms': ort_p95,
        'speedup_x': speedup,
    }


def benchmark_end_to_end_cpu(num_receipts=E2E_RECEIPTS):
    """Benchmark live InvoiceOCRPipeline on CPU: PyTorch VietOCR vs ONNX VietOCR CNN on real MC-OCR receipts."""
    records = load_mcocr_csv(MCOCR_CSV, MCOCR_IMG_DIR)[:num_receipts]
    images = [cv2.imread(os.path.join(MCOCR_IMG_DIR, r['img_id'])) for r in records]
    images = [img for img in images if img is not None]

    pipe_pt = InvoiceOCRPipeline(det_backend='paddle', rec_backend='vietocr', device='cpu')
    pipe_onnx = InvoiceOCRPipeline(det_backend='paddle', rec_backend='vietocr_onnx', device='cpu')
    assert pipe_onnx.recognizer.backend == 'vietocr_onnx', "ONNX VietOCR CNN was not loaded into pipeline"

    # Warmup 1 receipt
    pipe_pt.run(images[0])
    pipe_onnx.run(images[0])

    pt_times, onnx_times = [], []
    exact_matches = 0
    for img in images:
        res_pt = pipe_pt.run(img)
        res_onnx = pipe_onnx.run(img)
        pt_times.append(res_pt.latency_ms)
        onnx_times.append(res_onnx.latency_ms)
        if res_pt.fields.model_dump() == res_onnx.fields.model_dump():
            exact_matches += 1

    pt_arr, onnx_arr = np.array(pt_times), np.array(onnx_times)
    pt_mean, pt_p95 = round(float(pt_arr.mean()), 2), round(float(np.percentile(pt_arr, 95)), 2)
    ort_mean, ort_p95 = round(float(onnx_arr.mean()), 2), round(float(np.percentile(onnx_arr, 95)), 2)
    speedup = round(pt_mean / max(0.01, ort_mean), 2)

    name = f'End-to-End CPU ({len(images)} MC-OCR)'
    print(
        f"{name:30s} | PyTorch CPU: {pt_mean:7.2f} ms | ONNX CPU: {ort_mean:7.2f} ms | "
        f"Speedup: {speedup:.2f}x | Output match: {exact_matches}/{len(images)}",
        flush=True,
    )
    return {
        'benchmark': name,
        'pytorch_mean_ms': pt_mean,
        'pytorch_p95_ms': pt_p95,
        'onnx_mean_ms': ort_mean,
        'onnx_p95_ms': ort_p95,
        'speedup_x': speedup,
    }


def plot_benchmark_chart(df, save_path):
    labels = df['benchmark'].tolist()
    x = np.arange(len(labels))

    plt.figure(figsize=(13, 5))

    plt.subplot(1, 2, 1)
    plt.bar(x - 0.17, df['pytorch_mean_ms'], width=0.34, label='PyTorch CPU', color='#3b82f6')
    plt.bar(x + 0.17, df['onnx_mean_ms'], width=0.34, label='ONNX Runtime CPU', color='#10b981')
    plt.xticks(x, labels, rotation=15, ha='right')
    plt.ylabel('Mean Latency (ms)')
    plt.title('CPU Latency: PyTorch vs ONNX Runtime')
    plt.legend()
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)

    plt.subplot(1, 2, 2)
    bars = plt.bar(labels, df['speedup_x'], color='#f59e0b', width=0.5)
    plt.axhline(y=1.0, color='gray', linestyle='--')
    for bar, val in zip(bars, df['speedup_x']):
        plt.text(bar.get_x() + bar.get_width() / 2, val + 0.04, f"{val:.2f}x", ha='center', fontweight='bold')
    plt.xticks(rotation=15, ha='right')
    plt.ylabel('Speedup (x)')
    plt.title('ONNX Runtime CPU Speedup')
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    set_seed(SEED)
    os.makedirs(ONNX_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. Export real pretrained VietOCR VGG19 CNN encoder & verify numerical parity
    vietocr_cnn = load_vietocr_cnn()
    rec_dummy_b1 = torch.randn(1, 3, REC_IMG_SIZE[0], REC_IMG_SIZE[1])
    export_and_verify(vietocr_cnn, rec_dummy_b1, VIETOCR_ONNX_PATH)

    # 2. Benchmark component-level & live end-to-end CPU pipeline
    rows = [
        benchmark_component('VietOCR VGG CNN (32x256, B=1)', vietocr_cnn, VIETOCR_ONNX_PATH, rec_dummy_b1),
        benchmark_component('VietOCR VGG CNN (32x256, B=8)', vietocr_cnn, VIETOCR_ONNX_PATH, torch.randn(8, 3, REC_IMG_SIZE[0], REC_IMG_SIZE[1])),
    ]
    if os.path.exists(MCOCR_CSV) and os.path.isdir(MCOCR_IMG_DIR):
        rows.append(benchmark_end_to_end_cpu(num_receipts=E2E_RECEIPTS))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, 'onnx_benchmark.csv'), index=False)
    plot_benchmark_chart(df, os.path.join(RESULTS_DIR, 'onnx_benchmark.png'))


if __name__ == '__main__':
    main()
