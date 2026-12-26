import json
import mimetypes
import os
import sys
import cv2
import pandas as pd
import requests
import streamlit as st

# Ensure project root is importable when running `streamlit run app/streamlit_app.py`
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.config import MCOCR_IMG_DIR
from src.pipeline import InvoiceOCRPipeline, draw_ocr_overlay
from src.preprocess import decode_image_bytes, preprocess_image
from src.schemas import ExtractResponse

SAMPLES_IMG_DIR = MCOCR_IMG_DIR
API_URL = os.getenv('API_URL', '').rstrip('/')

st.set_page_config(page_title="Vietnamese Invoice OCR & KIE", layout="wide")
st.title("Vietnamese Invoice OCR & Key Information Extraction")
st.caption(
    "OpenCV Preprocess -> PaddleOCR/ONNX Detection -> VietOCR Recognition -> "
    "PyTorch Char-CNN + 2D Layout BiGRU KIE -> Pydantic JSON"
)


@st.cache_resource
def load_local_pipeline(det_backend, rec_backend):
    return InvoiceOCRPipeline(det_backend=det_backend, rec_backend=rec_backend)


# 1. Sidebar controls
st.sidebar.header("Pipeline Settings")
use_api = st.sidebar.checkbox("Call FastAPI Service", value=bool(API_URL), disabled=not bool(API_URL))
det_backend = st.sidebar.selectbox(
    "Detector Backend",
    ['auto', 'paddle', 'opencv'],
    index=0,
    disabled=use_api,
    help="Configured on the server when calling FastAPI.",
)
rec_backend = st.sidebar.selectbox(
    "Recognizer Backend",
    ['auto', 'vietocr', 'vietocr_onnx'],
    index=0,
    disabled=use_api,
    help="Configured on the server when calling FastAPI.",
)
kie_mode = st.sidebar.selectbox("KIE Mode", ['auto', 'neural', 'rule', 'raw'], index=0)

st.sidebar.subheader("OpenCV Preprocessing")
use_preprocess = st.sidebar.checkbox("Enable Preprocessing", value=True)
use_perspective = st.sidebar.checkbox("Perspective Correction (opt-in)", value=False, disabled=not use_preprocess)
use_deskew = st.sidebar.checkbox("Deskew Rotation", value=True, disabled=not use_preprocess)
use_clahe = st.sidebar.checkbox("CLAHE Glare/Contrast", value=True, disabled=not use_preprocess)
layout_kie = kie_mode != 'raw'

# 2. Image input (upload or real Kaggle MC-OCR receipt)
sample_files = sorted(os.listdir(SAMPLES_IMG_DIR))[:30] if os.path.isdir(SAMPLES_IMG_DIR) else []
uploaded = st.file_uploader("Upload a Vietnamese receipt image (JPG/PNG/WEBP)", type=['jpg', 'jpeg', 'png', 'webp'])
selected_sample = st.selectbox("Or choose a real MC-OCR 2021 receipt", ['-- None --'] + sample_files)

img_bytes = None
filename = "receipt.jpg"
if uploaded is not None:
    img_bytes = uploaded.getvalue()
    filename = uploaded.name
elif selected_sample != '-- None --':
    sample_path = os.path.join(SAMPLES_IMG_DIR, selected_sample)
    with open(sample_path, 'rb') as f:
        img_bytes = f.read()
    filename = selected_sample

if img_bytes is None:
    st.info("Upload an invoice image or select a sample receipt above to run extraction.")
    st.stop()

try:
    img_bgr = decode_image_bytes(img_bytes)
except ValueError as exc:
    st.error(f"Failed to decode image: {exc}")
    st.stop()

# 3. Run extraction
with st.spinner("Running OCR & KIE pipeline..."):
    if use_api and API_URL:
        params = dict(
            use_preprocess=use_preprocess,
            use_perspective=use_perspective,
            use_deskew=use_deskew,
            use_clahe=use_clahe,
            layout_kie=layout_kie,
            kie_mode=kie_mode,
        )
        mime_type = mimetypes.guess_type(filename)[0] or 'application/octet-stream'
        try:
            resp = requests.post(
                f"{API_URL}/extract",
                files={'file': (filename, img_bytes, mime_type)},
                params=params,
                timeout=60,
            )
            if not resp.ok:
                detail = resp.text
                try:
                    detail = resp.json().get("detail", detail)
                except ValueError:
                    pass
                st.error(f"API error (HTTP {resp.status_code}): {detail}")
                st.stop()
            result = ExtractResponse(**resp.json())
        except requests.RequestException as exc:
            st.error(f"Could not reach FastAPI service at {API_URL}: {exc}")
            st.stop()
    else:
        pipe = load_local_pipeline(det_backend, rec_backend)
        result = pipe.run(
            img_bgr,
            use_preprocess=use_preprocess,
            use_perspective=use_perspective,
            use_deskew=use_deskew,
            use_clahe=use_clahe,
            layout_kie=layout_kie,
            kie_mode=None if kie_mode == 'auto' else kie_mode,
        )

# 4. Display extracted 4 MC-OCR fields
f = result.fields
c1, c2, c3, c4 = st.columns(4)
c1.metric("Seller", f.seller.value or "N/A", f"conf {f.seller.confidence:.2f}")
c2.metric("Address", f.address.value or "N/A", f"conf {f.address.confidence:.2f}")
c3.metric("Timestamp", f.timestamp.value or "N/A", f"conf {f.timestamp.confidence:.2f}")
c4.metric("Total", f.total.value or "N/A", f"VND: {f.total_amount_vnd:,}" if f.total_amount_vnd else "VND: N/A")

st.caption(
    f"Backend: `{result.backend}` | Latency: **{result.latency_ms:.1f} ms** | "
    f"Blur score: `{result.quality.blur_score}` | Glare ratio: `{result.quality.glare_ratio}` | "
    f"Skew: `{result.quality.skew_angle_deg}°` | Perspective warped: `{result.quality.perspective_corrected}`"
)

# 5. Visual comparison: Original vs Preprocessed + Confidence-Colored OCR Overlay
col_left, col_right = st.columns(2)
with col_left:
    st.subheader("Original Receipt")
    st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

with col_right:
    st.subheader("Preprocessed + Detected Text Boxes")
    st.caption("Box confidence: Green ≥ 85% | Amber 65–85% | Red < 65%")
    if use_preprocess:
        proc_img, _ = preprocess_image(
            img_bgr,
            use_perspective=use_perspective,
            use_deskew=use_deskew,
            use_clahe=use_clahe,
        )
        rot_deg = result.quality.rotation_corrected_deg
        if rot_deg == 90:
            proc_img = cv2.rotate(proc_img, cv2.ROTATE_90_CLOCKWISE)
        elif rot_deg == 180:
            proc_img = cv2.rotate(proc_img, cv2.ROTATE_180)
        elif rot_deg == 270:
            proc_img = cv2.rotate(proc_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        proc_img = img_bgr
    vis = draw_ocr_overlay(proc_img, result.ocr_boxes)
    st.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), use_container_width=True)

# 6. Reading-order OCR lines table + Structured JSON download
if result.ocr_boxes:
    with st.expander(f"Detected OCR Boxes ({len(result.ocr_boxes)} boxes)", expanded=False):
        df_boxes = pd.DataFrame(
            [{"#": i + 1, "text": b.text, "confidence": b.confidence} for i, b in enumerate(result.ocr_boxes)]
        )
        st.dataframe(df_boxes, use_container_width=True, hide_index=True)

with st.expander("Structured JSON Output (Pydantic Schema)", expanded=True):
    payload_json = json.dumps(result.model_dump(), ensure_ascii=False, indent=2)
    st.download_button(
        label="Download Extracted JSON",
        data=payload_json.encode("utf-8"),
        file_name=f"{os.path.splitext(filename)[0]}_extracted.json",
        mime="application/json",
    )
    st.json(result.model_dump())
