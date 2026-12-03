import os
import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from src.config import VIETOCR_ONNX_PATH
from src.pipeline import InvoiceOCRPipeline
from src.schemas import ExtractResponse, HealthResponse

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_CONTENT_TYPES = {'image/jpeg', 'image/jpg', 'image/png', 'image/webp', 'application/octet-stream'}

app = FastAPI(
    title="Vietnamese Invoice OCR & KIE API",
    description="End-to-end Vietnamese receipt OCR & 4-field Key Information Extraction service.",
    version="1.0.0",
)

_pipeline = None


def get_pipeline() -> InvoiceOCRPipeline:
    global _pipeline
    if _pipeline is None:
        det_backend = os.getenv('DET_BACKEND', 'auto')
        rec_backend = os.getenv('REC_BACKEND', 'auto')
        _pipeline = InvoiceOCRPipeline(det_backend=det_backend, rec_backend=rec_backend)
    return _pipeline


@app.get("/health", response_model=HealthResponse)
async def health():
    pipe = get_pipeline()
    onnx_ready = os.path.exists(VIETOCR_ONNX_PATH)
    return HealthResponse(
        status="ok",
        backend=pipe.backend_label,
        device=pipe.device,
        detector=pipe.detector.backend,
        recognizer=pipe.recognizer.backend,
        onnx_ready=onnx_ready,
    )


@app.post("/extract", response_model=ExtractResponse)
def extract_invoice(
    file: UploadFile = File(...),
    use_preprocess: bool = Query(True, description="Enable OpenCV preprocessing pipeline"),
    use_perspective: bool = Query(False, description="Enable 4-point perspective correction (opt-in)"),
    use_deskew: bool = Query(True, description="Enable skew angle correction"),
    use_clahe: bool = Query(True, description="Enable CLAHE glare/contrast normalization"),
    layout_kie: bool = Query(True, description="Use KIE (False = raw-OCR baseline)"),
    kie_mode: str = Query("auto", description="KIE mode: auto (neural if trained), neural, rule, or raw"),
):
    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: {file.content_type}. Upload JPEG, PNG, or WEBP.",
        )

    raw_bytes = file.file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB limit.")

    np_buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image bytes.")

    pipe = get_pipeline()
    chosen_kie = None if kie_mode == "auto" else kie_mode
    return pipe.run(
        img_bgr,
        use_preprocess=use_preprocess,
        use_perspective=use_perspective,
        use_deskew=use_deskew,
        use_clahe=use_clahe,
        layout_kie=layout_kie,
        kie_mode=chosen_kie,
    )
