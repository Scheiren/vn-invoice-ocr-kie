import logging
import os
import threading
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.config import VIETOCR_ONNX_PATH
from src.pipeline import InvoiceOCRPipeline
from src.preprocess import decode_image_bytes
from src.schemas import ExtractResponse, HealthResponse

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_CONTENT_TYPES = {
    'image/jpeg',
    'image/jpg',
    'image/png',
    'image/webp',
    'application/octet-stream',
}

app = FastAPI(
    title="Vietnamese Invoice OCR & KIE API",
    description="End-to-end Vietnamese receipt OCR & 4-field Key Information Extraction service.",
    version="1.1.0",
)

_cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=("*" not in _cors_origins),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_pipeline = None
_pipeline_lock = threading.Lock()


def get_pipeline() -> InvoiceOCRPipeline:
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                det_backend = os.getenv('DET_BACKEND', 'auto')
                rec_backend = os.getenv('REC_BACKEND', 'auto')
                kie_mode = os.getenv('KIE_MODE', 'auto')
                _pipeline = InvoiceOCRPipeline(
                    det_backend=det_backend,
                    rec_backend=rec_backend,
                    kie_mode=kie_mode,
                )
    return _pipeline


@app.get("/health", response_model=HealthResponse)
def health():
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
    kie_mode: Literal["auto", "neural", "rule", "raw"] = Query(
        "auto",
        description="KIE mode: auto (neural if trained), neural, rule, or raw",
    ),
):
    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: {file.content_type}. Upload JPEG, PNG, or WEBP.",
        )

    # Read at most MAX_UPLOAD_BYTES + 1 to prevent unbounded memory growth on oversized uploads
    raw_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB limit.")

    try:
        img_bgr = decode_image_bytes(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pipe = get_pipeline()
    chosen_kie = None if kie_mode == "auto" else kie_mode
    try:
        return pipe.run(
            img_bgr,
            use_preprocess=use_preprocess,
            use_perspective=use_perspective,
            use_deskew=use_deskew,
            use_clahe=use_clahe,
            layout_kie=layout_kie,
            kie_mode=chosen_kie,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("OCR extraction failed for uploaded file '%s'", file.filename)
        raise HTTPException(status_code=500, detail="Internal OCR processing error.") from exc
