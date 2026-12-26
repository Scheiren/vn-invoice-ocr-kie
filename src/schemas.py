import re
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator


class OCRBox(BaseModel):
    bbox: List[List[float]] = Field(..., description="4-point polygon [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]")
    text: str
    confidence: float = Field(..., ge=0.0, le=1.0)


class FieldResult(BaseModel):
    value: Optional[str] = None
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    source_line: Optional[str] = None


class InvoiceFields(BaseModel):
    seller: FieldResult = Field(default_factory=FieldResult)
    address: FieldResult = Field(default_factory=FieldResult)
    timestamp: FieldResult = Field(default_factory=FieldResult)
    total: FieldResult = Field(default_factory=FieldResult)
    total_amount_vnd: Optional[int] = Field(
        None, description="Parsed integer VND amount from total field"
    )

    @field_validator('total_amount_vnd', mode='before')
    @classmethod
    def validate_total_amount(cls, v):
        if v is None or isinstance(v, int):
            return v
        digits = re.sub(r'[^\d]', '', str(v))
        return int(digits) if digits else None


class QualityMetrics(BaseModel):
    blur_score: float = Field(..., description="Laplacian variance (higher = sharper)")
    glare_ratio: float = Field(..., ge=0.0, le=1.0, description="Fraction of overexposed pixels")
    skew_angle_deg: float = Field(0.0, description="Estimated skew angle in degrees")
    perspective_corrected: bool = False
    rotation_corrected_deg: int = Field(0, description="Coarse 90/180/270 page rotation applied to make receipt upright")


class ExtractResponse(BaseModel):
    fields: InvoiceFields
    raw_lines: List[str] = Field(default_factory=list)
    ocr_boxes: List[OCRBox] = Field(default_factory=list)
    quality: QualityMetrics
    backend: str
    preprocess_used: bool
    latency_ms: float = Field(..., ge=0.0)


class HealthResponse(BaseModel):
    status: str = "ok"
    backend: str
    device: str
    detector: str
    recognizer: str
    onnx_ready: bool
