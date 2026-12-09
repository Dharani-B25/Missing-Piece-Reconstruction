"""Pydantic v2 schemas for Phase 4 (Task 1) Structural Analysis — Edge Detection."""
from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class EdgeDetectRequest(BaseModel):
    image_id: str
    min_threshold: float = Field(default=50.0, ge=0.0, le=500.0)
    max_threshold: float = Field(default=150.0, ge=1.0, le=500.0)
    blur_kernel_size: int = Field(default=5, ge=3, le=31)

    @model_validator(mode="after")
    def validate_thresholds_and_kernel(self) -> "EdgeDetectRequest":
        if self.min_threshold >= self.max_threshold:
            raise ValueError("min_threshold must be strictly less than max_threshold")
        if self.blur_kernel_size % 2 == 0:
            raise ValueError("blur_kernel_size must be an odd integer")
        return self


class EdgeDetectResponse(BaseModel):
    edge_id: str
    image_id: str
    edge_filename: str
    edge_url: str
    original_preview_url: str
    width: int
    height: int
    min_threshold: float
    max_threshold: float
    blur_kernel_size: int
    edge_pixel_count: int
    edge_density_percent: float
    processing_ms: float
    edge_base64: str
    created_at: str
