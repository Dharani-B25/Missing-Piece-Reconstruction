"""Pydantic v2 request and response schemas for Phase 3 Damage Region Identification."""
from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class BoundingBoxSchema(BaseModel):
    x: int
    y: int
    width: int
    height: int


class DamageRegionSchema(BaseModel):
    region_id: str
    damage_type: str
    bbox: BoundingBoxSchema
    area_px: int
    area_ratio: float
    confidence: float
    detector_kind: str
    description: str = ""


class TypeBreakdownSchema(BaseModel):
    region_count: int
    area_px: int
    coverage_percent: float


class MaskBBoxSchema(BaseModel):
    x: int
    y: int
    width: int
    height: int
    area_px: int


class MaskStatsSchema(BaseModel):
    width: int
    height: int
    total_pixels: int
    damaged_pixels: int
    coverage_ratio: float
    coverage_percent: float
    component_count: int
    largest_component_px: int
    largest_component_ratio: float
    bboxes: List[MaskBBoxSchema] = Field(default_factory=list)


class SeverityReportSchema(BaseModel):
    severity_label: Literal["Minor damage", "Moderate damage", "Severe damage"]
    severity_score: float
    coverage_percent: float
    largest_region_percent: float
    region_count: int
    dominant_damage_type: Optional[str] = None
    type_weighted_impact: float
    rationale: str
    classifier_method: str
    is_ai_model: bool


class ImageUploadResponse(BaseModel):
    image_id: str
    filename: str
    original_name: str
    width: int
    height: int
    channels: int
    has_alpha: bool
    format: str
    file_size_bytes: int
    preview_url: str
    created_at: str


class SampleImageSchema(BaseModel):
    name: str
    title: str
    description: str
    expected_damage_types: List[str]
    preview_url: str


class DamageDetectRequest(BaseModel):
    image_id: str
    sensitivity: float = Field(default=0.55, ge=0.1, le=1.0)
    mode: Literal["auto", "classical", "deep_learning"] = "auto"
    include_types: Optional[List[str]] = None
    dilation_px: int = Field(default=2, ge=0, le=20)


class DamageDetectResponse(BaseModel):
    detection_id: str
    image_id: str
    detector_kind: str
    is_ai_model: bool
    algorithm_summary: str
    heuristics_disclaimer: str
    processing_ms: float
    alpha_missing_detected: bool
    regions: List[DamageRegionSchema]
    breakdown_by_type: Dict[str, TypeBreakdownSchema]
    mask_stats: MaskStatsSchema
    mask_base64: str
    overlay_base64: str
    severity: SeverityReportSchema


class MaskGenerateRequest(BaseModel):
    image_id: str
    detection_id: Optional[str] = None
    include_types: Optional[List[str]] = None
    add_strokes: Optional[List[List[List[float]]]] = None
    add_widths: Optional[List[float]] = None
    erase_strokes: Optional[List[List[List[float]]]] = None
    erase_widths: Optional[List[float]] = None
    canvas_mask_base64: Optional[str] = None
    operation: Literal["replace", "union", "subtract", "intersect"] = "replace"
    dilation_px: int = Field(default=0, ge=0, le=20)
    close_kernel_px: int = Field(default=3, ge=0, le=15)


class MaskGenerateResponse(BaseModel):
    image_id: str
    mask_base64: str
    overlay_base64: str
    mask_stats: MaskStatsSchema
    severity: SeverityReportSchema


class SeverityClassifyRequest(BaseModel):
    image_id: str
    mask_base64: str
    detection_id: Optional[str] = None


class SaveMaskRequest(BaseModel):
    image_id: str
    mask_base64: str
    source_mode: Literal["auto", "manual", "hybrid"] = "hybrid"
    detection_id: Optional[str] = None
    notes: str = ""


class SavedMaskResponse(BaseModel):
    mask_id: str
    image_id: str
    detection_id: Optional[str] = None
    mask_filename: str
    overlay_filename: str
    mask_url: str
    overlay_url: str
    source_mode: str
    mask_stats: MaskStatsSchema
    severity: SeverityReportSchema
    notes: str
    created_at: str
