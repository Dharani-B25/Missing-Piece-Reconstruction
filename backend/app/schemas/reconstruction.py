"""Pydantic v2 schemas for Phase 5-9 Reconstruction, Interactive Review, Evaluation, and Export."""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ReconstructRequest(BaseModel):
    image_id: str
    mask_base64: str
    project_id: Optional[str] = None
    candidates: int = Field(default=3, ge=1, le=4)
    prompt: str = Field(default="", max_length=500)
    use_structural_guidance: bool = True
    min_canny: float = Field(default=50.0, ge=0.0, le=500.0)
    max_canny: float = Field(default=150.0, ge=1.0, le=500.0)
    blur_kernel_size: int = Field(default=5, ge=3, le=31)


class ReconstructionCandidateOut(BaseModel):
    id: str
    image_id: str
    project_id: Optional[str] = None
    method: str
    explanation: str
    parameters: Dict[str, Any]
    heuristic_score: float
    boundary_continuity: float
    is_learned_confidence: bool
    score_disclaimer: str
    is_generative_ai: bool
    is_preferred: bool
    parent_reconstruction_id: Optional[str] = None
    image_url: str
    mask_url: str
    created_at: str


class ReconstructResponse(BaseModel):
    image_id: str
    engine_mode: str
    candidates: List[ReconstructionCandidateOut]
    structural_summary: Dict[str, Any]
    structure_overlay_base64: str
    large_region_check: Dict[str, Any]


class BlendCandidatesRequest(BaseModel):
    image_id: str
    candidate_a_id: str
    candidate_b_id: str
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    region_mask_base64: Optional[str] = None


class TouchupSaveRequest(BaseModel):
    image_id: str
    base_reconstruction_id: str
    touched_image_base64: str
    notes: str = ""


class EvaluationResponse(BaseModel):
    reconstruction_id: str
    ground_truth_available: bool
    psnr_db: Optional[float] = None
    ssim: Optional[float] = None
    masked_psnr_db: Optional[float] = None
    mask_coverage_percent: float
    largest_region_percent: float
    is_large_missing_region: bool
    limitations_note: str
