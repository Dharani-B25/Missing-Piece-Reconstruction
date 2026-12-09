"""Domain entity dataclasses corresponding to SQLite tables."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class UploadedImageEntity:
    id: str
    filename: str
    original_name: str
    width: int
    height: int
    channels: int
    has_alpha: bool
    format: str
    file_size_bytes: int
    created_at: str


@dataclass
class DamageDetectionEntity:
    id: str
    image_id: str
    detector_kind: str
    is_ai_model: bool
    sensitivity: float
    coverage_percent: float
    severity_label: str
    severity_score: float
    regions_json: str
    auto_mask_filename: str
    created_at: str


@dataclass
class SavedMaskEntity:
    id: str
    image_id: str
    detection_id: Optional[str]
    mask_filename: str
    overlay_filename: str
    source_mode: str
    damaged_pixels: int
    coverage_percent: float
    severity_label: str
    severity_score: float
    notes: str
    created_at: str
