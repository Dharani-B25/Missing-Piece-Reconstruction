"""Base abstractions and data models for Phase 3 damage detection.

Clearly separates classical OpenCV heuristic detectors from learned deep
learning segmentation models so callers and the UI never confuse the two.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np


class DamageType(str, Enum):
    SCRATCH = "scratch"
    TEAR = "tear"
    HOLE = "hole"
    MISSING_SECTION = "missing_section"
    CORRUPTION_ARTIFACT = "corruption_artifact"


class DetectorKind(str, Enum):
    CLASSICAL_CV_HEURISTIC = "classical_cv_heuristic"
    DEEP_LEARNING_MODEL = "deep_learning_model"
    HYBRID_ENSEMBLE = "hybrid_ensemble"


@dataclass
class DamageRegion:
    """Single connected damaged region discovered in an image."""

    region_id: str
    damage_type: DamageType
    bbox: Tuple[int, int, int, int]  # (x, y, width, height) in pixels
    area_px: int
    area_ratio: float
    confidence: float  # Heuristic score [0..1] for CV, or softmax prob for DL
    detector_kind: DetectorKind
    description: str = ""

    def to_dict(self) -> dict:
        x, y, w, h = self.bbox
        return {
            "region_id": self.region_id,
            "damage_type": self.damage_type.value,
            "bbox": {"x": int(x), "y": int(y), "width": int(w), "height": int(h)},
            "area_px": int(self.area_px),
            "area_ratio": round(float(self.area_ratio), 6),
            "confidence": round(float(self.confidence), 4),
            "detector_kind": self.detector_kind.value,
            "description": self.description,
        }


@dataclass
class DetectionResult:
    """Output of a damage detection pass."""

    combined_mask: np.ndarray  # uint8 (H, W), values in {0, 255}
    type_masks: Dict[str, np.ndarray]
    regions: List[DamageRegion]
    detector_kind: DetectorKind
    is_ai_model: bool
    algorithm_summary: str
    heuristics_disclaimer: str
    image_width: int
    image_height: int
    processing_ms: float
    alpha_missing_detected: bool = False
    extra_metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def total_damaged_pixels(self) -> int:
        return int(np.count_nonzero(self.combined_mask))

    @property
    def coverage_ratio(self) -> float:
        total = max(1, self.image_width * self.image_height)
        return float(self.total_damaged_pixels) / float(total)

    def breakdown_by_type(self) -> Dict[str, dict]:
        total = max(1, self.image_width * self.image_height)
        summary: Dict[str, dict] = {}
        for dtype in DamageType:
            mask = self.type_masks.get(dtype.value)
            px = int(np.count_nonzero(mask)) if mask is not None else 0
            count = sum(1 for r in self.regions if r.damage_type == dtype)
            summary[dtype.value] = {
                "region_count": count,
                "area_px": px,
                "coverage_percent": round((px / total) * 100.0, 3),
            }
        return summary


class BaseDamageDetector(ABC):
    """Pluggable interface implemented by both CV heuristics and DL models."""

    name: str = "base_detector"
    detector_kind: DetectorKind = DetectorKind.CLASSICAL_CV_HEURISTIC

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if all dependencies and weights for this detector exist."""

    @abstractmethod
    def detect(
        self,
        image_bgr: np.ndarray,
        alpha_channel: Optional[np.ndarray] = None,
        sensitivity: float = 0.5,
    ) -> DetectionResult:
        """Analyze an image and return a structured DetectionResult."""
