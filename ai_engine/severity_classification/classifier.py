"""Phase 3 Damage Severity Classification module.

Classifies damaged images into:
  - Minor damage
  - Moderate damage
  - Severe damage

Implements a transparent, rule-and-geometry-weighted classical classifier
(`HeuristicSeverityClassifier`) and defines `BaseSeverityClassifier` so a
future trained CNN/ViT severity model can plug in cleanly.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional

import numpy as np

from ai_engine.damage_detection.base import DamageRegion, DamageType
from ai_engine.mask_generation.generator import MaskGenerator


class SeverityLevel(str, Enum):
    MINOR = "Minor damage"
    MODERATE = "Moderate damage"
    SEVERE = "Severe damage"


TYPE_SEVERITY_WEIGHTS: Dict[str, float] = {
    DamageType.SCRATCH.value: 0.75,
    DamageType.CORRUPTION_ARTIFACT.value: 1.05,
    DamageType.TEAR.value: 1.25,
    DamageType.HOLE.value: 1.40,
    DamageType.MISSING_SECTION.value: 1.65,
}


@dataclass
class SeverityReport:
    severity_label: SeverityLevel
    severity_score: float  # Normalized [0..1]
    coverage_percent: float
    largest_region_percent: float
    region_count: int
    dominant_damage_type: Optional[str]
    type_weighted_impact: float
    rationale: str
    classifier_method: str
    is_ai_model: bool

    def to_dict(self) -> dict:
        return {
            "severity_label": self.severity_label.value,
            "severity_score": round(float(self.severity_score), 4),
            "coverage_percent": round(float(self.coverage_percent), 3),
            "largest_region_percent": round(float(self.largest_region_percent), 3),
            "region_count": int(self.region_count),
            "dominant_damage_type": self.dominant_damage_type,
            "type_weighted_impact": round(float(self.type_weighted_impact), 4),
            "rationale": self.rationale,
            "classifier_method": self.classifier_method,
            "is_ai_model": self.is_ai_model,
        }


class BaseSeverityClassifier(ABC):
    """Abstract interface for both heuristic and learned severity classifiers."""

    @abstractmethod
    def classify(
        self,
        mask: np.ndarray,
        regions: Optional[List[DamageRegion]] = None,
    ) -> SeverityReport:
        """Classify overall image damage severity from mask and optional region types."""


class DamageSeverityClassifier(BaseSeverityClassifier):
    """Deterministic multi-factor severity classifier (non-DL heuristic)."""

    method_name = "weighted_coverage_geometry_heuristic_v1"

    def classify(
        self,
        mask: np.ndarray,
        regions: Optional[List[DamageRegion]] = None,
    ) -> SeverityReport:
        stats = MaskGenerator.compute_stats(mask)
        cov_pct = stats.coverage_percent
        largest_pct = stats.largest_component_ratio * 100.0
        comp_count = stats.component_count

        # Compute damage-type weighted impact if typed regions are available
        dominant_type: Optional[str] = None
        weighted_area_ratio = stats.coverage_ratio
        if regions:
            area_by_type: Dict[str, int] = {}
            weighted_sum = 0.0
            for r in regions:
                t = r.damage_type.value
                area_by_type[t] = area_by_type.get(t, 0) + r.area_px
                weighted_sum += r.area_ratio * TYPE_SEVERITY_WEIGHTS.get(t, 1.0)
            if area_by_type:
                dominant_type = max(area_by_type, key=area_by_type.get)
                weighted_area_ratio = weighted_sum

        # Normalized component terms:
        # - Area coverage saturates near 18%
        # - Largest contiguous missing patch saturates near 10%
        # - Fragmentation saturates near 25 distinct damaged components
        area_term = min(1.0, cov_pct / 18.0)
        largest_term = min(1.0, largest_pct / 10.0)
        frag_term = min(1.0, comp_count / 25.0)
        type_term = min(1.0, (weighted_area_ratio * 100.0) / 18.0)

        severity_score = float(
            np.clip(
                0.42 * area_term + 0.28 * largest_term + 0.12 * frag_term + 0.18 * type_term,
                0.0,
                1.0,
            )
        )

        # Classification thresholds
        has_large_missing = bool(
            regions
            and any(
                r.damage_type == DamageType.MISSING_SECTION and (r.area_ratio * 100.0) >= 6.0
                for r in regions
            )
        )

        if cov_pct >= 10.0 or largest_pct >= 6.5 or severity_score >= 0.56 or has_large_missing:
            label = SeverityLevel.SEVERE
            rationale = (
                f"Classified as Severe damage: {cov_pct:.2f}% total damaged area "
                f"(largest contiguous region {largest_pct:.2f}% across {comp_count} region(s))."
            )
        elif cov_pct >= 3.0 or largest_pct >= 2.5 or severity_score >= 0.28 or (comp_count >= 8 and cov_pct >= 1.5):
            label = SeverityLevel.MODERATE
            rationale = (
                f"Classified as Moderate damage: {cov_pct:.2f}% damaged area across "
                f"{comp_count} region(s) (largest region {largest_pct:.2f}%)."
            )
        else:
            label = SeverityLevel.MINOR
            if stats.damaged_pixels == 0:
                rationale = "No damaged pixels marked; classified as Minor damage (0.00% coverage)."
            else:
                rationale = (
                    f"Classified as Minor damage: localized defects covering {cov_pct:.2f}% "
                    f"of the image across {comp_count} region(s)."
                )

        return SeverityReport(
            severity_label=label,
            severity_score=severity_score,
            coverage_percent=cov_pct,
            largest_region_percent=largest_pct,
            region_count=comp_count,
            dominant_damage_type=dominant_type,
            type_weighted_impact=weighted_area_ratio,
            rationale=rationale,
            classifier_method=self.method_name,
            is_ai_model=False,
        )
