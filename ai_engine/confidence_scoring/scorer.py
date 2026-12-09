"""Phase 6 — Transparent Heuristic Plausibility & Boundary-Continuity Scoring.

NOTE: This scorer does NOT use a learned neural plausibility model. It computes
an explicit deterministic heuristic from mask coverage and boundary pixel/gradient
continuity and labels itself accordingly.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class HeuristicScoreResult:
    score: float
    boundary_continuity: float
    mask_area_fraction: float
    is_learned_confidence: bool
    score_method: str
    disclaimer: str

    def to_dict(self) -> dict:
        return {
            "score": round(float(self.score), 4),
            "boundary_continuity": round(float(self.boundary_continuity), 4),
            "mask_area_fraction": round(float(self.mask_area_fraction), 6),
            "is_learned_confidence": self.is_learned_confidence,
            "score_method": self.score_method,
            "disclaimer": self.disclaimer,
        }


class HeuristicPlausibilityScorer:
    """Computes an interpretable boundary-continuity & mask-area heuristic (not learned AI confidence)."""

    method_name = "boundary_continuity_and_area_heuristic_v1"

    def score(self, original_bgr: np.ndarray, restored_bgr: np.ndarray, mask: np.ndarray) -> HeuristicScoreResult:
        h, w = original_bgr.shape[:2]
        binary = ((mask > 127).astype(np.uint8)) * 255
        area_fraction = float(np.count_nonzero(binary)) / float(max(1, h * w))

        # Inspect 2px inner vs 2px outer border ring to evaluate color continuity across mask edge
        k3 = np.ones((3, 3), dtype=np.uint8)
        inner_ring = cv2.subtract(binary, cv2.erode(binary, k3, iterations=1)) > 0
        outer_ring = cv2.subtract(cv2.dilate(binary, k3, iterations=1), binary) > 0

        if np.any(inner_ring) and np.any(outer_ring):
            inner_mean = np.mean(restored_bgr[inner_ring].astype(np.float32), axis=0)
            outer_mean = np.mean(original_bgr[outer_ring].astype(np.float32), axis=0)
            mean_diff = float(np.linalg.norm(inner_mean - outer_mean)) / 441.67  # normalized [0..1]
            continuity = float(np.clip(1.0 - mean_diff * 2.5, 0.0, 1.0))
        else:
            continuity = 0.75

        area_score = float(np.clip(0.94 - area_fraction * 2.1, 0.18, 0.94))
        combined = float(np.clip(0.65 * area_score + 0.35 * continuity, 0.15, 0.95))

        return HeuristicScoreResult(
            score=combined,
            boundary_continuity=continuity,
            mask_area_fraction=area_fraction,
            is_learned_confidence=False,
            score_method=self.method_name,
            disclaimer=(
                "Heuristic score derived from mask area fraction and border color continuity. "
                "It is NOT a learned model confidence or perceptual quality guarantee."
            ),
        )
