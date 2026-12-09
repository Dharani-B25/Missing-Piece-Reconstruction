"""Modular damage detection pipeline orchestrating CV heuristics & future DL models."""
from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import numpy as np

from .base import DetectionResult
from .classical_detector import ClassicalDamageDetector
from .dl_detector import DeepLearningDamageDetector

PipelineMode = Literal["auto", "classical", "deep_learning"]


class DamageDetectionPipeline:
    """Routes damage detection between DL segmentation (if available) and OpenCV heuristics."""

    def __init__(self, dl_model_path: Optional[str | Path] = None) -> None:
        self.classical = ClassicalDamageDetector()
        self.deep_learning = DeepLearningDamageDetector(model_path=dl_model_path)

    def status(self) -> dict:
        dl_ready = self.deep_learning.is_available()
        return {
            "active_default_engine": self.deep_learning.name if dl_ready else self.classical.name,
            "is_ai_model_loaded": dl_ready,
            "dl_weights_path": str(self.deep_learning.model_path),
            "classical_available": self.classical.is_available(),
        }

    def run(
        self,
        image_bgr: np.ndarray,
        alpha_channel: Optional[np.ndarray] = None,
        mode: PipelineMode = "auto",
        sensitivity: float = 0.5,
    ) -> DetectionResult:
        if mode == "deep_learning":
            if not self.deep_learning.is_available():
                raise RuntimeError(
                    f"Deep learning mode requested, but weights were not found at {self.deep_learning.model_path}. "
                    "Use mode='classical' or 'auto' for OpenCV heuristic detection."
                )
            return self.deep_learning.detect(image_bgr, alpha_channel=alpha_channel, sensitivity=sensitivity)

        if mode == "auto" and self.deep_learning.is_available():
            return self.deep_learning.detect(image_bgr, alpha_channel=alpha_channel, sensitivity=sensitivity)

        return self.classical.detect(image_bgr, alpha_channel=alpha_channel, sensitivity=sensitivity)
