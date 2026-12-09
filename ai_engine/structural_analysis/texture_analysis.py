"""Phase 4 — Surrounding Texture & Pattern Analysis.

Analyzes the intact boundary neighborhood surrounding a damage mask using
local gradient statistics, dominant edge orientation histograms, intensity/color
spread, and spatial pattern autocorrelation.

Explicitly does NOT claim semantic scene understanding (identifying objects or
semantic scene categories requires a trained vision model).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import cv2
import numpy as np


@dataclass
class TextureAnalysisResult:
    surrounding_pixel_count: int
    texture_complexity: str  # "smooth" | "moderate" | "highly_textured"
    laplacian_variance: float
    local_contrast_std: float
    dominant_orientation_deg: float
    orientation_anisotropy: float
    orientation_histogram: Dict[str, float]
    mean_rgb: List[int]
    pattern_regularity_score: float
    is_semantic_scene_understanding: bool
    analysis_disclaimer: str

    def to_dict(self) -> dict:
        return {
            "surrounding_pixel_count": int(self.surrounding_pixel_count),
            "texture_complexity": self.texture_complexity,
            "laplacian_variance": round(float(self.laplacian_variance), 2),
            "local_contrast_std": round(float(self.local_contrast_std), 2),
            "dominant_orientation_deg": round(float(self.dominant_orientation_deg), 1),
            "orientation_anisotropy": round(float(self.orientation_anisotropy), 4),
            "orientation_histogram": self.orientation_histogram,
            "mean_rgb": self.mean_rgb,
            "pattern_regularity_score": round(float(self.pattern_regularity_score), 4),
            "is_semantic_scene_understanding": self.is_semantic_scene_understanding,
            "analysis_disclaimer": self.analysis_disclaimer,
        }


class SurroundingTextureAnalyzer:
    """Computes geometric texture, orientation, and color statistics around a mask."""

    def analyze(self, image_bgr: np.ndarray, mask: np.ndarray, ring_radius_px: int = 24) -> TextureAnalysisResult:
        if image_bgr is None or image_bgr.ndim < 2:
            raise ValueError("Invalid input image")

        h, w = image_bgr.shape[:2]
        binary_mask = ((mask > 127).astype(np.uint8)) * 255
        if binary_mask.shape != (h, w):
            binary_mask = cv2.resize(binary_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            binary_mask = ((binary_mask > 127).astype(np.uint8)) * 255

        k_size = max(5, (int(ring_radius_px) * 2) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        ring = cv2.subtract(cv2.dilate(binary_mask, kernel, iterations=1), binary_mask) > 0

        # Fall back to all intact pixels if mask is empty or fills nearly everything
        if int(np.count_nonzero(ring)) < 32:
            ring = binary_mask == 0
        if not np.any(ring):
            ring = np.ones((h, w), dtype=bool)

        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr.copy()
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB) if image_bgr.ndim == 3 else cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2RGB)

        # 1. Laplacian variance & local intensity std in surrounding ring
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        lap_var = float(np.var(lap[ring]))
        local_std = float(np.std(gray[ring]))

        if lap_var < 60.0:
            complexity = "smooth"
        elif lap_var < 350.0:
            complexity = "moderate"
        else:
            complexity = "highly_textured"

        # 2. 8-bin Sobel gradient orientation histogram (0..180 deg)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)[ring]
        ang = (np.degrees(np.arctan2(gy, gx)) % 180.0)[ring]

        bin_edges = np.linspace(0.0, 180.0, 9)
        hist, _ = np.histogram(ang, bins=bin_edges, weights=mag)
        hist_sum = float(np.sum(hist)) or 1.0
        norm_hist = hist / hist_sum
        bin_labels = ["0-22", "22-45", "45-67", "67-90", "90-112", "112-135", "135-157", "157-180"]
        hist_dict = {lbl: round(float(val), 4) for lbl, val in zip(bin_labels, norm_hist)}

        dom_idx = int(np.argmax(norm_hist))
        dominant_deg = float((bin_edges[dom_idx] + bin_edges[dom_idx + 1]) * 0.5)
        anisotropy = float(np.max(norm_hist) - np.min(norm_hist))

        # 3. Mean RGB color of surrounding region
        mean_rgb_arr = np.mean(rgb[ring], axis=0)
        mean_rgb = [int(round(float(c))) for c in mean_rgb_arr]

        # 4. Spatial pattern regularity via normalized shifted patch correlation
        ys, xs = np.where(ring)
        regularity = 0.0
        if len(ys) > 0:
            y0, y1 = max(0, int(ys.min())), min(h, int(ys.max()) + 1)
            x0, x1 = max(0, int(xs.min())), min(w, int(xs.max()) + 1)
            crop = gray[y0:y1, x0:x1].astype(np.float32)
            if crop.shape[0] >= 24 and crop.shape[1] >= 24:
                crop_centered = crop - float(np.mean(crop))
                denom = float(np.sum(crop_centered * crop_centered))
                if denom > 1e-6:
                    shift = 8
                    corr_h = float(np.sum(crop_centered[:, :-shift] * crop_centered[:, shift:])) / denom
                    corr_v = float(np.sum(crop_centered[:-shift, :] * crop_centered[shift:, :])) / denom
                    regularity = float(np.clip(max(corr_h, corr_v), 0.0, 1.0))

        return TextureAnalysisResult(
            surrounding_pixel_count=int(np.count_nonzero(ring)),
            texture_complexity=complexity,
            laplacian_variance=lap_var,
            local_contrast_std=local_std,
            dominant_orientation_deg=dominant_deg,
            orientation_anisotropy=anisotropy,
            orientation_histogram=hist_dict,
            mean_rgb=mean_rgb,
            pattern_regularity_score=regularity,
            is_semantic_scene_understanding=False,
            analysis_disclaimer=(
                "Geometric edge, orientation, and local texture summary only — NOT semantic scene understanding "
                "(object/scene recognition requires a vision-language or semantic segmentation model)."
            ),
        )
