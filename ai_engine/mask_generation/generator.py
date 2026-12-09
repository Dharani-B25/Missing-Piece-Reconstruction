"""Phase 3 Mask Generation & Refinement module.

Converts automatic detections and/or manual Fabric.js canvas edits into
standardized 8-bit binary masks (0 = intact, 255 = damaged) plus RGBA overlays
and quantitative mask geometry statistics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ai_engine.damage_detection.base import DetectionResult


@dataclass
class MaskStats:
    width: int
    height: int
    total_pixels: int
    damaged_pixels: int
    coverage_ratio: float
    coverage_percent: float
    component_count: int
    largest_component_px: int
    largest_component_ratio: float
    bboxes: List[Dict[str, int]]

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "total_pixels": self.total_pixels,
            "damaged_pixels": self.damaged_pixels,
            "coverage_ratio": round(self.coverage_ratio, 6),
            "coverage_percent": round(self.coverage_percent, 3),
            "component_count": self.component_count,
            "largest_component_px": self.largest_component_px,
            "largest_component_ratio": round(self.largest_component_ratio, 6),
            "bboxes": self.bboxes,
        }


class MaskGenerator:
    """Builds, refines, merges, and analyzes binary damage masks."""

    @staticmethod
    def from_detection(
        detection: DetectionResult,
        include_types: Optional[Iterable[str]] = None,
        dilation_px: int = 2,
        close_kernel_px: int = 3,
    ) -> np.ndarray:
        """Create a binary mask from selected damage types in a DetectionResult."""
        h, w = detection.image_height, detection.image_width
        if include_types is None:
            mask = detection.combined_mask.copy()
        else:
            mask = np.zeros((h, w), dtype=np.uint8)
            wanted = {t.strip().lower() for t in include_types}
            for dtype_name, type_mask in detection.type_masks.items():
                if dtype_name.lower() in wanted:
                    mask = cv2.bitwise_or(mask, type_mask)

        return MaskGenerator.refine_mask(mask, dilation_px=dilation_px, close_kernel_px=close_kernel_px)

    @staticmethod
    def from_vector_strokes(
        width: int,
        height: int,
        add_strokes: Optional[Sequence[Sequence[Sequence[float]]]] = None,
        add_widths: Optional[Sequence[float]] = None,
        erase_strokes: Optional[Sequence[Sequence[Sequence[float]]]] = None,
        erase_widths: Optional[Sequence[float]] = None,
        base_mask: Optional[np.ndarray] = None,
        dilation_px: int = 0,
    ) -> np.ndarray:
        """Rasterize normalized [0..1] brush/eraser strokes onto an optional base mask."""
        mask = np.zeros((height, width), dtype=np.uint8) if base_mask is None else MaskGenerator.binarize(base_mask, (width, height))
        min_dim = max(1, min(width, height))

        def _paint(strokes, widths, value: int):
            if not strokes:
                return
            for idx, stroke in enumerate(strokes):
                if not stroke:
                    continue
                pts = [
                    (
                        max(0, min(width - 1, int(round(pt[0] * width)))),
                        max(0, min(height - 1, int(round(pt[1] * height)))),
                    )
                    for pt in stroke
                    if len(pt) >= 2
                ]
                if not pts:
                    continue
                if widths and idx < len(widths):
                    thick = max(2, min(max(width, height), int(round(widths[idx] * min_dim))))
                else:
                    thick = max(6, int(round(min_dim * 0.02)))
                if len(pts) == 1:
                    cv2.circle(mask, pts[0], max(1, thick // 2), value, -1)
                else:
                    cv2.polylines(mask, [np.array(pts, dtype=np.int32)], False, value, thick)

        _paint(add_strokes, add_widths, 255)
        _paint(erase_strokes, erase_widths, 0)
        if dilation_px > 0:
            mask = MaskGenerator.refine_mask(mask, dilation_px=dilation_px, close_kernel_px=0)
        return mask

    @staticmethod
    def refine_mask(
        mask: np.ndarray,
        dilation_px: int = 0,
        close_kernel_px: int = 3,
    ) -> np.ndarray:
        """Apply morphological closing and optional safety dilation to a binary mask."""
        binary = ((mask > 127).astype(np.uint8)) * 255
        if close_kernel_px and close_kernel_px >= 2:
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel_px, close_kernel_px))
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close)
        if dilation_px and dilation_px > 0:
            k_size = dilation_px * 2 + 1
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
            binary = cv2.dilate(binary, k_dil, iterations=1)
        return binary

    @staticmethod
    def binarize(mask: np.ndarray, target_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """Normalize any grayscale/RGBA mask array to strict uint8 {0, 255}."""
        if mask.ndim == 3:
            if mask.shape[2] == 4:
                # If RGBA canvas export is passed, combine alpha & luminance
                alpha = mask[:, :, 3]
                lum = cv2.cvtColor(mask[:, :, :3], cv2.COLOR_BGR2GRAY)
                gray = np.where(alpha > 0, np.maximum(lum, alpha), 0).astype(np.uint8)
            else:
                gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        else:
            gray = mask.astype(np.uint8)

        if target_size is not None and (gray.shape[1], gray.shape[0]) != target_size:
            gray = cv2.resize(gray, target_size, interpolation=cv2.INTER_NEAREST)

        return ((gray > 127).astype(np.uint8)) * 255

    @staticmethod
    def compose_masks(
        base_mask: np.ndarray,
        overlay_mask: np.ndarray,
        operation: str = "union",
    ) -> np.ndarray:
        """Combine two binary masks with union (add), subtract (erase), or replace."""
        h, w = base_mask.shape[:2]
        a = MaskGenerator.binarize(base_mask, (w, h))
        b = MaskGenerator.binarize(overlay_mask, (w, h))
        op = operation.lower().strip()
        if op in {"union", "add"}:
            return cv2.bitwise_or(a, b)
        if op in {"subtract", "erase"}:
            return cv2.bitwise_and(a, cv2.bitwise_not(b))
        if op == "intersect":
            return cv2.bitwise_and(a, b)
        if op == "replace":
            return b
        raise ValueError(f"Unsupported mask operation: {operation}")

    @staticmethod
    def generate_overlay_rgba(
        image_bgr: np.ndarray,
        mask: np.ndarray,
        tint_rgb: Tuple[int, int, int] = (239, 68, 68),
        alpha: float = 0.48,
    ) -> np.ndarray:
        """Render a translucent colored overlay showing damaged mask pixels on the image."""
        h, w = image_bgr.shape[:2]
        binary = MaskGenerator.binarize(mask, (w, h)) > 0
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        tint = np.array(tint_rgb, dtype=np.float32)
        blended = rgb.copy()
        blended[binary] = rgb[binary] * (1.0 - alpha) + tint * alpha
        rgba = np.dstack([np.clip(blended, 0, 255).astype(np.uint8), np.full((h, w), 255, dtype=np.uint8)])
        return rgba

    @staticmethod
    def compute_stats(mask: np.ndarray) -> MaskStats:
        binary = MaskGenerator.binarize(mask)
        h, w = binary.shape
        total_px = max(1, h * w)
        damaged_px = int(np.count_nonzero(binary))
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

        bboxes: List[Dict[str, int]] = []
        largest_px = 0
        for label_id in range(1, num_labels):
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            if area > largest_px:
                largest_px = area
            bboxes.append(
                {
                    "x": int(stats[label_id, cv2.CC_STAT_LEFT]),
                    "y": int(stats[label_id, cv2.CC_STAT_TOP]),
                    "width": int(stats[label_id, cv2.CC_STAT_WIDTH]),
                    "height": int(stats[label_id, cv2.CC_STAT_HEIGHT]),
                    "area_px": area,
                }
            )
        bboxes.sort(key=lambda b: b["area_px"], reverse=True)

        return MaskStats(
            width=w,
            height=h,
            total_pixels=total_px,
            damaged_pixels=damaged_px,
            coverage_ratio=damaged_px / float(total_px),
            coverage_percent=(damaged_px / float(total_px)) * 100.0,
            component_count=max(0, num_labels - 1),
            largest_component_px=largest_px,
            largest_component_ratio=largest_px / float(total_px),
            bboxes=bboxes,
        )
