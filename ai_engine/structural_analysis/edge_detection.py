"""Phase 4 (Task 1) — Canny Edge Detection for Structural Analysis.

Pipeline:
1. Load the original uploaded image (without modifying it).
2. Convert to grayscale.
3. Apply Gaussian Blur to reduce high-frequency noise.
4. Apply OpenCV Canny Edge Detection with configurable min/max thresholds.
5. Optionally save the generated edge map PNG and return the edge image with dimensions.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


@dataclass
class EdgeDetectionResult:
    """Structured output returned by EdgeDetector."""

    edge_map: np.ndarray  # uint8 (H, W) binary edge image with values in {0, 255}
    width: int
    height: int
    min_threshold: float
    max_threshold: float
    blur_kernel_size: int
    edge_pixel_count: int
    edge_density_percent: float
    processing_ms: float
    saved_path: Optional[Path] = None

    def to_dict(self) -> dict:
        return {
            "width": int(self.width),
            "height": int(self.height),
            "min_threshold": float(self.min_threshold),
            "max_threshold": float(self.max_threshold),
            "blur_kernel_size": int(self.blur_kernel_size),
            "edge_pixel_count": int(self.edge_pixel_count),
            "edge_density_percent": round(float(self.edge_density_percent), 4),
            "processing_ms": round(float(self.processing_ms), 2),
            "saved_path": str(self.saved_path) if self.saved_path else None,
        }


class EdgeDetector:
    """OpenCV Canny Edge Detector with Gaussian noise smoothing."""

    @staticmethod
    def validate_params(min_threshold: float, max_threshold: float, blur_kernel_size: int) -> None:
        if min_threshold < 0 or max_threshold > 500:
            raise ValueError("Thresholds must be between 0 and 500")
        if min_threshold >= max_threshold:
            raise ValueError("min_threshold must be strictly less than max_threshold")
        if blur_kernel_size < 3 or blur_kernel_size > 31 or blur_kernel_size % 2 == 0:
            raise ValueError("blur_kernel_size must be an odd integer between 3 and 31")

    def detect(
        self,
        image: np.ndarray,
        min_threshold: float = 50.0,
        max_threshold: float = 150.0,
        blur_kernel_size: int = 5,
        sigma_x: float = 0.0,
        output_path: Optional[str | Path] = None,
    ) -> EdgeDetectionResult:
        """Run grayscale conversion, Gaussian blur, and Canny edge detection on an image array."""
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("Input image must be a non-empty NumPy array")

        self.validate_params(min_threshold, max_threshold, blur_kernel_size)
        t0 = time.perf_counter()

        # Step 1: Convert to grayscale while preserving original input unmodified
        if image.ndim == 2:
            gray = image.copy()
        elif image.ndim == 3 and image.shape[2] == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        elif image.ndim == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError(f"Unsupported image shape for edge detection: {image.shape}")

        # Step 2: Gaussian Blur to reduce noise prior to gradient computation
        blurred = cv2.GaussianBlur(gray, (blur_kernel_size, blur_kernel_size), sigma_x)

        # Step 3: Canny Edge Detection with configurable min/max hysteresis thresholds
        edge_map = cv2.Canny(blurred, threshold1=float(min_threshold), threshold2=float(max_threshold))

        height, width = edge_map.shape[:2]
        total_pixels = max(1, width * height)
        edge_pixel_count = int(np.count_nonzero(edge_map))
        edge_density_percent = (edge_pixel_count / float(total_pixels)) * 100.0

        saved: Optional[Path] = None
        if output_path is not None:
            saved = Path(output_path)
            saved.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(saved), edge_map):
                raise IOError(f"Failed to write edge detection output to {saved}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return EdgeDetectionResult(
            edge_map=edge_map,
            width=width,
            height=height,
            min_threshold=float(min_threshold),
            max_threshold=float(max_threshold),
            blur_kernel_size=int(blur_kernel_size),
            edge_pixel_count=edge_pixel_count,
            edge_density_percent=edge_density_percent,
            processing_ms=round(elapsed_ms, 2),
            saved_path=saved,
        )

    def detect_from_file(
        self,
        image_path: str | Path,
        min_threshold: float = 50.0,
        max_threshold: float = 150.0,
        blur_kernel_size: int = 5,
        sigma_x: float = 0.0,
        output_path: Optional[str | Path] = None,
    ) -> EdgeDetectionResult:
        """Load an image file read-only and generate its Canny edge map."""
        src_path = Path(image_path)
        if not src_path.exists() or not src_path.is_file():
            raise FileNotFoundError(f"Image file not found: {src_path}")

        image = cv2.imread(str(src_path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError(f"OpenCV could not decode image at {src_path}")

        return self.detect(
            image=image,
            min_threshold=min_threshold,
            max_threshold=max_threshold,
            blur_kernel_size=blur_kernel_size,
            sigma_x=sigma_x,
            output_path=output_path,
        )
