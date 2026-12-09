"""Phase 9 — Quality Evaluation (PSNR & SSIM with Ground Truth + Large Missing Region Checks)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class EvaluationReport:
    ground_truth_available: bool
    psnr_db: Optional[float]
    ssim: Optional[float]
    masked_psnr_db: Optional[float]
    mask_coverage_percent: float
    largest_region_percent: float
    is_large_missing_region: bool
    limitations_note: str

    def to_dict(self) -> dict:
        return {
            "ground_truth_available": self.ground_truth_available,
            "psnr_db": round(float(self.psnr_db), 3) if self.psnr_db is not None else None,
            "ssim": round(float(self.ssim), 4) if self.ssim is not None else None,
            "masked_psnr_db": round(float(self.masked_psnr_db), 3) if self.masked_psnr_db is not None else None,
            "mask_coverage_percent": round(float(self.mask_coverage_percent), 3),
            "largest_region_percent": round(float(self.largest_region_percent), 3),
            "is_large_missing_region": self.is_large_missing_region,
            "limitations_note": self.limitations_note,
        }


def compute_psnr(img_a: np.ndarray, img_b: np.ndarray) -> float:
    diff = img_a.astype(np.float64) - img_b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def compute_ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Compute structural similarity (Wang et al. 2004) averaged across color channels."""
    a = img_a.astype(np.float64)
    b = img_b.astype(np.float64)
    if a.ndim == 2:
        a = a[:, :, None]
        b = b[:, :, None]

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    scores = []
    for ch in range(a.shape[2]):
        x = a[:, :, ch]
        y = b[:, :, ch]
        mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
        mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sigma_x2 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x2
        sigma_y2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y2
        sigma_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy

        num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
        ssim_map = num / np.maximum(den, 1e-12)
        scores.append(float(np.mean(ssim_map)))

    return float(np.mean(scores))


class QualityEvaluator:
    """Computes PSNR/SSIM only when valid ground truth exists, plus large-gap checks."""

    @staticmethod
    def assess_mask_regions(mask: np.ndarray) -> tuple[float, float, bool]:
        h, w = mask.shape[:2]
        total = max(1, h * w)
        binary = ((mask > 127).astype(np.uint8)) * 255
        cov_pct = (float(np.count_nonzero(binary)) / float(total)) * 100.0
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        largest_px = max((int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_labels)), default=0)
        largest_pct = (largest_px / float(total)) * 100.0
        is_large = cov_pct >= 12.0 or largest_pct >= 8.0
        return cov_pct, largest_pct, is_large

    def evaluate(
        self,
        restored_bgr: np.ndarray,
        mask: np.ndarray,
        ground_truth_bgr: Optional[np.ndarray] = None,
    ) -> EvaluationReport:
        cov_pct, largest_pct, is_large = self.assess_mask_regions(mask)

        large_note = (
            f"Large missing region warning ({cov_pct:.2f}% total mask, {largest_pct:.2f}% largest patch): "
            "classical OpenCV interpolation can blur or smear large gaps; generative AI inpainting with GPU "
            "or careful manual blending is recommended."
            if is_large
            else "Mask region size is within typical range for local structural completion."
        )

        if ground_truth_bgr is None:
            return EvaluationReport(
                ground_truth_available=False,
                psnr_db=None,
                ssim=None,
                masked_psnr_db=None,
                mask_coverage_percent=cov_pct,
                largest_region_percent=largest_pct,
                is_large_missing_region=is_large,
                limitations_note=(
                    f"Ground-truth undamaged image was not provided, so PSNR/SSIM metrics were not computed. "
                    f"Use visual review instead. {large_note}"
                ),
            )

        if ground_truth_bgr.shape[:2] != restored_bgr.shape[:2]:
            raise ValueError(
                f"Ground-truth dimensions {ground_truth_bgr.shape[1]}x{ground_truth_bgr.shape[0]} "
                f"do not match restored image {restored_bgr.shape[1]}x{restored_bgr.shape[0]}"
            )

        psnr_val = compute_psnr(restored_bgr, ground_truth_bgr)
        ssim_val = compute_ssim(restored_bgr, ground_truth_bgr)

        binary = (mask > 127)
        masked_psnr: Optional[float] = None
        if np.any(binary):
            masked_psnr = compute_psnr(restored_bgr[binary], ground_truth_bgr[binary])

        return EvaluationReport(
            ground_truth_available=True,
            psnr_db=psnr_val,
            ssim=ssim_val,
            masked_psnr_db=masked_psnr,
            mask_coverage_percent=cov_pct,
            largest_region_percent=largest_pct,
            is_large_missing_region=is_large,
            limitations_note=f"Computed PSNR/SSIM against supplied ground-truth image. {large_note}",
        )
