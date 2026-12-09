"""Classical OpenCV fallback inpainting methods (Telea, Navier-Stokes, and Multi-Scale Texture)."""
from __future__ import annotations

import cv2
import numpy as np


def _feather_blend(original_bgr: np.ndarray, inpainted_bgr: np.ndarray, mask: np.ndarray, sigma: float = 1.6) -> np.ndarray:
    """Keep unmasked pixels faithful to the original while smoothly blending mask borders."""
    binary = ((mask > 127).astype(np.uint8)) * 255
    dilated = cv2.dilate(binary, np.ones((3, 3), dtype=np.uint8), iterations=1)
    feather = np.maximum(binary, cv2.GaussianBlur(dilated, (0, 0), sigma)).astype(np.float32) / 255.0
    blend = (
        original_bgr.astype(np.float32) * (1.0 - feather[:, :, None])
        + inpainted_bgr.astype(np.float32) * feather[:, :, None]
    )
    return np.clip(blend, 0, 255).astype(np.uint8)


def inpaint_telea(image_bgr: np.ndarray, mask: np.ndarray, radius: int = 3) -> np.ndarray:
    binary = ((mask > 127).astype(np.uint8)) * 255
    raw = cv2.inpaint(image_bgr, binary, float(radius), cv2.INPAINT_TELEA)
    return _feather_blend(image_bgr, raw, binary, sigma=max(1.2, radius / 2.5))


def inpaint_navier_stokes(image_bgr: np.ndarray, mask: np.ndarray, radius: int = 5) -> np.ndarray:
    binary = ((mask > 127).astype(np.uint8)) * 255
    raw = cv2.inpaint(image_bgr, binary, float(radius), cv2.INPAINT_NS)
    return _feather_blend(image_bgr, raw, binary, sigma=max(1.4, radius / 2.5))


def inpaint_multiscale_texture(image_bgr: np.ndarray, mask: np.ndarray, radius: int = 5) -> np.ndarray:
    """Coarse-to-fine OpenCV completion with subtle surrounding high-frequency grain matching."""
    h, w = image_bgr.shape[:2]
    binary = ((mask > 127).astype(np.uint8)) * 255

    # Coarse half-resolution pass captures broad color transitions across larger gaps
    if min(h, w) >= 96:
        small_img = cv2.resize(image_bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(binary, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
        coarse_small = cv2.inpaint(small_img, small_mask, float(max(3, radius)), cv2.INPAINT_TELEA)
        coarse_up = cv2.resize(coarse_small, (w, h), interpolation=cv2.INTER_CUBIC)
        seeded = image_bgr.copy()
        seeded[binary > 0] = coarse_up[binary > 0]
        # Refine boundary and inner detail at full resolution
        eroded = cv2.erode(binary, np.ones((5, 5), dtype=np.uint8), iterations=1)
        band = cv2.subtract(binary, eroded)
        refined = cv2.inpaint(seeded, band, float(max(3, radius)), cv2.INPAINT_NS)
    else:
        refined = cv2.inpaint(image_bgr, binary, float(radius), cv2.INPAINT_TELEA)

    # Transfer subtle surrounding luminance texture variance into the core to reduce flat blur
    ring = cv2.subtract(cv2.dilate(binary, np.ones((21, 21), dtype=np.uint8), iterations=1), binary) > 0
    if np.count_nonzero(ring) > 64:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        high_pass = gray - cv2.GaussianBlur(gray, (0, 0), 2.5)
        ring_std = float(np.std(high_pass[ring]))
        if ring_std > 1.2:
            rng = np.random.default_rng(7)
            grain = rng.normal(0.0, min(6.5, ring_std * 0.45), size=(h, w)).astype(np.float32)
            grain = cv2.GaussianBlur(grain, (3, 3), 0.7)
            core = cv2.erode(binary, np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
            refined_f = refined.astype(np.float32)
            refined_f[core] += grain[core, None]
            refined = np.clip(refined_f, 0, 255).astype(np.uint8)

    return _feather_blend(image_bgr, refined, binary, sigma=1.8)
