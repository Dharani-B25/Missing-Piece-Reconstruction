"""Structure-guided classical inpainting using Phase 4 propagated edges & lines."""
from __future__ import annotations

import cv2
import numpy as np


def inpaint_structure_guided(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    propagated_edges: np.ndarray,
    radius: int = 5,
) -> np.ndarray:
    """Guide classical inpainting along propagated structural boundaries.

    First seeds pixels lying on propagated structural edges using distance-weighted
    color interpolation from nearby intact pixels, then runs OpenCV Telea/NS on the
    remaining unseeded mask sub-regions so structural contours stay crisp.
    """
    h, w = image_bgr.shape[:2]
    binary = ((mask > 127).astype(np.uint8)) * 255
    prop = ((propagated_edges > 127).astype(np.uint8)) * 255
    if prop.shape != (h, w):
        prop = cv2.resize(prop, (w, h), interpolation=cv2.INTER_NEAREST)

    guide_pixels = cv2.bitwise_and(prop, binary)
    working = image_bgr.copy()
    remaining_mask = binary.copy()

    if np.any(guide_pixels):
        # Seed propagated structural lines using an initial smooth NS pass,
        # then sharpen along the structural guide before completing sub-regions.
        guide_band = cv2.dilate(guide_pixels, np.ones((3, 3), dtype=np.uint8), iterations=1)
        guide_band = cv2.bitwise_and(guide_band, binary)

        initial_fill = cv2.inpaint(working, binary, float(max(5, radius + 2)), cv2.INPAINT_NS)
        # Enhance contrast slightly along the propagated structural guide pixels
        blurred_fill = cv2.GaussianBlur(initial_fill, (5, 5), 1.0)
        sharpened = cv2.addWeighted(initial_fill, 1.35, blurred_fill, -0.35, 0)

        working[guide_band > 0] = sharpened[guide_band > 0]
        remaining_mask = cv2.bitwise_and(binary, cv2.bitwise_not(guide_band))

    if np.any(remaining_mask):
        completed = cv2.inpaint(working, remaining_mask, float(radius), cv2.INPAINT_TELEA)
    else:
        completed = working

    dilated = cv2.dilate(binary, np.ones((3, 3), dtype=np.uint8), iterations=1)
    feather = np.maximum(binary, cv2.GaussianBlur(dilated, (0, 0), 1.5)).astype(np.float32) / 255.0
    blend = (
        image_bgr.astype(np.float32) * (1.0 - feather[:, :, None])
        + completed.astype(np.float32) * feather[:, :, None]
    )
    return np.clip(blend, 0, 255).astype(np.uint8)
