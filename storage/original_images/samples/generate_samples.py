"""Generate reproducible sample damaged images for Phase 3 testing."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _base_portrait(w: int = 512, h: int = 384) -> np.ndarray:
    y_grad = np.linspace(195, 130, h, dtype=np.float32)[:, None]
    x_grad = np.linspace(170, 145, w, dtype=np.float32)[None, :]
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    bg[:, :, 0] = np.clip(x_grad * 0.85, 0, 255)
    bg[:, :, 1] = np.clip((x_grad + y_grad) * 0.48, 0, 255)
    bg[:, :, 2] = np.clip(y_grad * 0.92, 0, 255)
    # Soft studio subject silhouette
    cv2.ellipse(bg, (w // 2, int(h * 0.52)), (78, 98), 0, 0, 360, (120, 145, 178), -1)
    cv2.ellipse(bg, (w // 2, int(h * 0.92)), (135, 85), 0, 0, 360, (70, 88, 108), -1)
    bg = cv2.GaussianBlur(bg, (7, 7), 2.0)
    return bg


def _base_landscape(w: int = 512, h: int = 384) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h // 2):
        t = y / float(h // 2)
        img[y, :] = (int(215 - 35 * t), int(175 - 20 * t), int(125 - 15 * t))
    for y in range(h // 2, h):
        t = (y - h // 2) / float(h // 2)
        img[y, :] = (int(90 - 20 * t), int(130 - 30 * t), int(75 - 15 * t))
    pts = np.array([[0, h // 2], [110, 115], [230, 175], [350, 95], [512, h // 2]], np.int32)
    cv2.fillPoly(img, [pts], (95, 105, 118))
    img = cv2.GaussianBlur(img, (5, 5), 1.5)
    return img


def generate_all(out_dir: Path | None = None) -> list[Path]:
    target = out_dir or Path(__file__).resolve().parent
    target.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    created: list[Path] = []

    # 1. Scratches + Jagged Tear
    p1 = _base_portrait()
    cv2.line(p1, (48, 42), (240, 225), (242, 244, 246), 2)
    cv2.line(p1, (180, 300), (410, 260), (28, 30, 32), 2)
    cv2.line(p1, (90, 270), (210, 120), (240, 238, 232), 2)
    # Jagged tear fissure on the right side
    tear_pts = np.array(
        [
            [385, 25], [372, 60], [392, 95], [365, 130], [388, 172],
            [360, 212], [382, 248], [398, 240], [376, 206], [404, 168],
            [380, 128], [406, 92], [386, 58], [400, 25],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(p1, [tear_pts], (248, 248, 246))
    cv2.polylines(p1, [tear_pts], True, (35, 32, 30), 2)
    out1 = target / "sample_scratches_tears.png"
    cv2.imwrite(str(out1), p1)
    created.append(out1)

    # 2. Holes + Missing Corner Section (with alpha cutout)
    p2 = _base_landscape()
    p2_rgba = cv2.cvtColor(p2, cv2.COLOR_BGR2BGRA)
    # Interior punched holes (pure white & pure black)
    cv2.circle(p2_rgba, (150, 235), 22, (252, 252, 252, 255), -1)
    cv2.circle(p2_rgba, (150, 235), 23, (40, 40, 40, 255), 2)
    cv2.circle(p2_rgba, (290, 255), 18, (4, 4, 4, 255), -1)
    # Missing corner section (transparent alpha + jagged torn border)
    corner = np.array([[370, 0], [512, 0], [512, 165], [455, 145], [430, 105], [395, 78], [378, 35]], np.int32)
    cv2.fillPoly(p2_rgba, [corner], (0, 0, 0, 0))
    cv2.polylines(p2_rgba, [corner], False, (240, 240, 235, 255), 3)
    out2 = target / "sample_holes_missing.png"
    cv2.imwrite(str(out2), p2_rgba)
    created.append(out2)

    # 3. Severe Corruption Artifacts + Missing Block + Scratch
    p3 = _base_landscape()
    # Salt-and-pepper + chroma impulse corruption burst
    by1, by2, bx1, bx2 = 40, 150, 50, 190
    noise = rng.integers(0, 256, size=(by2 - by1, bx2 - bx1, 3), dtype=np.uint8)
    mask_imp = rng.random((by2 - by1, bx2 - bx1)) < 0.45
    p3[by1:by2, bx1:bx2][mask_imp] = noise[mask_imp]
    # Horizontal scanline glitch bands
    p3[210:228, :] = (12, 245, 240)
    p3[255:266, :] = (245, 20, 235)
    # Large missing rectangular block (flat pure white cutout)
    p3[130:275, 295:455] = (254, 254, 254)
    # Diagonal scratch
    cv2.line(p3, (25, 340), (260, 295), (250, 250, 250), 2)
    out3 = target / "sample_corruption_severe.png"
    cv2.imwrite(str(out3), p3)
    created.append(out3)

    return created


if __name__ == "__main__":
    paths = generate_all()
    for p in paths:
        print(f"Generated sample: {p}")
