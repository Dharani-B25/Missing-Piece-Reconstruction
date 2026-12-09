"""Image validation, loading, encoding, and base64 conversion helpers."""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP", "TIFF"}


def validate_and_normalize_upload(
    raw_bytes: bytes,
    max_bytes: int,
    max_pixels: int,
) -> Tuple[bytes, int, int, int, bool, str]:
    """Validate uploaded image bytes and normalize to lossless PNG (preserving alpha if present)."""
    if not raw_bytes:
        raise ValueError("Empty file upload")
    if len(raw_bytes) > max_bytes:
        raise ValueError(f"Image exceeds maximum upload limit ({max_bytes // (1024 * 1024)} MB)")

    try:
        im = Image.open(io.BytesIO(raw_bytes))
        fmt = (im.format or "").upper()
        if fmt not in ALLOWED_FORMATS:
            raise ValueError("Unsupported format; upload PNG, JPEG, WEBP, or TIFF")
        im.verify()

        im = Image.open(io.BytesIO(raw_bytes))
        if im.width * im.height > max_pixels:
            raise ValueError(f"Image dimensions exceed {max_pixels:,} pixels")

        im = ImageOps.exif_transpose(im)
        has_alpha = im.mode in {"RGBA", "LA"} or ("transparency" in im.info)
        target_mode = "RGBA" if has_alpha else "RGB"
        im = im.convert(target_mode)
        channels = 4 if has_alpha else 3

        out = io.BytesIO()
        im.save(out, format="PNG")
        return out.getvalue(), im.width, im.height, channels, has_alpha, fmt
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Unsupported format or invalid image: {exc}") from exc


def load_bgr_and_alpha(image_path: Path) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Read an image from disk as BGR (H, W, 3) plus optional alpha channel (H, W)."""
    raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Unable to read image at {image_path}")
    if raw.ndim == 2:
        return cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR), None
    if raw.shape[2] == 4:
        return raw[:, :, :3].copy(), raw[:, :, 3].copy()
    return raw[:, :, :3].copy(), None


def encode_png_bytes(arr: np.ndarray) -> bytes:
    """Encode a grayscale (H, W), BGR (H, W, 3), or RGBA (H, W, 4) array to PNG bytes."""
    if arr.ndim == 2:
        im = Image.fromarray(arr.astype(np.uint8), mode="L")
    elif arr.ndim == 3 and arr.shape[2] == 4:
        im = Image.fromarray(arr.astype(np.uint8), mode="RGBA")
    elif arr.ndim == 3 and arr.shape[2] == 3:
        im = Image.fromarray(cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_BGR2RGB), mode="RGB")
    else:
        raise ValueError(f"Unsupported array shape for PNG encoding: {arr.shape}")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def array_to_base64_png(arr: np.ndarray, data_url: bool = True) -> str:
    raw = encode_png_bytes(arr)
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}" if data_url else b64


def decode_base64_mask(mask_b64: str) -> np.ndarray:
    """Decode a base64 PNG (with or without data URL prefix) into a uint8 image array."""
    if not mask_b64 or not mask_b64.strip():
        raise ValueError("mask_base64 cannot be empty")
    payload = mask_b64.strip()
    if "," in payload and payload.lower().startswith("data:"):
        payload = payload.split(",", 1)[1]
    raw = base64.b64decode(payload)
    arr = np.frombuffer(raw, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise ValueError("Invalid base64 PNG mask image")
    return decoded
