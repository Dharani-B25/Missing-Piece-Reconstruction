"""Optional generative inpainting backend (Stable Diffusion Inpainting).

Only activates when INPAINT_MODEL_ID is configured and optional AI packages
(torch, diffusers, transformers, accelerate) are installed. Never downloads
model weights under default local setup.
"""
from __future__ import annotations

import os
import threading
from typing import List, Optional

import cv2
import numpy as np

_pipeline = None
_lock = threading.Lock()


def generative_configured() -> bool:
    return bool(os.getenv("INPAINT_MODEL_ID", "").strip())


def generate_diffusion_candidates(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    prompt: str = "",
    count: int = 1,
    structural_hint: Optional[str] = None,
) -> List[np.ndarray]:
    """Generate diffusion inpainting candidates conditioned on surrounding context."""
    global _pipeline
    if not generative_configured():
        raise RuntimeError("INPAINT_MODEL_ID is not configured")

    import torch
    from PIL import Image
    from diffusers import StableDiffusionInpaintPipeline

    with _lock:
        if _pipeline is None:
            model_id = os.environ["INPAINT_MODEL_ID"].strip()
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            _pipeline = StableDiffusionInpaintPipeline.from_pretrained(model_id, torch_dtype=dtype)
            _pipeline = _pipeline.to("cuda" if torch.cuda.is_available() else "cpu")
            if not torch.cuda.is_available():
                _pipeline.enable_attention_slicing()

    original_h, original_w = image_bgr.shape[:2]
    limit = max(512, min(1536, int(os.getenv("INPAINT_MAX_SIDE", "1024"))))
    scale = min(1.0, limit / max(original_h, original_w))
    work_w = max(64, (int(original_w * scale) // 8) * 8)
    work_h = max(64, (int(original_h * scale) // 8) * 8)
    work_size = (work_w, work_h)
    needs_resize = work_size != (original_w, original_h)

    working = cv2.resize(image_bgr, work_size, interpolation=cv2.INTER_AREA) if needs_resize else image_bgr
    working_mask = cv2.resize(mask, work_size, interpolation=cv2.INTER_NEAREST) if needs_resize else mask

    pil_img = Image.fromarray(cv2.cvtColor(working, cv2.COLOR_BGR2RGB))
    pil_mask = Image.fromarray(((working_mask > 127).astype(np.uint8)) * 255).convert("L")

    base_prompt = (prompt or "Restore damaged photograph naturally, matching surrounding lighting, colors, and texture").strip()
    if structural_hint:
        base_prompt = f"{base_prompt}. {structural_hint}".strip()
    base_prompt = base_prompt[:500]
    steps = max(15, min(50, int(os.getenv("INPAINT_STEPS", "25"))))

    binary = ((mask > 127).astype(np.uint8)) * 255
    dilated = cv2.dilate(binary, np.ones((3, 3), dtype=np.uint8), iterations=1)
    feather = np.maximum(binary, cv2.GaussianBlur(dilated, (0, 0), 2.0)).astype(np.float32) / 255.0

    outputs: List[np.ndarray] = []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for _ in range(max(1, min(4, count))):
        seed = int.from_bytes(os.urandom(4), "big")
        generator = torch.Generator(device=device).manual_seed(seed)
        result = _pipeline(
            prompt=base_prompt,
            image=pil_img,
            mask_image=pil_mask,
            num_inference_steps=steps,
            guidance_scale=7.0,
            generator=generator,
        ).images[0]
        restored = cv2.cvtColor(np.asarray(result.convert("RGB")), cv2.COLOR_RGB2BGR)
        if restored.shape[:2] != (original_h, original_w):
            restored = cv2.resize(restored, (original_w, original_h), interpolation=cv2.INTER_CUBIC)
        blend = (
            image_bgr.astype(np.float32) * (1.0 - feather[:, :, None])
            + restored.astype(np.float32) * feather[:, :, None]
        )
        outputs.append(np.clip(blend, 0, 255).astype(np.uint8))

    return outputs
