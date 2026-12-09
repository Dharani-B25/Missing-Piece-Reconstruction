"""Background worker task stubs (Celery/Redis ready for future async GPU phases)."""
from __future__ import annotations

from typing import Optional


def enqueue_damage_detection(image_id: str, sensitivity: float = 0.55, mode: str = "auto") -> dict:
    """Placeholder async task hook; Phase 3 executes detection synchronously in FastAPI."""
    return {
        "queued": False,
        "execution_mode": "synchronous_local",
        "image_id": image_id,
        "sensitivity": sensitivity,
        "mode": mode,
        "note": "Async Celery/Redis workers will be activated in Phase 5+ GPU inpainting.",
    }
