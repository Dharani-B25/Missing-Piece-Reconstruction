"""Phase 3 Damage Detection, Mask Generation, Severity Classification, and Mask Saving APIs."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.app.schemas.damage import (
    DamageDetectRequest,
    DamageDetectResponse,
    MaskGenerateRequest,
    MaskGenerateResponse,
    SavedMaskResponse,
    SaveMaskRequest,
    SeverityClassifyRequest,
    SeverityReportSchema,
)
from backend.app.services.damage_service import DamageService

router = APIRouter(prefix="/damage", tags=["Damage Identification"])


def _service() -> DamageService:
    return DamageService()


@router.get("/pipeline-status")
def get_pipeline_status():
    """Report active detector backend (Classical CV heuristics vs. DL weights availability)."""
    return _service().pipeline_status()


@router.post("/detect", response_model=DamageDetectResponse)
def detect_damage(req: DamageDetectRequest):
    """Automatically detect scratches, tears, holes, missing sections, and corruption artifacts."""
    try:
        return _service().detect_damage(req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/mask", response_model=MaskGenerateResponse)
def generate_mask(req: MaskGenerateRequest):
    """Generate or refine a binary damage mask from detections, manual strokes, or Fabric.js canvas export."""
    try:
        return _service().generate_mask(req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/severity", response_model=SeverityReportSchema)
def classify_severity(req: SeverityClassifyRequest):
    """Classify damage severity into Minor damage, Moderate damage, or Severe damage."""
    try:
        return _service().classify_severity(req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/masks/save", response_model=SavedMaskResponse, status_code=201)
def save_mask(req: SaveMaskRequest):
    """Persist the final binary mask and overlay PNG to storage/masks/."""
    try:
        return _service().save_mask(req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/masks")
def list_saved_masks(image_id: Optional[str] = None):
    return _service().list_saved_masks(image_id=image_id)


@router.get("/masks/{mask_id}/file")
def get_saved_mask_file(mask_id: str):
    svc = _service()
    try:
        record = svc.get_saved_mask_record(mask_id)
        path = svc.storage.get_mask_path(record["mask_filename"])
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    if not path.exists():
        raise HTTPException(status_code=404, detail="Saved mask PNG missing on disk")
    return FileResponse(path, media_type="image/png", filename=record["mask_filename"])


@router.get("/masks/{mask_id}/overlay")
def get_saved_mask_overlay(mask_id: str):
    svc = _service()
    try:
        record = svc.get_saved_mask_record(mask_id)
        path = svc.storage.get_mask_path(record["overlay_filename"])
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    if not path.exists():
        raise HTTPException(status_code=404, detail="Saved overlay PNG missing on disk")
    return FileResponse(path, media_type="image/png", filename=record["overlay_filename"])
