"""Image upload, preview, and sample asset routes for Phase 3."""
from __future__ import annotations

from typing import List

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from backend.app.schemas.damage import ImageUploadResponse, SampleImageSchema
from backend.app.services.damage_service import DamageService

router = APIRouter(prefix="/images", tags=["Images"])


def _service() -> DamageService:
    return DamageService()


@router.post("/upload", response_model=ImageUploadResponse)
async def upload_damaged_image(file: UploadFile = File(...)):
    """Upload a damaged image (PNG, JPEG, WEBP, or TIFF) for Phase 3 identification."""
    svc = _service()
    max_bytes = svc.settings.max_upload_mb * 1024 * 1024
    raw = await file.read(max_bytes + 1)
    try:
        return svc.register_upload(raw, file.filename or "damaged_image.png")
    except ValueError as exc:
        msg = str(exc)
        status = 413 if "exceeds maximum" in msg.lower() else 415 if "unsupported format" in msg.lower() else 400
        raise HTTPException(status_code=status, detail=msg)


@router.get("", response_model=List[ImageUploadResponse])
def list_uploaded_images():
    return _service().list_images()


@router.get("/samples/list", response_model=List[SampleImageSchema])
def list_sample_images():
    return _service().list_samples()


@router.get("/samples/{sample_name}/file")
def get_sample_image_file(sample_name: str):
    svc = _service()
    try:
        path = svc.storage.get_sample_path(sample_name)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid sample filename")
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample image not found")
    return FileResponse(path, media_type="image/png")


@router.post("/samples/{sample_name}/load", response_model=ImageUploadResponse)
def load_sample_image(sample_name: str):
    """Clone a built-in sample damaged image into the active workspace."""
    try:
        return _service().load_sample_into_workspace(sample_name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/{image_id}", response_model=ImageUploadResponse)
def get_image_metadata(image_id: str):
    svc = _service()
    try:
        r = svc.get_image_record(image_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return ImageUploadResponse(
        image_id=r["id"],
        filename=r["filename"],
        original_name=r["original_name"],
        width=r["width"],
        height=r["height"],
        channels=r["channels"],
        has_alpha=bool(r["has_alpha"]),
        format=r["format"],
        file_size_bytes=r["file_size_bytes"],
        preview_url=f"{svc.settings.api_v1_prefix}/images/{r['id']}/file",
        created_at=r["created_at"],
    )


@router.get("/{image_id}/file")
def get_image_file(image_id: str):
    svc = _service()
    try:
        r = svc.get_image_record(image_id)
        path = svc.storage.get_original_path(r["filename"])
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    if not path.exists():
        raise HTTPException(status_code=404, detail="Image file missing on disk")
    return FileResponse(path, media_type="image/png")
