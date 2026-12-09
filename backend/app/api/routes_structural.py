"""Phase 4 (Task 1) Structural Analysis — Edge Detection API routes."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from backend.app.schemas.structural import EdgeDetectRequest, EdgeDetectResponse
from backend.app.services.structural_service import StructuralService

router = APIRouter(prefix="/structural", tags=["Structural Analysis (Phase 4)"])


def _service() -> StructuralService:
    return StructuralService()


@router.post("/edges/detect", response_model=EdgeDetectResponse)
def detect_edges_for_uploaded_image(req: EdgeDetectRequest):
    """Run Canny Edge Detection on an existing uploaded image without modifying the original."""
    try:
        return _service().detect_edges(req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/edges/upload-and-detect", response_model=EdgeDetectResponse)
async def upload_image_and_detect_edges(
    file: UploadFile = File(...),
    min_threshold: float = Form(50.0),
    max_threshold: float = Form(150.0),
    blur_kernel_size: int = Form(5),
):
    """Securely upload an image and immediately generate its Canny edge map."""
    svc = _service()
    max_bytes = svc.settings.max_upload_mb * 1024 * 1024
    raw = await file.read(max_bytes + 1)
    try:
        return svc.upload_and_detect_edges(
            raw_bytes=raw,
            original_name=file.filename or "uploaded_image.png",
            min_threshold=min_threshold,
            max_threshold=max_threshold,
            blur_kernel_size=blur_kernel_size,
        )
    except ValueError as exc:
        msg = str(exc)
        status = 413 if "exceeds maximum" in msg.lower() else 415 if "unsupported format" in msg.lower() else 400
        raise HTTPException(status_code=status, detail=msg)


@router.get("/edges")
def list_edge_detections(image_id: Optional[str] = None):
    return _service().list_edge_detections(image_id=image_id)


@router.get("/edges/{edge_id}/file")
def get_edge_image_file(edge_id: str):
    svc = _service()
    try:
        record = svc.get_edge_record(edge_id)
        path = svc.storage.get_edge_path(record["edge_filename"])
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    if not path.exists():
        raise HTTPException(status_code=404, detail="Saved edge map PNG missing on disk")
    return FileResponse(path, media_type="image/png", filename=record["edge_filename"])
