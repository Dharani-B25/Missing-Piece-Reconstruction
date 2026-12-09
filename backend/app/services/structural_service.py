"""Phase 4 (Task 1) Structural Analysis service — Edge Detection."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import List, Optional

from ai_engine.structural_analysis.edge_detection import EdgeDetector
from backend.app.core.config import Settings, get_settings
from backend.app.database.db import get_db
from backend.app.schemas.structural import EdgeDetectRequest, EdgeDetectResponse
from backend.app.services.damage_service import DamageService
from backend.app.services.storage_service import StorageService
from backend.app.utils.image_io import array_to_base64_png


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StructuralService:
    """Service orchestrating Phase 4 Edge Detection while reusing Phase 3 storage & image records."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.storage = StorageService(self.settings)
        self.damage_service = DamageService(self.settings)
        self.edge_detector = EdgeDetector()

    def detect_edges(self, req: EdgeDetectRequest) -> EdgeDetectResponse:
        record = self.damage_service.get_image_record(req.image_id)
        original_path = self.storage.get_original_path(record["filename"])

        edge_id = str(uuid.uuid4())
        edge_filename = f"{edge_id}_edges.png"
        edge_output_path = self.storage.get_edge_path(edge_filename)

        result = self.edge_detector.detect_from_file(
            image_path=original_path,
            min_threshold=req.min_threshold,
            max_threshold=req.max_threshold,
            blur_kernel_size=req.blur_kernel_size,
            output_path=edge_output_path,
        )

        created_at = _utc_now()
        with get_db(self.settings.database_path) as conn:
            conn.execute(
                """
                INSERT INTO edge_detections(
                    id, image_id, edge_filename, width, height, min_threshold, max_threshold,
                    blur_kernel_size, edge_pixel_count, edge_density_percent, processing_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    edge_id,
                    req.image_id,
                    edge_filename,
                    result.width,
                    result.height,
                    result.min_threshold,
                    result.max_threshold,
                    result.blur_kernel_size,
                    result.edge_pixel_count,
                    result.edge_density_percent,
                    result.processing_ms,
                    created_at,
                ),
            )

        return EdgeDetectResponse(
            edge_id=edge_id,
            image_id=req.image_id,
            edge_filename=edge_filename,
            edge_url=f"{self.settings.api_v1_prefix}/structural/edges/{edge_id}/file",
            original_preview_url=f"{self.settings.api_v1_prefix}/images/{req.image_id}/file",
            width=result.width,
            height=result.height,
            min_threshold=result.min_threshold,
            max_threshold=result.max_threshold,
            blur_kernel_size=result.blur_kernel_size,
            edge_pixel_count=result.edge_pixel_count,
            edge_density_percent=round(result.edge_density_percent, 4),
            processing_ms=result.processing_ms,
            edge_base64=array_to_base64_png(result.edge_map),
            created_at=created_at,
        )

    def upload_and_detect_edges(
        self,
        raw_bytes: bytes,
        original_name: str,
        min_threshold: float = 50.0,
        max_threshold: float = 150.0,
        blur_kernel_size: int = 5,
    ) -> EdgeDetectResponse:
        uploaded = self.damage_service.register_upload(raw_bytes, original_name)
        return self.detect_edges(
            EdgeDetectRequest(
                image_id=uploaded.image_id,
                min_threshold=min_threshold,
                max_threshold=max_threshold,
                blur_kernel_size=blur_kernel_size,
            )
        )

    def list_edge_detections(self, image_id: Optional[str] = None) -> List[dict]:
        with get_db(self.settings.database_path) as conn:
            if image_id:
                rows = conn.execute(
                    "SELECT * FROM edge_detections WHERE image_id = ? ORDER BY created_at DESC LIMIT 30",
                    (image_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM edge_detections ORDER BY created_at DESC LIMIT 30"
                ).fetchall()

        results = []
        for r in rows:
            item = dict(r)
            item["edge_url"] = f"{self.settings.api_v1_prefix}/structural/edges/{r['id']}/file"
            results.append(item)
        return results

    def get_edge_record(self, edge_id: str) -> dict:
        with get_db(self.settings.database_path) as conn:
            row = conn.execute("SELECT * FROM edge_detections WHERE id = ?", (edge_id,)).fetchone()
        if not row:
            raise KeyError(f"Edge detection '{edge_id}' not found")
        return dict(row)
