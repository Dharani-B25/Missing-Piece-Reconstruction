"""Phase 3 Service Layer orchestrating AI/CV detection, mask generation, and severity classification."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ai_engine.damage_detection import (
    DamageDetectionPipeline,
    DamageRegion,
    DamageType,
    DetectorKind,
)
from ai_engine.mask_generation import MaskGenerator
from ai_engine.severity_classification import DamageSeverityClassifier
from backend.app.core.config import Settings, get_settings
from backend.app.database.db import get_db
from backend.app.schemas.damage import (
    DamageDetectRequest,
    DamageDetectResponse,
    DamageRegionSchema,
    ImageUploadResponse,
    MaskGenerateRequest,
    MaskGenerateResponse,
    SampleImageSchema,
    SavedMaskResponse,
    SaveMaskRequest,
    SeverityClassifyRequest,
    SeverityReportSchema,
)
from backend.app.services.storage_service import StorageService
from backend.app.utils.image_io import (
    array_to_base64_png,
    decode_base64_mask,
    encode_png_bytes,
    load_bgr_and_alpha,
    validate_and_normalize_upload,
)

SAMPLE_CATALOG: List[dict] = [
    {
        "name": "sample_scratches_tears.png",
        "title": "Portrait with Scratches & Tear",
        "description": "Synthetic archival portrait with diagonal hairline scratches and a jagged edge tear.",
        "expected_damage_types": ["scratch", "tear"],
    },
    {
        "name": "sample_holes_missing.png",
        "title": "Landscape with Holes & Missing Corner",
        "description": "Scenic landscape featuring interior punch holes and a missing torn corner section.",
        "expected_damage_types": ["hole", "missing_section"],
    },
    {
        "name": "sample_corruption_severe.png",
        "title": "Corrupted Scan (Artifacts + Missing Block)",
        "description": "Severe multi-defect scan with impulse noise bursts, horizontal scanline glitches, and a missing cutout.",
        "expected_damage_types": ["corruption_artifact", "missing_section", "scratch"],
    },
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DamageService:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.storage = StorageService(self.settings)
        self.pipeline = DamageDetectionPipeline(dl_model_path=self.settings.dl_model_path)
        self.severity_classifier = DamageSeverityClassifier()

    def pipeline_status(self) -> dict:
        return self.pipeline.status()

    def register_upload(self, raw_bytes: bytes, original_name: str) -> ImageUploadResponse:
        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        png_bytes, width, height, channels, has_alpha, fmt = validate_and_normalize_upload(
            raw_bytes, max_bytes=max_bytes, max_pixels=self.settings.max_image_pixels
        )
        image_id = str(uuid.uuid4())
        stored_name = f"{image_id}.png"
        self.storage.save_original(stored_name, png_bytes)
        created_at = _utc_now()

        with get_db(self.settings.database_path) as conn:
            conn.execute(
                """
                INSERT INTO uploaded_images(
                    id, filename, original_name, width, height, channels, has_alpha, format, file_size_bytes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    image_id,
                    stored_name,
                    original_name or stored_name,
                    width,
                    height,
                    channels,
                    1 if has_alpha else 0,
                    fmt,
                    len(png_bytes),
                    created_at,
                ),
            )

        return ImageUploadResponse(
            image_id=image_id,
            filename=stored_name,
            original_name=original_name or stored_name,
            width=width,
            height=height,
            channels=channels,
            has_alpha=has_alpha,
            format=fmt,
            file_size_bytes=len(png_bytes),
            preview_url=f"{self.settings.api_v1_prefix}/images/{image_id}/file",
            created_at=created_at,
        )

    def get_image_record(self, image_id: str) -> dict:
        with get_db(self.settings.database_path) as conn:
            row = conn.execute("SELECT * FROM uploaded_images WHERE id = ?", (image_id,)).fetchone()
        if not row:
            raise KeyError(f"Image '{image_id}' not found")
        return dict(row)

    def list_images(self) -> List[ImageUploadResponse]:
        with get_db(self.settings.database_path) as conn:
            rows = conn.execute("SELECT * FROM uploaded_images ORDER BY created_at DESC LIMIT 50").fetchall()
        return [
            ImageUploadResponse(
                image_id=r["id"],
                filename=r["filename"],
                original_name=r["original_name"],
                width=r["width"],
                height=r["height"],
                channels=r["channels"],
                has_alpha=bool(r["has_alpha"]),
                format=r["format"],
                file_size_bytes=r["file_size_bytes"],
                preview_url=f"{self.settings.api_v1_prefix}/images/{r['id']}/file",
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def list_samples(self) -> List[SampleImageSchema]:
        available: List[SampleImageSchema] = []
        for item in SAMPLE_CATALOG:
            path = self.settings.samples_dir / item["name"]
            if path.exists():
                available.append(
                    SampleImageSchema(
                        name=item["name"],
                        title=item["title"],
                        description=item["description"],
                        expected_damage_types=item["expected_damage_types"],
                        preview_url=f"{self.settings.api_v1_prefix}/images/samples/{item['name']}/file",
                    )
                )
        return available

    def load_sample_into_workspace(self, sample_name: str) -> ImageUploadResponse:
        sample_path = self.storage.get_sample_path(sample_name)
        if not sample_path.exists():
            raise FileNotFoundError(f"Sample image '{sample_name}' not found")
        return self.register_upload(sample_path.read_bytes(), original_name=sample_name)

    def detect_damage(self, req: DamageDetectRequest) -> DamageDetectResponse:
        record = self.get_image_record(req.image_id)
        img_path = self.storage.get_original_path(record["filename"])
        image_bgr, alpha = load_bgr_and_alpha(img_path)

        result = self.pipeline.run(
            image_bgr,
            alpha_channel=alpha,
            mode=req.mode,
            sensitivity=req.sensitivity,
        )

        # Optionally filter to user-selected damage types
        regions = result.regions
        if req.include_types is not None:
            wanted = {t.strip().lower() for t in req.include_types}
            regions = [r for r in result.regions if r.damage_type.value in wanted]

        mask = MaskGenerator.from_detection(
            result,
            include_types=req.include_types,
            dilation_px=req.dilation_px,
            close_kernel_px=3,
        )
        mask_stats = MaskGenerator.compute_stats(mask)
        overlay_rgba = MaskGenerator.generate_overlay_rgba(image_bgr, mask)
        severity = self.severity_classifier.classify(mask, regions=regions)

        detection_id = str(uuid.uuid4())
        auto_mask_filename = f"{detection_id}_auto_mask.png"
        self.storage.save_mask_bytes(auto_mask_filename, encode_png_bytes(mask))

        created_at = _utc_now()
        regions_payload = [r.to_dict() for r in regions]
        with get_db(self.settings.database_path) as conn:
            conn.execute(
                """
                INSERT INTO damage_detections(
                    id, image_id, detector_kind, is_ai_model, sensitivity, coverage_percent,
                    severity_label, severity_score, regions_json, auto_mask_filename, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    detection_id,
                    req.image_id,
                    result.detector_kind.value,
                    1 if result.is_ai_model else 0,
                    req.sensitivity,
                    severity.coverage_percent,
                    severity.severity_label.value,
                    severity.severity_score,
                    json.dumps(regions_payload),
                    auto_mask_filename,
                    created_at,
                ),
            )

        return DamageDetectResponse(
            detection_id=detection_id,
            image_id=req.image_id,
            detector_kind=result.detector_kind.value,
            is_ai_model=result.is_ai_model,
            algorithm_summary=result.algorithm_summary,
            heuristics_disclaimer=result.heuristics_disclaimer,
            processing_ms=result.processing_ms,
            alpha_missing_detected=result.alpha_missing_detected,
            regions=[DamageRegionSchema(**r) for r in regions_payload],
            breakdown_by_type=result.breakdown_by_type(),
            mask_stats=mask_stats.to_dict(),
            mask_base64=array_to_base64_png(mask),
            overlay_base64=array_to_base64_png(overlay_rgba),
            severity=SeverityReportSchema(**severity.to_dict()),
        )

    def _load_detection_regions(self, detection_id: Optional[str]) -> Optional[List[DamageRegion]]:
        if not detection_id:
            return None
        with get_db(self.settings.database_path) as conn:
            row = conn.execute("SELECT regions_json FROM damage_detections WHERE id = ?", (detection_id,)).fetchone()
        if not row:
            return None
        raw_regions = json.loads(row["regions_json"])
        parsed: List[DamageRegion] = []
        for item in raw_regions:
            bbox = item["bbox"]
            parsed.append(
                DamageRegion(
                    region_id=item["region_id"],
                    damage_type=DamageType(item["damage_type"]),
                    bbox=(bbox["x"], bbox["y"], bbox["width"], bbox["height"]),
                    area_px=item["area_px"],
                    area_ratio=item["area_ratio"],
                    confidence=item["confidence"],
                    detector_kind=DetectorKind(item["detector_kind"]),
                    description=item.get("description", ""),
                )
            )
        return parsed

    def generate_mask(self, req: MaskGenerateRequest) -> MaskGenerateResponse:
        record = self.get_image_record(req.image_id)
        img_path = self.storage.get_original_path(record["filename"])
        image_bgr, _ = load_bgr_and_alpha(img_path)
        h, w = image_bgr.shape[:2]

        base_mask = np.zeros((h, w), dtype=np.uint8)
        if req.detection_id:
            with get_db(self.settings.database_path) as conn:
                det_row = conn.execute(
                    "SELECT auto_mask_filename FROM damage_detections WHERE id = ? AND image_id = ?",
                    (req.detection_id, req.image_id),
                ).fetchone()
            if not det_row:
                raise KeyError(f"Detection '{req.detection_id}' not found for image '{req.image_id}'")
            auto_path = self.storage.get_mask_path(det_row["auto_mask_filename"])
            auto_bgr, _ = load_bgr_and_alpha(auto_path)
            base_mask = MaskGenerator.binarize(auto_bgr, (w, h))

        # Apply vector strokes if provided
        if req.add_strokes or req.erase_strokes:
            base_mask = MaskGenerator.from_vector_strokes(
                width=w,
                height=h,
                add_strokes=req.add_strokes,
                add_widths=req.add_widths,
                erase_strokes=req.erase_strokes,
                erase_widths=req.erase_widths,
                base_mask=base_mask,
            )

        # Compose with Fabric.js exported canvas mask if provided
        if req.canvas_mask_base64:
            decoded_canvas = decode_base64_mask(req.canvas_mask_base64)
            canvas_bin = MaskGenerator.binarize(decoded_canvas, (w, h))
            base_mask = MaskGenerator.compose_masks(base_mask, canvas_bin, operation=req.operation)

        final_mask = MaskGenerator.refine_mask(
            base_mask,
            dilation_px=req.dilation_px,
            close_kernel_px=req.close_kernel_px,
        )
        mask_stats = MaskGenerator.compute_stats(final_mask)
        overlay_rgba = MaskGenerator.generate_overlay_rgba(image_bgr, final_mask)
        regions = self._load_detection_regions(req.detection_id)
        severity = self.severity_classifier.classify(final_mask, regions=regions)

        return MaskGenerateResponse(
            image_id=req.image_id,
            mask_base64=array_to_base64_png(final_mask),
            overlay_base64=array_to_base64_png(overlay_rgba),
            mask_stats=mask_stats.to_dict(),
            severity=SeverityReportSchema(**severity.to_dict()),
        )

    def classify_severity(self, req: SeverityClassifyRequest) -> SeverityReportSchema:
        record = self.get_image_record(req.image_id)
        decoded = decode_base64_mask(req.mask_base64)
        mask = MaskGenerator.binarize(decoded, (record["width"], record["height"]))
        regions = self._load_detection_regions(req.detection_id)
        report = self.severity_classifier.classify(mask, regions=regions)
        return SeverityReportSchema(**report.to_dict())

    def save_mask(self, req: SaveMaskRequest) -> SavedMaskResponse:
        record = self.get_image_record(req.image_id)
        img_path = self.storage.get_original_path(record["filename"])
        image_bgr, _ = load_bgr_and_alpha(img_path)
        h, w = image_bgr.shape[:2]

        decoded = decode_base64_mask(req.mask_base64)
        binary_mask = MaskGenerator.binarize(decoded, (w, h))
        mask_stats = MaskGenerator.compute_stats(binary_mask)
        overlay_rgba = MaskGenerator.generate_overlay_rgba(image_bgr, binary_mask)

        regions = self._load_detection_regions(req.detection_id)
        severity = self.severity_classifier.classify(binary_mask, regions=regions)

        mask_id = str(uuid.uuid4())
        mask_filename = f"{mask_id}_mask.png"
        overlay_filename = f"{mask_id}_overlay.png"
        self.storage.save_mask_bytes(mask_filename, encode_png_bytes(binary_mask))
        self.storage.save_mask_bytes(overlay_filename, encode_png_bytes(overlay_rgba))

        created_at = _utc_now()
        with get_db(self.settings.database_path) as conn:
            conn.execute(
                """
                INSERT INTO saved_masks(
                    id, image_id, detection_id, mask_filename, overlay_filename, source_mode,
                    damaged_pixels, coverage_percent, severity_label, severity_score, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mask_id,
                    req.image_id,
                    req.detection_id,
                    mask_filename,
                    overlay_filename,
                    req.source_mode,
                    mask_stats.damaged_pixels,
                    severity.coverage_percent,
                    severity.severity_label.value,
                    severity.severity_score,
                    req.notes.strip(),
                    created_at,
                ),
            )

        return SavedMaskResponse(
            mask_id=mask_id,
            image_id=req.image_id,
            detection_id=req.detection_id,
            mask_filename=mask_filename,
            overlay_filename=overlay_filename,
            mask_url=f"{self.settings.api_v1_prefix}/damage/masks/{mask_id}/file",
            overlay_url=f"{self.settings.api_v1_prefix}/damage/masks/{mask_id}/overlay",
            source_mode=req.source_mode,
            mask_stats=mask_stats.to_dict(),
            severity=SeverityReportSchema(**severity.to_dict()),
            notes=req.notes.strip(),
            created_at=created_at,
        )

    def list_saved_masks(self, image_id: Optional[str] = None) -> List[dict]:
        with get_db(self.settings.database_path) as conn:
            if image_id:
                rows = conn.execute(
                    "SELECT * FROM saved_masks WHERE image_id = ? ORDER BY created_at DESC",
                    (image_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM saved_masks ORDER BY created_at DESC LIMIT 50").fetchall()

        results = []
        for r in rows:
            item = dict(r)
            item["mask_url"] = f"{self.settings.api_v1_prefix}/damage/masks/{r['id']}/file"
            item["overlay_url"] = f"{self.settings.api_v1_prefix}/damage/masks/{r['id']}/overlay"
            results.append(item)
        return results

    def get_saved_mask_record(self, mask_id: str) -> dict:
        with get_db(self.settings.database_path) as conn:
            row = conn.execute("SELECT * FROM saved_masks WHERE id = ?", (mask_id,)).fetchone()
        if not row:
            raise KeyError(f"Saved mask '{mask_id}' not found")
        return dict(row)
