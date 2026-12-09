"""Phase 5-9 Service: Reconstruction, Interactive Review (Preferred/Blend/Touchup) & Evaluation."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import List, Optional

import cv2
import numpy as np

from ai_engine.candidate_generation import CandidateGenerator
from ai_engine.confidence_scoring import HeuristicPlausibilityScorer
from ai_engine.evaluation import QualityEvaluator
from ai_engine.inpainting import generative_configured
from ai_engine.mask_generation import MaskGenerator
from backend.app.core.config import Settings, get_settings
from backend.app.database.db import get_db
from backend.app.schemas.reconstruction import (
    BlendCandidatesRequest,
    EvaluationResponse,
    ReconstructRequest,
    ReconstructionCandidateOut,
    ReconstructResponse,
    TouchupSaveRequest,
)
from backend.app.services.damage_service import DamageService
from backend.app.services.storage_service import StorageService
from backend.app.utils.image_io import (
    array_to_base64_png,
    decode_base64_mask,
    encode_png_bytes,
    load_bgr_and_alpha,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ReconstructionService:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.storage = StorageService(self.settings)
        self.damage_service = DamageService(self.settings)
        self.generator = CandidateGenerator()
        self.scorer = HeuristicPlausibilityScorer()
        self.evaluator = QualityEvaluator()

    def _assert_image_access(self, image_id: str, owner_id: Optional[str]) -> dict:
        record = self.damage_service.get_image_record(image_id)
        if record.get("owner_id") and record["owner_id"] != owner_id:
            raise PermissionError("You do not have access to this image")
        return record

    def _get_rec_record(self, rec_id: str, owner_id: Optional[str]) -> dict:
        with get_db(self.settings.database_path) as conn:
            row = conn.execute("SELECT * FROM reconstructions WHERE id = ?", (rec_id,)).fetchone()
        if not row:
            raise KeyError(f"Reconstruction '{rec_id}' not found")
        rec = dict(row)
        if rec.get("owner_id") and rec["owner_id"] != owner_id:
            raise PermissionError("You do not have access to this reconstruction")
        return rec

    def _to_out(self, row: dict) -> ReconstructionCandidateOut:
        params = json.loads(row["parameters_json"]) if isinstance(row["parameters_json"], str) else row["parameters_json"]
        return ReconstructionCandidateOut(
            id=row["id"],
            image_id=row["image_id"],
            project_id=row.get("project_id"),
            method=row["method"],
            explanation=row["explanation"],
            parameters=params,
            heuristic_score=round(float(row["heuristic_score"]), 4),
            boundary_continuity=round(float(row["boundary_continuity"]), 4),
            is_learned_confidence=bool(row["is_learned_confidence"]),
            score_disclaimer=(
                "Heuristic boundary-continuity & mask-area score (NOT a learned plausibility probability)."
            ),
            is_generative_ai=bool(row["is_generative_ai"]),
            is_preferred=bool(row["is_preferred"]),
            parent_reconstruction_id=row.get("parent_reconstruction_id"),
            image_url=f"{self.settings.api_v1_prefix}/reconstruct/{row['id']}/file",
            mask_url=f"{self.settings.api_v1_prefix}/reconstruct/{row['id']}/mask",
            created_at=row["created_at"],
        )

    def reconstruct(self, req: ReconstructRequest, owner_id: Optional[str] = None) -> ReconstructResponse:
        img_rec = self._assert_image_access(req.image_id, owner_id)
        img_path = self.storage.get_original_path(img_rec["filename"])
        image_bgr, _ = load_bgr_and_alpha(img_path)
        h, w = image_bgr.shape[:2]

        decoded_mask = decode_base64_mask(req.mask_base64)
        binary_mask = MaskGenerator.binarize(decoded_mask, (w, h))
        if not np.any(binary_mask):
            raise ValueError("Draw or detect a non-empty damage mask before reconstructing.")

        candidates, structural_ctx = self.generator.generate(
            image_bgr=image_bgr,
            mask=binary_mask,
            count=req.candidates,
            prompt=req.prompt,
            use_structural_guidance=req.use_structural_guidance,
            min_canny=req.min_canny,
            max_canny=req.max_canny,
            blur_kernel_size=req.blur_kernel_size,
        )

        # Save shared mask snapshot for this reconstruction batch
        batch_mask_name = f"{uuid.uuid4()}_recon_mask.png"
        self.storage.save_mask_bytes(batch_mask_name, encode_png_bytes(binary_mask))

        # Large missing region check
        eval_preview = self.evaluator.evaluate(candidates[0].image_bgr, binary_mask, ground_truth_bgr=None)

        out_list: List[ReconstructionCandidateOut] = []
        created_at = _utc_now()
        project_id = req.project_id or img_rec.get("project_id")

        with get_db(self.settings.database_path) as conn:
            for cand in candidates:
                rid = str(uuid.uuid4())
                out_name = f"{rid}_restored.png"
                self.storage.save_reconstruction_bytes(out_name, encode_png_bytes(cand.image_bgr))
                score_res = self.scorer.score(image_bgr, cand.image_bgr, binary_mask)

                conn.execute(
                    """
                    INSERT INTO reconstructions(
                        id, image_id, project_id, owner_id, mask_filename, output_filename,
                        method, explanation, parameters_json, heuristic_score, boundary_continuity,
                        is_learned_confidence, is_generative_ai, is_preferred, parent_reconstruction_id,
                        prompt, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rid,
                        req.image_id,
                        project_id,
                        owner_id,
                        batch_mask_name,
                        out_name,
                        cand.method,
                        cand.explanation,
                        json.dumps(cand.parameters),
                        score_res.score,
                        score_res.boundary_continuity,
                        0,
                        1 if cand.is_generative_ai else 0,
                        0,
                        None,
                        req.prompt.strip(),
                        created_at,
                    ),
                )
                row = conn.execute("SELECT * FROM reconstructions WHERE id = ?", (rid,)).fetchone()
                out_list.append(self._to_out(dict(row)))

            if project_id:
                conn.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (created_at, project_id))

        engine_mode = (
            "Stable Diffusion Inpainting (Optional AI)"
            if any(c.is_generative_ai for c in candidates)
            else "OpenCV Classical & Structure-Guided Fallbacks"
        )
        return ReconstructResponse(
            image_id=req.image_id,
            engine_mode=engine_mode,
            candidates=out_list,
            structural_summary={
                "edge_propagation": structural_ctx["edge_propagation"],
                "texture_analysis": structural_ctx["texture_analysis"],
            },
            structure_overlay_base64=array_to_base64_png(structural_ctx["structure_overlay_rgba"]),
            large_region_check=eval_preview.to_dict(),
        )

    def list_reconstructions(self, image_id: str, owner_id: Optional[str] = None) -> List[ReconstructionCandidateOut]:
        self._assert_image_access(image_id, owner_id)
        with get_db(self.settings.database_path) as conn:
            rows = conn.execute(
                "SELECT * FROM reconstructions WHERE image_id = ? ORDER BY is_preferred DESC, created_at DESC LIMIT 40",
                (image_id,),
            ).fetchall()
        return [self._to_out(dict(r)) for r in rows]

    def set_preferred(self, rec_id: str, owner_id: Optional[str] = None) -> ReconstructionCandidateOut:
        rec = self._get_rec_record(rec_id, owner_id)
        with get_db(self.settings.database_path) as conn:
            conn.execute("UPDATE reconstructions SET is_preferred = 0 WHERE image_id = ?", (rec["image_id"],))
            conn.execute("UPDATE reconstructions SET is_preferred = 1 WHERE id = ?", (rec_id,))
            if rec.get("project_id"):
                conn.execute(
                    "UPDATE projects SET preferred_reconstruction_id = ?, updated_at = ? WHERE id = ?",
                    (rec_id, _utc_now(), rec["project_id"]),
                )
            updated = conn.execute("SELECT * FROM reconstructions WHERE id = ?", (rec_id,)).fetchone()
        return self._to_out(dict(updated))

    def blend_candidates(self, req: BlendCandidatesRequest, owner_id: Optional[str] = None) -> ReconstructionCandidateOut:
        img_rec = self._assert_image_access(req.image_id, owner_id)
        rec_a = self._get_rec_record(req.candidate_a_id, owner_id)
        rec_b = self._get_rec_record(req.candidate_b_id, owner_id)
        if rec_a["image_id"] != req.image_id or rec_b["image_id"] != req.image_id:
            raise ValueError("Both candidates must belong to the same image")

        img_a, _ = load_bgr_and_alpha(self.storage.get_reconstruction_path(rec_a["output_filename"]))
        img_b, _ = load_bgr_and_alpha(self.storage.get_reconstruction_path(rec_b["output_filename"]))
        orig_bgr, _ = load_bgr_and_alpha(self.storage.get_original_path(img_rec["filename"]))
        mask_arr, _ = load_bgr_and_alpha(self.storage.get_mask_path(rec_a["mask_filename"]))
        mask_bin = MaskGenerator.binarize(mask_arr, (orig_bgr.shape[1], orig_bgr.shape[0]))

        if req.region_mask_base64:
            reg_raw = decode_base64_mask(req.region_mask_base64)
            reg_bin = MaskGenerator.binarize(reg_raw, (orig_bgr.shape[1], orig_bgr.shape[0]))
            weight_b = cv2.GaussianBlur(reg_bin.astype(np.float32) / 255.0, (0, 0), 2.5) * float(req.alpha)
            blended = img_a.astype(np.float32) * (1.0 - weight_b[:, :, None]) + img_b.astype(np.float32) * weight_b[:, :, None]
            blended = np.clip(blended, 0, 255).astype(np.uint8)
        else:
            blended = cv2.addWeighted(img_a, 1.0 - float(req.alpha), img_b, float(req.alpha), 0)

        rid = str(uuid.uuid4())
        out_name = f"{rid}_blended.png"
        self.storage.save_reconstruction_bytes(out_name, encode_png_bytes(blended))
        score_res = self.scorer.score(orig_bgr, blended, mask_bin)
        created_at = _utc_now()
        params = {
            "candidate_a_id": rec_a["id"],
            "candidate_b_id": rec_b["id"],
            "alpha": float(req.alpha),
            "region_masked": bool(req.region_mask_base64),
        }

        with get_db(self.settings.database_path) as conn:
            conn.execute(
                """
                INSERT INTO reconstructions(
                    id, image_id, project_id, owner_id, mask_filename, output_filename,
                    method, explanation, parameters_json, heuristic_score, boundary_continuity,
                    is_learned_confidence, is_generative_ai, is_preferred, parent_reconstruction_id,
                    prompt, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    req.image_id,
                    rec_a.get("project_id"),
                    owner_id,
                    rec_a["mask_filename"],
                    out_name,
                    "Candidate Region Blend",
                    f"Blended '{rec_a['method']}' and '{rec_b['method']}' (alpha={req.alpha:.2f}).",
                    json.dumps(params),
                    score_res.score,
                    score_res.boundary_continuity,
                    0,
                    0,
                    0,
                    rec_a["id"],
                    "",
                    created_at,
                ),
            )
            row = conn.execute("SELECT * FROM reconstructions WHERE id = ?", (rid,)).fetchone()
        return self._to_out(dict(row))

    def save_touchup(self, req: TouchupSaveRequest, owner_id: Optional[str] = None) -> ReconstructionCandidateOut:
        img_rec = self._assert_image_access(req.image_id, owner_id)
        base_rec = self._get_rec_record(req.base_reconstruction_id, owner_id)
        orig_bgr, _ = load_bgr_and_alpha(self.storage.get_original_path(img_rec["filename"]))
        h, w = orig_bgr.shape[:2]

        decoded = decode_base64_mask(req.touched_image_base64)
        if decoded.ndim == 2:
            touched_bgr = cv2.cvtColor(decoded, cv2.COLOR_GRAY2BGR)
        elif decoded.shape[2] == 4:
            touched_bgr = decoded[:, :, :3].copy()
        else:
            touched_bgr = decoded[:, :, :3].copy()

        if touched_bgr.shape[:2] != (h, w):
            touched_bgr = cv2.resize(touched_bgr, (w, h), interpolation=cv2.INTER_CUBIC)

        mask_arr, _ = load_bgr_and_alpha(self.storage.get_mask_path(base_rec["mask_filename"]))
        mask_bin = MaskGenerator.binarize(mask_arr, (w, h))
        score_res = self.scorer.score(orig_bgr, touched_bgr, mask_bin)

        rid = str(uuid.uuid4())
        out_name = f"{rid}_touchup.png"
        self.storage.save_reconstruction_bytes(out_name, encode_png_bytes(touched_bgr))
        created_at = _utc_now()
        params = {"base_reconstruction_id": base_rec["id"], "notes": req.notes.strip()}

        with get_db(self.settings.database_path) as conn:
            conn.execute(
                """
                INSERT INTO reconstructions(
                    id, image_id, project_id, owner_id, mask_filename, output_filename,
                    method, explanation, parameters_json, heuristic_score, boundary_continuity,
                    is_learned_confidence, is_generative_ai, is_preferred, parent_reconstruction_id,
                    prompt, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    req.image_id,
                    base_rec.get("project_id"),
                    owner_id,
                    base_rec["mask_filename"],
                    out_name,
                    "Manual Touch-Up Edit",
                    f"Manual brush touch-up applied on top of '{base_rec['method']}'.",
                    json.dumps(params),
                    score_res.score,
                    score_res.boundary_continuity,
                    0,
                    0,
                    1,
                    base_rec["id"],
                    req.notes.strip(),
                    created_at,
                ),
            )
            conn.execute(
                "UPDATE reconstructions SET is_preferred = 0 WHERE image_id = ? AND id != ?",
                (req.image_id, rid),
            )
            row = conn.execute("SELECT * FROM reconstructions WHERE id = ?", (rid,)).fetchone()
        return self._to_out(dict(row))

    def evaluate_quality(
        self,
        rec_id: str,
        ground_truth_bytes: Optional[bytes] = None,
        owner_id: Optional[str] = None,
    ) -> EvaluationResponse:
        rec = self._get_rec_record(rec_id, owner_id)
        restored_bgr, _ = load_bgr_and_alpha(self.storage.get_reconstruction_path(rec["output_filename"]))
        mask_arr, _ = load_bgr_and_alpha(self.storage.get_mask_path(rec["mask_filename"]))
        mask_bin = MaskGenerator.binarize(mask_arr, (restored_bgr.shape[1], restored_bgr.shape[0]))

        gt_bgr = None
        if ground_truth_bytes:
            arr = np.frombuffer(ground_truth_bytes, dtype=np.uint8)
            gt_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if gt_bgr is None:
                raise ValueError("Invalid ground-truth image file")

        report = self.evaluator.evaluate(restored_bgr, mask_bin, ground_truth_bgr=gt_bgr)
        eval_id = str(uuid.uuid4())
        created_at = _utc_now()

        with get_db(self.settings.database_path) as conn:
            conn.execute(
                """
                INSERT INTO quality_evaluations(
                    id, reconstruction_id, ground_truth_available, psnr_db, ssim, masked_psnr_db,
                    mask_coverage_percent, largest_region_percent, is_large_missing_region,
                    limitations_note, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eval_id,
                    rec_id,
                    1 if report.ground_truth_available else 0,
                    report.psnr_db,
                    report.ssim,
                    report.masked_psnr_db,
                    report.mask_coverage_percent,
                    report.largest_region_percent,
                    1 if report.is_large_missing_region else 0,
                    report.limitations_note,
                    created_at,
                ),
            )

        return EvaluationResponse(
            reconstruction_id=rec_id,
            ground_truth_available=report.ground_truth_available,
            psnr_db=round(report.psnr_db, 3) if report.psnr_db is not None else None,
            ssim=round(report.ssim, 4) if report.ssim is not None else None,
            masked_psnr_db=round(report.masked_psnr_db, 3) if report.masked_psnr_db is not None else None,
            mask_coverage_percent=round(report.mask_coverage_percent, 3),
            largest_region_percent=round(report.largest_region_percent, 3),
            is_large_missing_region=report.is_large_missing_region,
            limitations_note=report.limitations_note,
        )
