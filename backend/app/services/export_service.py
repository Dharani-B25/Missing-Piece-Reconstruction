"""Export service: High-resolution PNG/TIFF export and PDF before/after restoration reports."""
from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from textwrap import wrap
from typing import Optional

from PIL import Image

from backend.app.core.config import Settings, get_settings
from backend.app.database.db import get_db
from backend.app.services.reconstruction_service import ReconstructionService
from backend.app.services.storage_service import StorageService


class ExportService:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.storage = StorageService(self.settings)
        self.recon_service = ReconstructionService(self.settings)

    def export_image(self, rec_id: str, fmt: str = "png", owner_id: Optional[str] = None) -> tuple[bytes, str, str]:
        rec = self.recon_service._get_rec_record(rec_id, owner_id)
        out_path = self.storage.get_reconstruction_path(rec["output_filename"])
        if not out_path.exists():
            raise FileNotFoundError("Reconstructed image file not found")

        fmt_clean = fmt.lower().strip()
        if fmt_clean not in {"png", "tiff", "tif"}:
            raise ValueError("Export format must be PNG or TIFF")

        pil_fmt = "TIFF" if fmt_clean in {"tiff", "tif"} else "PNG"
        ext = "tiff" if pil_fmt == "TIFF" else "png"
        media_type = "image/tiff" if pil_fmt == "TIFF" else "image/png"

        with Image.open(out_path) as im:
            buf = io.BytesIO()
            im.save(buf, format=pil_fmt, dpi=(300, 300))

        return buf.getvalue(), media_type, f"restoration-{rec_id[:8]}.{ext}"

    def generate_pdf_report(self, rec_id: str, owner_id: Optional[str] = None) -> bytes:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.utils import ImageReader
        from reportlab.pdfgen import canvas

        rec = self.recon_service._get_rec_record(rec_id, owner_id)
        img_rec = self.recon_service.damage_service.get_image_record(rec["image_id"])

        orig_path = self.storage.get_original_path(img_rec["filename"])
        mask_path = self.storage.get_mask_path(rec["mask_filename"])
        after_path = self.storage.get_reconstruction_path(rec["output_filename"])

        with get_db(self.settings.database_path) as conn:
            eval_row = conn.execute(
                "SELECT * FROM quality_evaluations WHERE reconstruction_id = ? ORDER BY created_at DESC LIMIT 1",
                (rec_id,),
            ).fetchone()
            proj_row = (
                conn.execute("SELECT title, description FROM projects WHERE id = ?", (rec["project_id"],)).fetchone()
                if rec.get("project_id")
                else None
            )

        buf = io.BytesIO()
        pdf = canvas.Canvas(buf, pagesize=letter)
        pdf.setTitle("Missing Piece Reconstruction Report")

        pdf.setFont("Helvetica-Bold", 17)
        pdf.drawString(50, 750, "Missing Piece Reconstruction Report")
        pdf.setFont("Helvetica", 9.5)
        pdf.drawString(50, 734, f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")

        y = 706
        params = json.loads(rec["parameters_json"]) if rec["parameters_json"] else {}
        param_summary = ", ".join(f"{k}={v}" for k, v in params.items()) or "default"

        details = [
            f"Image: {img_rec['original_name']} ({img_rec['width']}x{img_rec['height']} px)",
            *([f"Project: {proj_row['title']}"] if proj_row else []),
            f"Reconstruction ID: {rec_id}",
            f"Method: {rec['method']}",
            f"Parameters: {param_summary}",
            f"Explanation: {rec['explanation']}",
            f"Heuristic Boundary/Area Score: {rec['heuristic_score']:.2%} (NOT a learned plausibility score)",
        ]
        if eval_row:
            if eval_row["ground_truth_available"]:
                details.append(
                    f"Quality Metrics (Ground Truth Provided): PSNR = {eval_row['psnr_db']:.2f} dB | "
                    f"SSIM = {eval_row['ssim']:.4f}"
                    + (f" | Masked PSNR = {eval_row['masked_psnr_db']:.2f} dB" if eval_row["masked_psnr_db"] is not None else "")
                )
            else:
                details.append("Quality Metrics: Ground truth unavailable — PSNR/SSIM not computed (visual review only).")
            details.append(
                f"Mask Coverage: {eval_row['mask_coverage_percent']:.2f}% "
                f"(Largest region: {eval_row['largest_region_percent']:.2f}%)"
            )
        else:
            details.append("Quality Metrics: Ground truth unavailable — PSNR/SSIM not computed (visual review only).")

        pdf.setFont("Helvetica", 10)
        for item in details:
            for line in wrap(item, width=92) or [""]:
                pdf.drawString(50, y, line)
                y -= 14

        img_top = min(y - 24, 460)
        has_mask = mask_path.exists()
        pdf.setFont("Helvetica-Bold", 9.5)
        if has_mask:
            pdf.drawString(50, img_top, "BEFORE (ORIGINAL)")
            pdf.drawString(225, img_top, "REPAIR MASK")
            pdf.drawString(400, img_top, "AFTER (RECONSTRUCTED)")
            box_y = img_top - 175
            pdf.drawImage(ImageReader(str(orig_path)), 50, box_y, width=160, height=160, preserveAspectRatio=True, anchor="c", mask="auto")
            pdf.drawImage(ImageReader(str(mask_path)), 225, box_y, width=160, height=160, preserveAspectRatio=True, anchor="c", mask="auto")
            pdf.drawImage(ImageReader(str(after_path)), 400, box_y, width=160, height=160, preserveAspectRatio=True, anchor="c", mask="auto")
        else:
            pdf.drawString(50, img_top, "BEFORE (ORIGINAL)")
            pdf.drawString(320, img_top, "AFTER (RECONSTRUCTED)")
            box_y = img_top - 205
            pdf.drawImage(ImageReader(str(orig_path)), 50, box_y, width=240, height=190, preserveAspectRatio=True, anchor="c", mask="auto")
            pdf.drawImage(ImageReader(str(after_path)), 320, box_y, width=240, height=190, preserveAspectRatio=True, anchor="c", mask="auto")

        pdf.save()
        return buf.getvalue()
