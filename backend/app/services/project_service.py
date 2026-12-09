"""Project ownership, version history, admin analytics, and configurable retention cleanup."""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from backend.app.core.config import Settings, get_settings
from backend.app.database.db import get_db
from backend.app.schemas.auth_projects import ProjectOut, RetentionCleanupResponse
from backend.app.services.storage_service import StorageService


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ProjectService:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.storage = StorageService(self.settings)

    def create_project(self, owner_id: str, title: str, description: str = "") -> ProjectOut:
        pid = str(uuid.uuid4())
        now = _utc_now()
        clean_title = title.strip() or "Untitled Restoration"
        clean_desc = description.strip()
        with get_db(self.settings.database_path) as conn:
            conn.execute(
                """
                INSERT INTO projects(id, owner_id, title, description, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (pid, owner_id, clean_title, clean_desc, now, now),
            )
        return ProjectOut(
            id=pid,
            owner_id=owner_id,
            title=clean_title,
            description=clean_desc,
            primary_image_id=None,
            preferred_reconstruction_id=None,
            reconstruction_count=0,
            created_at=now,
            updated_at=now,
        )

    def list_projects(self, owner_id: str) -> List[ProjectOut]:
        with get_db(self.settings.database_path) as conn:
            rows = conn.execute(
                """
                SELECT p.*, (SELECT COUNT(*) FROM reconstructions r WHERE r.project_id = p.id) AS rec_count
                FROM projects p
                WHERE p.owner_id = ?
                ORDER BY p.updated_at DESC
                """,
                (owner_id,),
            ).fetchall()
        return [
            ProjectOut(
                id=r["id"],
                owner_id=r["owner_id"],
                title=r["title"],
                description=r["description"],
                primary_image_id=r["primary_image_id"],
                preferred_reconstruction_id=r["preferred_reconstruction_id"],
                reconstruction_count=r["rec_count"],
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    def get_owned_project(self, project_id: str, owner_id: str) -> ProjectOut:
        with get_db(self.settings.database_path) as conn:
            r = conn.execute(
                """
                SELECT p.*, (SELECT COUNT(*) FROM reconstructions r WHERE r.project_id = p.id) AS rec_count
                FROM projects p
                WHERE p.id = ? AND p.owner_id = ?
                """,
                (project_id, owner_id),
            ).fetchone()
        if not r:
            raise KeyError("Project not found")
        return ProjectOut(
            id=r["id"],
            owner_id=r["owner_id"],
            title=r["title"],
            description=r["description"],
            primary_image_id=r["primary_image_id"],
            preferred_reconstruction_id=r["preferred_reconstruction_id"],
            reconstruction_count=r["rec_count"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
        )

    def delete_project(self, project_id: str, owner_id: str) -> int:
        """Delete a user-owned project and purge all associated files on disk."""
        self.get_owned_project(project_id, owner_id)
        deleted_files = 0
        with get_db(self.settings.database_path) as conn:
            img_rows = conn.execute(
                "SELECT id, filename FROM uploaded_images WHERE project_id = ? AND owner_id = ?",
                (project_id, owner_id),
            ).fetchall()
            img_ids = [r["id"] for r in img_rows]

            if img_ids:
                placeholders = ",".join("?" for _ in img_ids)
                for row in conn.execute(
                    f"SELECT auto_mask_filename FROM damage_detections WHERE image_id IN ({placeholders})", img_ids
                ).fetchall():
                    if self.storage.delete_file_if_exists(self.settings.masks_dir, row["auto_mask_filename"]):
                        deleted_files += 1

                for row in conn.execute(
                    f"SELECT mask_filename, overlay_filename FROM saved_masks WHERE image_id IN ({placeholders})", img_ids
                ).fetchall():
                    if self.storage.delete_file_if_exists(self.settings.masks_dir, row["mask_filename"]):
                        deleted_files += 1
                    if self.storage.delete_file_if_exists(self.settings.masks_dir, row["overlay_filename"]):
                        deleted_files += 1

                for row in conn.execute(
                    f"SELECT edge_filename FROM edge_detections WHERE image_id IN ({placeholders})", img_ids
                ).fetchall():
                    if self.storage.delete_file_if_exists(self.settings.edges_dir, row["edge_filename"]):
                        deleted_files += 1

                for row in conn.execute(
                    f"SELECT mask_filename, output_filename FROM reconstructions WHERE image_id IN ({placeholders})",
                    img_ids,
                ).fetchall():
                    if self.storage.delete_file_if_exists(self.settings.masks_dir, row["mask_filename"]):
                        deleted_files += 1
                    if self.storage.delete_file_if_exists(self.settings.reconstructed_dir, row["output_filename"]):
                        deleted_files += 1

                for row in img_rows:
                    if self.storage.delete_file_if_exists(self.settings.original_images_dir, row["filename"]):
                        deleted_files += 1

                conn.execute(f"DELETE FROM uploaded_images WHERE id IN ({placeholders})", img_ids)

            conn.execute("DELETE FROM projects WHERE id = ? AND owner_id = ?", (project_id, owner_id))
        return deleted_files

    def purge_expired_records(self, retention_days: Optional[int] = None) -> RetentionCleanupResponse:
        days = self.settings.retention_days if retention_days is None else retention_days
        if days <= 0:
            return RetentionCleanupResponse(
                retention_days=days, deleted_projects=0, deleted_orphan_images=0, deleted_files=0
            )

        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        deleted_projects = 0
        deleted_orphans = 0
        deleted_files = 0

        with get_db(self.settings.database_path) as conn:
            old_projects = conn.execute(
                "SELECT id, owner_id FROM projects WHERE updated_at < ?", (cutoff,)
            ).fetchall()

        for proj in old_projects:
            deleted_files += self.delete_project(proj["id"], proj["owner_id"])
            deleted_projects += 1

        with get_db(self.settings.database_path) as conn:
            orphan_imgs = conn.execute(
                "SELECT id, filename FROM uploaded_images WHERE project_id IS NULL AND created_at < ?",
                (cutoff,),
            ).fetchall()
            for img in orphan_imgs:
                if self.storage.delete_file_if_exists(self.settings.original_images_dir, img["filename"]):
                    deleted_files += 1
                conn.execute("DELETE FROM uploaded_images WHERE id = ?", (img["id"],))
                deleted_orphans += 1

        return RetentionCleanupResponse(
            retention_days=days,
            deleted_projects=deleted_projects,
            deleted_orphan_images=deleted_orphans,
            deleted_files=deleted_files,
        )

    def admin_analytics(self) -> dict:
        with get_db(self.settings.database_path) as conn:
            users_n = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            projects_n = conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
            images_n = conn.execute("SELECT COUNT(*) FROM uploaded_images").fetchone()[0]
            recs_n = conn.execute("SELECT COUNT(*) FROM reconstructions").fetchone()[0]
            avg_score = conn.execute("SELECT AVG(heuristic_score) FROM reconstructions").fetchone()[0]
        return {
            "users": users_n,
            "projects": projects_n,
            "uploaded_images": images_n,
            "reconstructions": recs_n,
            "average_heuristic_score": round(float(avg_score or 0.0), 3),
            "retention_days": self.settings.retention_days,
            "note": "Average score reflects a deterministic mask/boundary heuristic, not learned model confidence.",
        }
