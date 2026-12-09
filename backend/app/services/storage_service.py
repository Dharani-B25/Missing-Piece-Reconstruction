"""Storage service managing original images, masks, and sample test assets."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from backend.app.core.config import Settings, get_settings
from backend.app.core.security import safe_storage_path


class StorageService:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def save_original(self, filename: str, data: bytes) -> Path:
        target = safe_storage_path(self.settings.original_images_dir, filename)
        target.write_bytes(data)
        return target

    def get_original_path(self, filename: str) -> Path:
        return safe_storage_path(self.settings.original_images_dir, filename)

    def get_sample_path(self, filename: str) -> Path:
        return safe_storage_path(self.settings.samples_dir, filename)

    def save_mask_bytes(self, filename: str, data: bytes) -> Path:
        target = safe_storage_path(self.settings.masks_dir, filename)
        target.write_bytes(data)
        return target

    def get_mask_path(self, filename: str) -> Path:
        return safe_storage_path(self.settings.masks_dir, filename)

    def save_edge_bytes(self, filename: str, data: bytes) -> Path:
        target = safe_storage_path(self.settings.edges_dir, filename)
        target.write_bytes(data)
        return target

    def get_edge_path(self, filename: str) -> Path:
        return safe_storage_path(self.settings.edges_dir, filename)

    def save_reconstruction_bytes(self, filename: str, data: bytes) -> Path:
        target = safe_storage_path(self.settings.reconstructed_dir, filename)
        target.write_bytes(data)
        return target

    def get_reconstruction_path(self, filename: str) -> Path:
        return safe_storage_path(self.settings.reconstructed_dir, filename)

    def delete_file_if_exists(self, base_dir: Path, filename: Optional[str]) -> bool:
        if not filename:
            return False
        try:
            target = safe_storage_path(base_dir, filename)
            if target.exists():
                target.unlink(missing_ok=True)
                return True
        except (ValueError, OSError):
            pass
        return False
