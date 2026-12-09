"""Application configuration loaded from backend/.env and environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
load_dotenv(BACKEND_DIR / ".env")

DEV_SECRET_PLACEHOLDER = "local-dev-secret-change-in-production"


def _resolve_path(raw: str, default_rel: Path) -> Path:
    if not raw:
        return default_rel.resolve()
    p = Path(raw)
    if p.is_absolute():
        return p
    return (BACKEND_DIR / p).resolve()


@dataclass(frozen=True)
class Settings:
    app_name: str
    app_env: str
    api_v1_prefix: str
    secret_key: str
    enforce_auth: bool
    retention_days: int
    storage_dir: Path
    original_images_dir: Path
    samples_dir: Path
    masks_dir: Path
    reconstructed_dir: Path
    exports_dir: Path
    edges_dir: Path
    database_path: Path
    max_upload_mb: int
    max_image_pixels: int
    detector_mode: str
    dl_model_path: Path
    cors_origins: List[str]


def get_settings() -> Settings:
    app_env = os.getenv("APP_ENV", "development").strip().lower()
    secret_key = os.getenv("SECRET_KEY", DEV_SECRET_PLACEHOLDER)
    enforce_default = "true" if app_env == "production" else "false"
    enforce_auth = os.getenv("ENFORCE_AUTH", enforce_default).strip().lower() in {"1", "true", "yes"}
    retention_days = max(0, int(os.getenv("RETENTION_DAYS", "0")))

    storage_dir = _resolve_path(os.getenv("STORAGE_DIR", "../storage"), PROJECT_ROOT / "storage")
    db_path = _resolve_path(
        os.getenv("DATABASE_URL", "../storage/phase3_damage.sqlite3"),
        storage_dir / "phase3_damage.sqlite3",
    )
    dl_model_path = _resolve_path(
        os.getenv("DL_MODEL_PATH", "../ai_engine/model_weights/damage_seg.onnx"),
        PROJECT_ROOT / "ai_engine" / "model_weights" / "damage_seg.onnx",
    )
    cors_raw = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000",
    )
    cors_origins = [o.strip() for o in cors_raw.split(",") if o.strip()]

    settings = Settings(
        app_name=os.getenv("APP_NAME", "AI Missing Piece Reconstruction"),
        app_env=app_env,
        api_v1_prefix=os.getenv("API_V1_PREFIX", "/api/v1"),
        secret_key=secret_key,
        enforce_auth=enforce_auth,
        retention_days=retention_days,
        storage_dir=storage_dir,
        original_images_dir=storage_dir / "original_images",
        samples_dir=storage_dir / "original_images" / "samples",
        masks_dir=storage_dir / "masks",
        reconstructed_dir=storage_dir / "reconstructed_images",
        exports_dir=storage_dir / "exports",
        edges_dir=storage_dir / "exports" / "edges",
        database_path=db_path,
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "25")),
        max_image_pixels=int(os.getenv("MAX_IMAGE_PIXELS", "40000000")),
        detector_mode=os.getenv("DETECTOR_MODE", "auto"),
        dl_model_path=dl_model_path,
        cors_origins=cors_origins,
    )

    for directory in (
        settings.storage_dir,
        settings.original_images_dir,
        settings.samples_dir,
        settings.masks_dir,
        settings.reconstructed_dir,
        settings.exports_dir,
        settings.edges_dir,
        settings.database_path.parent,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    return settings


def validate_production_security(settings: Settings) -> None:
    """Reject insecure development secrets when APP_ENV=production."""
    if settings.app_env == "production":
        if settings.secret_key == DEV_SECRET_PLACEHOLDER or len(settings.secret_key) < 32:
            raise RuntimeError(
                "Production startup blocked: set a unique SECRET_KEY (>= 32 chars) in environment variables."
            )
