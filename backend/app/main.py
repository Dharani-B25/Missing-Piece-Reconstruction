"""FastAPI entry point for AI Missing Piece Reconstruction (Phase 3)."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.app.api.routes_damage import router as damage_router
from backend.app.api.routes_images import router as images_router
from backend.app.api.routes_structural import router as structural_router
from backend.app.core.config import get_settings
from backend.app.database.db import init_db
from backend.app.services.damage_service import DamageService

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db(settings.database_path)
    yield


app = FastAPI(
    title=settings.app_name,
    version="0.3.0-phase3",
    description="Phase 3: Damage Region Identification (OpenCV multi-branch detection, Fabric.js manual mask editing, and severity classification).",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(images_router, prefix=settings.api_v1_prefix)
app.include_router(damage_router, prefix=settings.api_v1_prefix)
app.include_router(structural_router, prefix=settings.api_v1_prefix)


@app.get("/api/health")
def health():
    status = DamageService(settings).pipeline_status()
    return {
        "status": "ok",
        "phase": "Phase 4 (Task 1) - Edge Detection & Phase 3 Damage Identification",
        "pipeline": status,
    }


# Serve built React frontend if dist exists (useful for production / Docker / single-port preview)
FRONTEND_DIST = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            return JSONResponse({"detail": "Not found"}, status_code=404)
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
