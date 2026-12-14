"""FastAPI application entry point (also serves built frontend/dist in local demo mode)."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import FRONTEND_DIST_DIR
from .routers import analyze, health, instruments, samples

app = FastAPI(
    title="SonataLab — Audio Analysis & Instrument Studio",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:8010",
        "http://127.0.0.1:8010",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(analyze.router)
app.include_router(instruments.router)
app.include_router(samples.router)


def _mount_frontend(application: FastAPI, dist_dir: Path) -> None:
    if not (dist_dir / "index.html").is_file():
        return

    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        application.mount("/assets", StaticFiles(directory=assets_dir), name="assets")
    images_dir = dist_dir / "images"
    if images_dir.is_dir():
        application.mount("/images", StaticFiles(directory=images_dir), name="images")

    @application.get("/{full_path:path}")
    def spa_fallback(full_path: str):
        candidate = (dist_dir / full_path).resolve()
        if full_path and candidate.is_file() and str(candidate).startswith(str(dist_dir.resolve())):
            return FileResponse(candidate)
        return FileResponse(dist_dir / "index.html")


_mount_frontend(app, FRONTEND_DIST_DIR)
