"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from ..config import CLASSES, MAX_SECONDS, SAMPLES_DIR
from ..recognition import get_recognizer

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health():
    rec = get_recognizer()
    return {
        "status": "ok",
        "max_seconds": MAX_SECONDS,
        "classes": list(CLASSES),
        "samples_available": SAMPLES_DIR.is_dir(),
        "recognizer": rec.name,
        "recognizer_configured": rec.name != "none",
    }
