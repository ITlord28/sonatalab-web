"""Sample audio listing and streaming."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from ..config import CLASSES, SAMPLES_DIR
from ..knowledge.loader import list_class_samples, load_instrument_profiles

router = APIRouter(prefix="/api/samples", tags=["samples"])


@router.get("")
def get_all_samples():
    profiles = load_instrument_profiles()
    groups = []
    for cls_id in CLASSES:
        prof = profiles[cls_id]
        groups.append(
            {
                "id": cls_id,
                "name": prof.name.model_dump(),
                "play_mode": prof.play_mode,
                "samples": [s.model_dump() for s in list_class_samples(cls_id, limit=8)],
            }
        )
    return {"groups": groups}


@router.get("/{cls_id}/{filename}")
def stream_sample(cls_id: str, filename: str):
    if cls_id not in CLASSES:
        raise HTTPException(status_code=404, detail="Unknown instrument class.")
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    target = (SAMPLES_DIR / cls_id / filename).resolve()
    base = (SAMPLES_DIR / cls_id).resolve()
    if not str(target).startswith(str(base)) or not target.is_file():
        raise HTTPException(status_code=404, detail="Sample file not found.")
    return FileResponse(target, media_type="audio/wav", filename=filename)
