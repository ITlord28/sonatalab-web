"""Instrument encyclopedia endpoints (bilingual VI/EN)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from ..config import CLASSES
from ..knowledge.loader import load_instrument_profiles

router = APIRouter(prefix="/api/instruments", tags=["instruments"])


@router.get("")
def list_instruments():
    profiles = load_instrument_profiles()
    return {"instruments": [profiles[cls_id].model_dump() for cls_id in CLASSES]}


@router.get("/{instrument_id}")
def get_instrument(instrument_id: str):
    profiles = load_instrument_profiles()
    if instrument_id not in profiles:
        raise HTTPException(status_code=404, detail="Instrument not found.")
    return profiles[instrument_id].model_dump()
