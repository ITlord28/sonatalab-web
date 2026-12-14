"""Loudness / dynamics analysis (RMS in dBFS and musical dynamic markings pp..ff)."""

from __future__ import annotations

import librosa
import numpy as np

from ..config import HOP_LENGTH, N_FFT


def db_to_dynamic_label(db_val: float) -> str:
    if db_val < -38.0:
        return "pp"
    if db_val < -31.0:
        return "p"
    if db_val < -25.0:
        return "mp"
    if db_val < -18.0:
        return "mf"
    if db_val < -11.0:
        return "f"
    return "ff"


def extract_dynamics(y: np.ndarray) -> dict:
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP_LENGTH)[0].astype(np.float64)
    rms_db = librosa.amplitude_to_db(np.maximum(rms, 1e-6), ref=1.0).astype(np.float64)
    rms_db = np.clip(rms_db, -80.0, 0.0)

    max_rms = float(np.max(rms)) if rms.size else 0.0
    active = (rms > max_rms * 10 ** (-28 / 20)) & (rms > 1e-5)
    active_db = rms_db[active] if np.any(active) else rms_db

    rep_db = float(np.percentile(active_db, 75)) if active_db.size else -60.0
    dyn_range = float(np.percentile(active_db, 95) - np.percentile(active_db, 10)) if active_db.size >= 3 else 0.0

    return {
        "rms": rms,
        "rms_db": rms_db,
        "active": active,
        "dynamic_label": db_to_dynamic_label(rep_db),
        "dynamic_range_db": round(max(0.0, dyn_range), 2),
        "representative_db": round(rep_db, 2),
    }
