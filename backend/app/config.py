"""Standalone configuration for SonataLab Web Demo."""

from __future__ import annotations

import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
BACKEND_DIR = APP_DIR.parent
WEB_ROOT = BACKEND_DIR.parent
PARENT_REPO = WEB_ROOT.parent

BUNDLED_KNOWLEDGE_DIR = APP_DIR / "knowledge" / "data"
L2_KNOWLEDGE_PATH = BUNDLED_KNOWLEDGE_DIR / "l2_knowledge.json"
CULTURE_KNOWLEDGE_PATH = BUNDLED_KNOWLEDGE_DIR / "instruments_culture.json"
ENRICHMENT_PATH = APP_DIR / "knowledge" / "bilingual_enrichment.json"

WEIGHTS_DIR = Path(
    os.environ.get("MUSIC_WEIGHTS_DIR", str(BACKEND_DIR / "weights" / "m04_mit_ast"))
).resolve()
COUNCIL_WEIGHTS_DIR = Path(
    os.environ.get("MUSIC_COUNCIL_WEIGHTS_DIR", str(BACKEND_DIR / "weights" / "council_v21"))
).resolve()

_default_samples = PARENT_REPO / "dataset" / "standardized"
_bundled_samples = WEB_ROOT / "demo_samples"
if os.environ.get("MUSIC_SAMPLES_DIR"):
    SAMPLES_DIR = Path(os.environ["MUSIC_SAMPLES_DIR"]).resolve()
elif _default_samples.is_dir():
    SAMPLES_DIR = _default_samples.resolve()
else:
    SAMPLES_DIR = _bundled_samples.resolve()

FRONTEND_DIST_DIR = WEB_ROOT / "frontend" / "dist"

SR = 22050
N_FFT = 2048
HOP_LENGTH = 512
MAX_SECONDS = float(os.environ.get("MUSIC_MAX_SECONDS", "10.0"))
MAX_RECOGNIZE_SECONDS = float(os.environ.get("MUSIC_MAX_RECOGNIZE_SECONDS", "600.0"))
# Raised limit to 250 MB so large audio/video files are accepted smoothly when client fallback occurs
MAX_UPLOAD_BYTES = int(os.environ.get("MUSIC_MAX_UPLOAD_BYTES", str(250 * 1024 * 1024)))
RECOGNIZER_KIND = os.environ.get("MUSIC_RECOGNIZER", "council").strip().lower()
ENABLE_1D_BRANCH = os.environ.get("MUSIC_ENABLE_1D", "1").strip() != "0"

CLASSES = (
    "acoustic_guitar",
    "cello",
    "dan_bau",
    "dan_nhi",
    "dan_tranh",
    "dan_ty_ba",
    "flute",
    "piano",
    "sao_truc",
    "saxophone",
    "trumpet",
    "violin",
)

# Accept both audio and video containers — backend extracts ONLY the audio track
ALLOWED_EXTENSIONS = {
    ".wav", ".mp3", ".flac", ".ogg", ".oga", ".m4a", ".aac", ".opus", ".wma",
    ".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi",
}
