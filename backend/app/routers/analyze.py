"""Audio analysis and MIDI download endpoints."""

from __future__ import annotations

from collections import OrderedDict
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from ..analysis.pipeline import run_full_analysis
from ..audio_io import AudioLoadError, load_audio_segment
from ..config import CLASSES, MAX_RECOGNIZE_SECONDS, MAX_SECONDS, SAMPLES_DIR, SR
from ..export.midi import build_midi_bytes
from ..recognition import get_recognizer
from ..schemas import AnalysisResult, RecognizeResponse

router = APIRouter(prefix="/api", tags=["analyze"])

_MIDI_CACHE: OrderedDict[str, tuple[bytes, str]] = OrderedDict()
_MAX_CACHE = 20


def _cache_midi(analysis_id: str, midi_bytes: bytes, base_name: str) -> None:
    _MIDI_CACHE[analysis_id] = (midi_bytes, base_name)
    _MIDI_CACHE.move_to_end(analysis_id)
    while len(_MIDI_CACHE) > _MAX_CACHE:
        _MIDI_CACHE.popitem(last=False)


def _safe_download_name(filename: str | None) -> str:
    stem = (filename or "transcription").rsplit(".", 1)[0]
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stem).strip("_")
    return f"{cleaned or 'transcription'}.mid"


@router.post("/analyze", response_model=AnalysisResult)
async def analyze_audio(
    file: UploadFile = File(...),
    start_s: float = Form(0.0),
    duration_s: float | None = Form(None),
    mode: Literal["auto", "mono", "poly"] = Form("auto"),
):
    raw = await file.read()
    try:
        y, meta = load_audio_segment(
            data=raw,
            filename=file.filename,
            start_s=start_s,
            duration_s=duration_s,
            max_seconds=MAX_SECONDS,
        )
    except AudioLoadError as exc:
        raise HTTPException(
            status_code=400,
            detail={"message_vi": exc.message_vi, "message_en": exc.message_en},
        ) from exc

    result = run_full_analysis(y, meta, mode=mode)
    midi_bytes = build_midi_bytes(result)
    _cache_midi(result.analysis_id, midi_bytes, _safe_download_name(file.filename))
    return result


@router.post("/analyze-sample", response_model=AnalysisResult)
def analyze_sample(
    cls_id: str = Form(...),
    filename: str = Form(...),
    start_s: float = Form(0.0),
    duration_s: float | None = Form(None),
    mode: Literal["auto", "mono", "poly"] = Form("auto"),
):
    if cls_id not in CLASSES or "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(
            status_code=400,
            detail={"message_vi": "Mẫu âm thanh không hợp lệ.", "message_en": "Invalid sample."},
        )
    target = (SAMPLES_DIR / cls_id / filename).resolve()
    if not target.is_file():
        raise HTTPException(
            status_code=404,
            detail={"message_vi": "Không tìm thấy tệp mẫu.", "message_en": "Sample file not found."},
        )

    try:
        y, meta = load_audio_segment(
            data=target.read_bytes(),
            filename=filename,
            start_s=start_s,
            duration_s=duration_s,
            max_seconds=MAX_SECONDS,
        )
    except AudioLoadError as exc:
        raise HTTPException(
            status_code=400,
            detail={"message_vi": exc.message_vi, "message_en": exc.message_en},
        ) from exc

    result = run_full_analysis(y, meta, mode=mode)
    midi_bytes = build_midi_bytes(result)
    _cache_midi(result.analysis_id, midi_bytes, _safe_download_name(f"{cls_id}_{filename}"))
    return result


@router.post("/recognize", response_model=RecognizeResponse)
async def recognize_audio(
    file: UploadFile = File(...),
    start_s: float = Form(0.0),
    duration_s: float | None = Form(None),
):
    raw = await file.read()
    try:
        y, meta = load_audio_segment(
            data=raw,
            filename=file.filename,
            start_s=start_s,
            duration_s=duration_s,
            max_seconds=MAX_RECOGNIZE_SECONDS,
        )
    except AudioLoadError as exc:
        raise HTTPException(
            status_code=400,
            detail={"message_vi": exc.message_vi, "message_en": exc.message_en},
        ) from exc

    recognition = get_recognizer().recognize(y, SR)
    return RecognizeResponse(audio=meta, recognition=recognition)


@router.post("/recognize-sample", response_model=RecognizeResponse)
def recognize_sample(
    cls_id: str = Form(...),
    filename: str = Form(...),
    start_s: float = Form(0.0),
    duration_s: float | None = Form(None),
):
    if cls_id not in CLASSES or "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(
            status_code=400,
            detail={"message_vi": "Mẫu âm thanh không hợp lệ.", "message_en": "Invalid sample."},
        )
    target = (SAMPLES_DIR / cls_id / filename).resolve()
    if not target.is_file():
        raise HTTPException(
            status_code=404,
            detail={"message_vi": "Không tìm thấy tệp mẫu.", "message_en": "Sample file not found."},
        )

    try:
        y, meta = load_audio_segment(
            data=target.read_bytes(),
            filename=filename,
            start_s=start_s,
            duration_s=duration_s,
            max_seconds=MAX_RECOGNIZE_SECONDS,
        )
    except AudioLoadError as exc:
        raise HTTPException(
            status_code=400,
            detail={"message_vi": exc.message_vi, "message_en": exc.message_en},
        ) from exc

    recognition = get_recognizer().recognize(y, SR)
    return RecognizeResponse(audio=meta, recognition=recognition)


@router.get("/analyses/{analysis_id}/midi")
def download_midi(analysis_id: str):
    item = _MIDI_CACHE.get(analysis_id)
    if item is None:
        raise HTTPException(
            status_code=404,
            detail={
                "message_vi": "Không tìm thấy bản MIDI (phiên phân tích đã hết hạn). Hãy phân tích lại.",
                "message_en": "MIDI file not found (analysis session expired). Please re-run analysis.",
            },
        )
    midi_bytes, dl_name = item
    return Response(
        content=midi_bytes,
        media_type="audio/midi",
        headers={"Content-Disposition": f'attachment; filename="{dl_name}"'},
    )
