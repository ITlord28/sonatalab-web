"""Audio decoding, mono resampling (22,050 Hz), trimming (<= MAX_SECONDS), and validation."""

from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .config import ALLOWED_EXTENSIONS, MAX_SECONDS, MAX_UPLOAD_BYTES, SR


class AudioLoadError(ValueError):
    """Raised when an audio file cannot be read or fails validation."""

    def __init__(self, vi: str, en: str) -> None:
        super().__init__(vi)
        self.message_vi = vi
        self.message_en = en


def _decode_bytes(data: bytes, filename: str | None) -> tuple[np.ndarray, int]:
    if not data:
        raise AudioLoadError("Tệp âm thanh trống.", "The audio file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        raise AudioLoadError(
            f"Tệp vượt quá giới hạn {mb} MB.",
            f"File exceeds the {mb} MB upload limit.",
        )

    ext = Path(filename or "audio.wav").suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise AudioLoadError(
            f"Định dạng '{ext}' chưa được hỗ trợ. Hãy dùng WAV, MP3, FLAC hoặc OGG.",
            f"Unsupported format '{ext}'. Please use WAV, MP3, FLAC, or OGG.",
        )

    try:
        with sf.SoundFile(io.BytesIO(data)) as f:
            sr_in = f.samplerate
            audio = f.read(dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1, dtype=np.float32)
        return np.asarray(audio, dtype=np.float32), int(sr_in)
    except Exception:
        pass

    suffix = ext or ".wav"
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        y, sr_in = librosa.load(tmp_path, sr=None, mono=True)
        return np.asarray(y, dtype=np.float32), int(sr_in)
    except Exception as exc:
        raise AudioLoadError(
            f"Không thể đọc tệp âm thanh ({ext or 'không rõ'}). Tệp có thể bị hỏng hoặc thiếu codec.",
            f"Could not decode the audio file ({ext or 'unknown'}). It may be corrupted or unsupported.",
        ) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def load_audio_segment(
    data: bytes,
    filename: str | None = None,
    start_s: float = 0.0,
    duration_s: float | None = None,
    max_seconds: float = MAX_SECONDS,
) -> tuple[np.ndarray, dict]:
    y_raw, sr_in = _decode_bytes(data, filename)
    if y_raw.size == 0 or not np.isfinite(y_raw).all():
        raise AudioLoadError(
            "Tín hiệu âm thanh trống hoặc chứa giá trị không hợp lệ.",
            "Audio signal is empty or contains non-finite values.",
        )

    original_duration = float(len(y_raw) / sr_in)
    if original_duration < 0.15:
        raise AudioLoadError(
            "Đoạn âm thanh quá ngắn (< 0,15 giây). Hãy dùng đoạn dài hơn.",
            "Audio clip is too short (< 0.15 s). Please provide a longer clip.",
        )

    start_s = max(0.0, float(start_s))
    if start_s >= original_duration - 0.1:
        start_s = 0.0

    req_dur = float(duration_s) if duration_s is not None and duration_s > 0 else max_seconds
    eff_dur = min(req_dur, max_seconds, original_duration - start_s)
    was_trimmed = (original_duration > max_seconds + 1e-3) or (start_s > 1e-3) or (eff_dur < original_duration - 1e-3)

    i0 = int(round(start_s * sr_in))
    i1 = min(len(y_raw), int(round((start_s + eff_dur) * sr_in)))
    segment = y_raw[i0:i1]

    if sr_in != SR:
        segment = librosa.resample(segment, orig_sr=sr_in, target_sr=SR).astype(np.float32)

    if segment.size < int(0.15 * SR):
        raise AudioLoadError(
            "Đoạn được chọn quá ngắn (< 0,15 giây).",
            "Selected segment is too short (< 0.15 s).",
        )

    rms = float(np.sqrt(np.mean(segment ** 2)))
    if rms < 1e-6:
        raise AudioLoadError(
            "Đoạn âm thanh gần như im lặng hoàn toàn. Hãy kiểm tra mic hoặc chọn đoạn có tiếng nhạc.",
            "The audio segment is almost silent. Please check your mic or select an active section.",
        )

    meta = {
        "sr": SR,
        "original_duration_s": round(original_duration, 3),
        "analyzed_start_s": round(start_s, 3),
        "analyzed_duration_s": round(len(segment) / SR, 3),
        "max_seconds": max_seconds,
        "was_trimmed": was_trimmed,
        "filename": filename,
    }
    return segment, meta
