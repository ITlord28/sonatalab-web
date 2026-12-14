"""Memory-efficient audio/video decoding: extracts ONLY the requested audio slice (<= MAX_SECONDS)."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .config import ALLOWED_EXTENSIONS, MAX_SECONDS, MAX_UPLOAD_BYTES, SR


class AudioLoadError(ValueError):
    """Raised when a media file cannot be read or fails validation."""

    def __init__(self, vi: str, en: str) -> None:
        super().__init__(vi)
        self.message_vi = vi
        self.message_en = en


def _try_soundfile_slice(
    data: bytes, start_s: float, req_dur: float
) -> tuple[np.ndarray, int, float] | None:
    """Seek & read ONLY the requested slice from WAV/FLAC/OGG/MP3 without loading whole file."""
    try:
        with sf.SoundFile(io.BytesIO(data)) as f:
            sr_in = int(f.samplerate)
            total_frames = int(len(f))
            if sr_in <= 0 or total_frames <= 0:
                return None
            orig_dur = total_frames / sr_in
            s0 = max(0.0, start_s) if start_s < orig_dur - 0.1 else 0.0
            i0 = int(round(s0 * sr_in))
            n_read = min(total_frames - i0, int(round(req_dur * sr_in)))
            if n_read <= 0:
                return None
            f.seek(i0)
            audio = f.read(frames=n_read, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1, dtype=np.float32)
        return np.asarray(audio, dtype=np.float32), sr_in, orig_dur
    except Exception:
        return None


def _try_ffmpeg_extract(
    tmp_path: str, start_s: float, req_dur: float
) -> tuple[np.ndarray, int, float] | None:
    """Use ffmpeg (if installed) to strip video & extract ONLY mono 22,050 Hz slice."""
    if not shutil.which("ffmpeg"):
        return None
    try:
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{max(0.0, start_s):.3f}",
            "-t",
            f"{req_dur:.3f}",
            "-i",
            tmp_path,
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(SR),
            "-f",
            "wav",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=30, check=False)
        if proc.returncode != 0 or not proc.stdout:
            return None
        with sf.SoundFile(io.BytesIO(proc.stdout)) as f:
            audio = f.read(dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1, dtype=np.float32)
        y = np.asarray(audio, dtype=np.float32)
        if y.size == 0:
            return None
        return y, SR, max(start_s + len(y) / SR, len(y) / SR)
    except Exception:
        return None


def _try_macos_afconvert(
    tmp_path: str, start_s: float, req_dur: float
) -> tuple[np.ndarray, int, float] | None:
    """macOS built-in audio extractor for MP4/MOV/M4A/AAC when ffmpeg is not installed."""
    if sys.platform != "darwin" or not shutil.which("afconvert"):
        return None
    wav_out = tmp_path + "_extracted.wav"
    try:
        cmd = [
            "afconvert",
            "-f",
            "WAVE",
            "-d",
            f"LEI16@{SR}",
            "-c",
            "1",
            tmp_path,
            wav_out,
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=30, check=False)
        if proc.returncode != 0 or not os.path.isfile(wav_out):
            return None
        with sf.SoundFile(wav_out) as f:
            sr_in = int(f.samplerate)
            total_frames = int(len(f))
            orig_dur = total_frames / sr_in
            s0 = max(0.0, start_s) if start_s < orig_dur - 0.1 else 0.0
            i0 = int(round(s0 * sr_in))
            n_read = min(total_frames - i0, int(round(req_dur * sr_in)))
            f.seek(i0)
            audio = f.read(frames=n_read, dtype="float32", always_2d=False)
        return np.asarray(audio, dtype=np.float32), sr_in, orig_dur
    except Exception:
        return None
    finally:
        if os.path.exists(wav_out):
            try:
                os.unlink(wav_out)
            except OSError:
                pass


def load_audio_segment(
    data: bytes,
    filename: str | None = None,
    start_s: float = 0.0,
    duration_s: float | None = None,
    max_seconds: float = MAX_SECONDS,
) -> tuple[np.ndarray, dict]:
    """Extract ONLY the audio slice [start_s, start_s + duration_s] <= max_seconds at SR mono."""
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
            f"Định dạng '{ext}' chưa được hỗ trợ. Hãy dùng tệp âm thanh hoặc video phổ biến (WAV, MP3, M4A, MP4, MOV, FLAC, OGG).",
            f"Unsupported format '{ext}'. Please use common audio or video files (WAV, MP3, M4A, MP4, MOV, FLAC, OGG).",
        )

    start_s = max(0.0, float(start_s))
    req_dur = min(
        float(duration_s) if duration_s is not None and duration_s > 0 else max_seconds,
        max_seconds,
    )

    decoded = _try_soundfile_slice(data, start_s, req_dur)

    if decoded is None:
        suffix = ext or ".wav"
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(data)
                tmp_path = tmp.name

            decoded = _try_ffmpeg_extract(tmp_path, start_s, req_dur)
            if decoded is None:
                decoded = _try_macos_afconvert(tmp_path, start_s, req_dur)
            if decoded is None:
                y_lib, sr_in = librosa.load(tmp_path, sr=SR, mono=True, offset=start_s, duration=req_dur)
                if y_lib.size == 0 and start_s > 0:
                    start_s = 0.0
                    y_lib, sr_in = librosa.load(tmp_path, sr=SR, mono=True, offset=0.0, duration=req_dur)
                decoded = (np.asarray(y_lib, dtype=np.float32), int(sr_in), max(start_s + len(y_lib) / sr_in, len(y_lib) / sr_in))
        except Exception as exc:
            raise AudioLoadError(
                f"Không thể tách âm thanh từ tệp ({ext or 'không rõ'}). Tệp có thể bị hỏng hoặc thiếu codec.",
                f"Could not extract audio from this file ({ext or 'unknown'}). It may be corrupted or unsupported.",
            ) from exc
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    segment, sr_in, original_duration = decoded
    if segment.size == 0 or not np.isfinite(segment).all():
        raise AudioLoadError(
            "Tín hiệu âm thanh trống hoặc chứa giá trị không hợp lệ.",
            "Audio signal is empty or contains non-finite values.",
        )

    if sr_in != SR:
        segment = librosa.resample(segment, orig_sr=sr_in, target_sr=SR).astype(np.float32)

    if len(segment) > int(round(max_seconds * SR)):
        segment = segment[: int(round(max_seconds * SR))]

    analyzed_dur = float(len(segment) / SR)
    if analyzed_dur < 0.15:
        raise AudioLoadError(
            "Đoạn âm thanh quá ngắn (< 0,15 giây). Hãy chọn đoạn dài hơn.",
            "Audio clip is too short (< 0.15 s). Please provide a longer clip.",
        )

    rms = float(np.sqrt(np.mean(segment ** 2)))
    if rms < 1e-6:
        raise AudioLoadError(
            "Đoạn âm thanh gần như im lặng hoàn toàn. Hãy kiểm tra mic hoặc chọn đoạn có tiếng nhạc.",
            "The audio segment is almost silent. Please check your mic or select an active section.",
        )

    effective_start = start_s if start_s < original_duration - 0.1 else 0.0
    was_trimmed = (
        (original_duration > max_seconds + 0.05)
        or (effective_start > 1e-3)
        or (analyzed_dur < original_duration - 0.05)
    )

    meta = {
        "sr": SR,
        "original_duration_s": round(original_duration, 3),
        "analyzed_start_s": round(effective_start, 3),
        "analyzed_duration_s": round(analyzed_dur, 3),
        "max_seconds": max_seconds,
        "was_trimmed": was_trimmed,
        "filename": filename,
    }
    return segment, meta
