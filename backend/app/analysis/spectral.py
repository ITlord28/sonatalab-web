"""Spectral features (Mel-spectrogram, Chromagram, MFCC, and frame-level timbre curves)."""

from __future__ import annotations

import base64

import librosa
import numpy as np

from ..config import HOP_LENGTH, N_FFT, SR
from .pitch import PITCH_CLASSES

MAX_HEATMAP_COLS = 300


def _downsample_matrix(mat: np.ndarray, times: np.ndarray, max_cols: int = MAX_HEATMAP_COLS) -> tuple[np.ndarray, list[float]]:
    n_rows, n_cols = mat.shape
    if n_cols <= max_cols:
        return mat, [round(float(t), 3) for t in times]
    edges = np.linspace(0, n_cols, max_cols + 1, dtype=int)
    out = np.empty((n_rows, max_cols), dtype=np.float32)
    t_out: list[float] = []
    for i in range(max_cols):
        a, b = edges[i], max(edges[i] + 1, edges[i + 1])
        out[:, i] = np.mean(mat[:, a:b], axis=1)
        t_out.append(round(float(np.mean(times[a:b])), 3))
    return out, t_out


def _encode_heatmap(
    mat: np.ndarray,
    times: np.ndarray,
    vmin: float,
    vmax: float,
    y_labels: list[str] | None = None,
) -> dict:
    ds, t_out = _downsample_matrix(mat, times)
    span = max(vmax - vmin, 1e-6)
    norm = np.clip((ds - vmin) / span, 0.0, 1.0)
    u8 = np.rint(norm * 255.0).astype(np.uint8)
    b64 = base64.b64encode(u8.tobytes()).decode("ascii")
    return {
        "shape": [int(u8.shape[0]), int(u8.shape[1])],
        "times_s": t_out,
        "values_b64": b64,
        "vmin": round(float(vmin), 2),
        "vmax": round(float(vmax), 2),
        "y_labels": y_labels or [],
    }


def extract_spectral(y: np.ndarray, sr: int = SR, chroma_cqt: np.ndarray | None = None) -> dict:
    stft_mag = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH))
    n_frames = stft_mag.shape[1]
    times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=HOP_LENGTH)

    mel_power = librosa.feature.melspectrogram(
        S=stft_mag ** 2, sr=sr, n_fft=N_FFT, n_mels=128, fmin=20, fmax=sr / 2
    )
    mel_db = np.clip(librosa.power_to_db(mel_power, ref=np.max), -80.0, 0.0)
    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=20)

    if chroma_cqt is None:
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP_LENGTH)
    else:
        chroma = (
            chroma_cqt[:, :n_frames]
            if chroma_cqt.shape[1] >= n_frames
            else np.pad(chroma_cqt, ((0, 0), (0, n_frames - chroma_cqt.shape[1])), mode="edge")
        )

    centroid = librosa.feature.spectral_centroid(S=stft_mag, sr=sr)[0].astype(np.float64)
    bandwidth = librosa.feature.spectral_bandwidth(S=stft_mag, sr=sr)[0].astype(np.float64)
    rolloff = librosa.feature.spectral_rolloff(S=stft_mag, sr=sr)[0].astype(np.float64)
    flatness = librosa.feature.spectral_flatness(S=stft_mag)[0].astype(np.float64)
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP_LENGTH)[0].astype(np.float64)

    mel_freqs = librosa.mel_frequencies(n_mels=128, fmin=20, fmax=sr / 2)
    mel_y_labels = [f"{int(round(f))} Hz" for f in mel_freqs]
    mfcc_y_labels = [f"MFCC {i + 1}" for i in range(20)]

    mfcc_lo = float(np.percentile(mfcc, 2))
    mfcc_hi = float(np.percentile(mfcc, 98))
    if mfcc_hi - mfcc_lo < 1.0:
        mfcc_lo, mfcc_hi = -50.0, 50.0

    return {
        "centroid_hz": centroid,
        "bandwidth_hz": bandwidth,
        "rolloff_hz": rolloff,
        "flatness": flatness,
        "zcr": zcr,
        "spectral_maps": {
            "mel": _encode_heatmap(mel_db, times, -80.0, 0.0, mel_y_labels),
            "chroma": _encode_heatmap(chroma, times, 0.0, 1.0, list(PITCH_CLASSES)),
            "mfcc": _encode_heatmap(mfcc, times, mfcc_lo, mfcc_hi, mfcc_y_labels),
        },
    }
