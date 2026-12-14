"""Pitch tracking (pYIN), note naming, and active pitch-band estimation."""

from __future__ import annotations

import librosa
import numpy as np
from scipy.ndimage import median_filter

from ..config import HOP_LENGTH, N_FFT, SR

PITCH_CLASSES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
FMIN_HZ = float(librosa.note_to_hz("C2"))
FMAX_HZ = float(librosa.note_to_hz("C7"))


def midi_to_note_name(midi: int | float) -> str:
    m = int(round(float(midi)))
    pc = PITCH_CLASSES[m % 12]
    octave = (m // 12) - 1
    return f"{pc}{octave}"


def midi_to_vexflow_key(midi: int) -> str:
    pc = PITCH_CLASSES[midi % 12].lower()
    octave = (midi // 12) - 1
    return f"{pc}/{octave}"


def _smooth_contiguous_voiced(midi: np.ndarray, voiced: np.ndarray, size: int = 5) -> np.ndarray:
    smoothed = np.full_like(midi, np.nan, dtype=np.float64)
    idx = np.flatnonzero(voiced & np.isfinite(midi))
    if idx.size == 0:
        return smoothed
    splits = np.where(np.diff(idx) > 1)[0] + 1
    for run in np.split(idx, splits):
        vals = midi[run]
        if vals.size >= 3:
            k = min(size, vals.size if vals.size % 2 == 1 else vals.size - 1)
            smoothed[run] = median_filter(vals, size=max(1, k), mode="nearest")
        else:
            smoothed[run] = vals
    return smoothed


def _estimate_pitch_band(y: np.ndarray, sr: int, n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    n_bins = 60
    cqt = np.abs(
        librosa.cqt(y, sr=sr, hop_length=HOP_LENGTH, fmin=FMIN_HZ, n_bins=n_bins, bins_per_octave=12)
    )
    if cqt.shape[1] < n_frames:
        cqt = np.pad(cqt, ((0, 0), (0, n_frames - cqt.shape[1])), mode="edge")
    else:
        cqt = cqt[:, :n_frames]

    power = cqt ** 2
    low = np.full(n_frames, np.nan, dtype=np.float64)
    high = np.full(n_frames, np.nan, dtype=np.float64)
    max_frame_e = float(np.max(np.sum(power, axis=0))) if power.size else 0.0
    if max_frame_e <= 1e-12:
        return low, high

    midi_bins = np.arange(36, 36 + n_bins, dtype=np.float64)
    thresh = max_frame_e * 1e-3
    for t in range(n_frames):
        col = power[:, t]
        total = float(np.sum(col))
        if total < thresh:
            continue
        peak = float(np.max(col))
        active_bins = np.flatnonzero(col >= peak * 0.12)
        if active_bins.size == 0:
            continue
        weights = col[active_bins]
        cdf = np.cumsum(weights) / np.sum(weights)
        i_lo = int(np.searchsorted(cdf, 0.10))
        i_hi = min(active_bins.size - 1, int(np.searchsorted(cdf, 0.90)))
        low[t] = float(midi_bins[active_bins[i_lo]])
        high[t] = float(midi_bins[active_bins[i_hi]])
    return low, high


def extract_pitch(y: np.ndarray, sr: int = SR, rms: np.ndarray | None = None) -> dict:
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y, fmin=FMIN_HZ, fmax=FMAX_HZ, sr=sr, frame_length=N_FFT, hop_length=HOP_LENGTH, fill_na=np.nan
    )
    n_frames = len(f0)
    times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=HOP_LENGTH)

    if rms is not None:
        rms_aligned = rms[:n_frames] if len(rms) >= n_frames else np.pad(rms, (0, n_frames - len(rms)), mode="edge")
        max_rms = float(np.max(rms_aligned)) if rms_aligned.size else 0.0
        energy_ok = rms_aligned > max(max_rms * 10 ** (-40 / 20), 1e-5)
    else:
        energy_ok = np.ones(n_frames, dtype=bool)

    voiced = np.asarray(voiced_flag, dtype=bool) & np.isfinite(f0) & (f0 > 0) & energy_ok
    f0_clean = np.where(voiced, f0, np.nan)
    midi_raw = np.where(voiced, librosa.hz_to_midi(np.where(voiced, f0_clean, 440.0)), np.nan)
    midi_smooth = _smooth_contiguous_voiced(midi_raw, voiced, size=5)
    f0_smooth = np.where(
        np.isfinite(midi_smooth),
        librosa.midi_to_hz(np.where(np.isfinite(midi_smooth), midi_smooth, 69.0)),
        np.nan,
    )

    valid_f0 = f0_smooth[np.isfinite(f0_smooth)]
    valid_midi = midi_smooth[np.isfinite(midi_smooth)]

    if valid_f0.size >= 3:
        p05_hz, med_hz, p95_hz = np.percentile(valid_f0, [5, 50, 95])
        p05_m, med_m, p95_m = np.percentile(valid_midi, [5, 50, 95])
        pitch_range = {
            "min_hz": round(float(p05_hz), 2),
            "max_hz": round(float(p95_hz), 2),
            "median_hz": round(float(med_hz), 2),
            "min_note": midi_to_note_name(p05_m),
            "max_note": midi_to_note_name(p95_m),
            "median_note": midi_to_note_name(med_m),
            "span_semitones": round(float(max(0.0, p95_m - p05_m)), 2),
        }
    elif valid_f0.size > 0:
        med_hz = float(np.median(valid_f0))
        med_m = float(np.median(valid_midi))
        note = midi_to_note_name(med_m)
        pitch_range = {
            "min_hz": round(med_hz, 2),
            "max_hz": round(med_hz, 2),
            "median_hz": round(med_hz, 2),
            "min_note": note,
            "max_note": note,
            "median_note": note,
            "span_semitones": 0.0,
        }
    else:
        pitch_range = {
            "min_hz": 0.0,
            "max_hz": 0.0,
            "median_hz": 0.0,
            "min_note": None,
            "max_note": None,
            "median_note": None,
            "span_semitones": 0.0,
        }

    pc_weights = np.zeros(12, dtype=np.float64)
    if valid_midi.size > 0:
        probs_valid = np.asarray(voiced_prob, dtype=np.float64)[np.isfinite(midi_smooth)]
        for m, w in zip(valid_midi, probs_valid):
            pc_weights[int(round(m)) % 12] += max(0.05, float(w))
        total_w = float(np.sum(pc_weights))
        if total_w > 0:
            pc_weights /= total_w

    histogram = [{"pitch_class": PITCH_CLASSES[i], "weight": round(float(pc_weights[i]), 4)} for i in range(12)]
    band_low, band_high = _estimate_pitch_band(y, sr, n_frames)

    return {
        "times": times,
        "f0_hz": f0_smooth,
        "midi_raw": midi_raw,
        "midi_smooth": midi_smooth,
        "voiced": voiced,
        "voiced_prob": np.nan_to_num(voiced_prob, nan=0.0).astype(np.float64),
        "voiced_ratio": float(np.mean(voiced)) if n_frames else 0.0,
        "pitch_range": pitch_range,
        "pitch_histogram": histogram,
        "pitch_band_low_midi": band_low,
        "pitch_band_high_midi": band_high,
    }
