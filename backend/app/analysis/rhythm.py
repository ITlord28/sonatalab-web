"""Onset detection, tempo/beat tracking, IOI, and L2-aligned duration statistics."""

from __future__ import annotations

import librosa
import numpy as np

from ..config import HOP_LENGTH, SR


def extract_rhythm(y: np.ndarray, rms: np.ndarray, active: np.ndarray, sr: int = SR) -> dict:
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP_LENGTH).astype(np.float64)
    n_frames = len(onset_env)
    frame_s = HOP_LENGTH / sr
    duration_s = len(y) / sr

    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env, sr=sr, hop_length=HOP_LENGTH, backtrack=True
    )
    onsets_s = librosa.frames_to_time(onset_frames, sr=sr, hop_length=HOP_LENGTH).astype(np.float64)

    try:
        tempo_raw, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env, sr=sr, hop_length=HOP_LENGTH
        )
        tempo_bpm = float(np.atleast_1d(tempo_raw)[0])
        if not np.isfinite(tempo_bpm) or tempo_bpm <= 20.0 or tempo_bpm > 260.0:
            tempo_bpm = 96.0
        beats_s = librosa.frames_to_time(beat_frames, sr=sr, hop_length=HOP_LENGTH).astype(np.float64)
    except Exception:
        tempo_bpm = 96.0
        beats_s = np.array([], dtype=np.float64)

    ioi_s = np.diff(onsets_s) if onsets_s.size > 1 else np.array([], dtype=np.float64)

    act = active[:n_frames] if len(active) >= n_frames else np.pad(active, (0, n_frames - len(active)))
    rms_al = rms[:n_frames] if len(rms) >= n_frames else np.pad(rms, (0, n_frames - len(rms)))
    changes = np.diff(np.pad(act.astype(np.int8), 1))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)

    event_lengths: list[float] = []
    attacks: list[float] = []
    for st, en in zip(starts, ends):
        splits = onset_frames[(onset_frames > st) & (onset_frames < en)]
        bounds = [int(st), *[int(s) for s in splits], int(en)]
        for left, right in zip(bounds[:-1], bounds[1:]):
            if right > left:
                event_lengths.append((right - left) * frame_s)
                attacks.append(int(np.argmax(rms_al[left:right])) * frame_s)

    active_duration_s = min(duration_s, float(np.count_nonzero(act)) * frame_s)

    return {
        "onset_strength": onset_env,
        "onset_frames": onset_frames,
        "onsets_s": [round(float(x), 3) for x in onsets_s],
        "beats_s": [round(float(x), 3) for x in beats_s],
        "ioi_s": [round(float(x), 3) for x in ioi_s],
        "tempo_bpm": round(tempo_bpm, 1),
        "active_duration_s": round(active_duration_s, 3),
        "event_duration_median_s": round(float(np.median(event_lengths)), 3) if event_lengths else 0.0,
        "event_duration_max_s": round(min(duration_s, max(event_lengths, default=0.0)), 3),
        "attack_time_median_s": round(float(np.median(attacks)), 3) if attacks else 0.0,
        "inter_onset_median_s": round(float(np.median(ioi_s)), 3) if ioi_s.size else 0.0,
    }
