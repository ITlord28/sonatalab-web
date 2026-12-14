"""End-to-end audio analysis orchestrator."""

from __future__ import annotations

import uuid
from typing import Literal

import numpy as np

from ..config import HOP_LENGTH, SR
from ..recognition import get_recognizer
from ..schemas import AnalysisResult
from .dynamics import extract_dynamics
from .l2_features import extract_l2_windows
from .notes import quantize_to_score, segment_notes
from .pitch import extract_pitch
from .polyphony import analyze_polyphony_and_chords
from .rhythm import extract_rhythm
from .spectral import extract_spectral


def _align_list(arr: np.ndarray, n: int, decimals: int = 3) -> list[float]:
    sub = arr[:n] if len(arr) >= n else np.pad(arr, (0, n - len(arr)), mode="edge")
    return [round(float(x), decimals) for x in sub]


def _align_optional(arr: np.ndarray, n: int, decimals: int = 2) -> list[float | None]:
    sub = arr[:n] if len(arr) >= n else np.pad(arr, (0, n - len(arr)), constant_values=np.nan)
    return [round(float(x), decimals) if np.isfinite(x) else None for x in sub]


def run_full_analysis(
    y: np.ndarray,
    audio_meta: dict,
    mode: Literal["auto", "mono", "poly"] = "auto",
) -> AnalysisResult:
    dynamics = extract_dynamics(y)
    rhythm = extract_rhythm(y, dynamics["rms"], dynamics["active"], sr=SR)
    pitch = extract_pitch(y, sr=SR, rms=dynamics["rms"])
    poly = analyze_polyphony_and_chords(y, dynamics["active"], sr=SR)
    spectral = extract_spectral(y, sr=SR, chroma_cqt=poly["chroma_cqt"])
    l2_windows = extract_l2_windows(y)

    if mode == "mono":
        effective_mode: Literal["monophonic", "polyphonic"] = "monophonic"
    elif mode == "poly":
        effective_mode = "polyphonic"
    else:
        effective_mode = poly["detected_mode"]

    notes = segment_notes(
        times=pitch["times"],
        midi_smooth=pitch["midi_smooth"],
        midi_raw=pitch["midi_raw"],
        voiced=pitch["voiced"],
        rms_db=dynamics["rms_db"],
        onset_frames=rhythm["onset_frames"],
    )
    chords = poly["chords"]

    score = quantize_to_score(
        mode=effective_mode,
        notes=notes,
        chords=chords,
        tempo_bpm=rhythm["tempo_bpm"],
        total_duration_s=audio_meta["analyzed_duration_s"],
    )

    dominant_note = pitch["pitch_range"]["median_note"]
    if notes:
        by_note: dict[str, float] = {}
        for nt in notes:
            by_note[nt["name"]] = by_note.get(nt["name"], 0.0) + nt["duration_s"]
        dominant_note = max(by_note.items(), key=lambda kv: kv[1])[0]

    n_frames = len(pitch["times"])
    frames = {
        "hop_s": round(HOP_LENGTH / SR, 5),
        "times": [round(float(t), 4) for t in pitch["times"]],
        "f0_hz": _align_optional(pitch["f0_hz"], n_frames, decimals=2),
        "midi": _align_optional(pitch["midi_smooth"], n_frames, decimals=2),
        "voiced_prob": _align_list(pitch["voiced_prob"], n_frames, decimals=3),
        "rms_db": _align_list(dynamics["rms_db"], n_frames, decimals=2),
        "onset_strength": _align_list(rhythm["onset_strength"], n_frames, decimals=3),
        "centroid_hz": _align_list(spectral["centroid_hz"], n_frames, decimals=1),
        "bandwidth_hz": _align_list(spectral["bandwidth_hz"], n_frames, decimals=1),
        "rolloff_hz": _align_list(spectral["rolloff_hz"], n_frames, decimals=1),
        "flatness": _align_list(spectral["flatness"], n_frames, decimals=4),
        "zcr": _align_list(spectral["zcr"], n_frames, decimals=4),
        "pitch_band_low_midi": _align_optional(pitch["pitch_band_low_midi"], n_frames, decimals=1),
        "pitch_band_high_midi": _align_optional(pitch["pitch_band_high_midi"], n_frames, decimals=1),
    }

    recognizer = get_recognizer()
    recognition = recognizer.recognize(y, SR)
    analysis_id = uuid.uuid4().hex[:12]

    return AnalysisResult(
        analysis_id=analysis_id,
        audio=audio_meta,
        summary={
            "requested_mode": mode,
            "effective_mode": effective_mode,
            "polyphony_score": poly["polyphony_score"],
            "dominant_note": dominant_note,
            "dominant_chord": poly["dominant_chord"],
            "pitch_range": pitch["pitch_range"],
            "tempo_bpm": rhythm["tempo_bpm"],
            "dynamic_label": dynamics["dynamic_label"],
            "dynamic_range_db": dynamics["dynamic_range_db"],
            "note_count": len(notes),
            "chord_count": len(chords),
            "onset_count": len(rhythm["onsets_s"]),
            "voiced_ratio": round(pitch["voiced_ratio"], 3),
        },
        frames=frames,
        notes=notes,
        chords=chords,
        pitch_histogram=pitch["pitch_histogram"],
        rhythm={
            "tempo_bpm": rhythm["tempo_bpm"],
            "onsets_s": rhythm["onsets_s"],
            "beats_s": rhythm["beats_s"],
            "ioi_s": rhythm["ioi_s"],
            "active_duration_s": rhythm["active_duration_s"],
            "event_duration_median_s": rhythm["event_duration_median_s"],
            "event_duration_max_s": rhythm["event_duration_max_s"],
            "attack_time_median_s": rhythm["attack_time_median_s"],
            "inter_onset_median_s": rhythm["inter_onset_median_s"],
        },
        score=score,
        spectral=spectral["spectral_maps"],
        l2_windows=l2_windows,
        recognition=recognition,
        midi_url=f"/api/analyses/{analysis_id}/midi",
    )
