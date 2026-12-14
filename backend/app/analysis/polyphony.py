"""Polyphony detection and 24-template chord estimation (Major & Minor triads)."""

from __future__ import annotations

import librosa
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from ..config import HOP_LENGTH, SR
from .pitch import PITCH_CLASSES


def _build_chord_templates() -> tuple[list[str], list[int], list[list[int]], np.ndarray]:
    symbols: list[str] = []
    roots: list[int] = []
    intervals_list: list[list[int]] = []
    templates: list[np.ndarray] = []

    maj_base = np.zeros(12, dtype=np.float64)
    maj_base[[0, 4, 7]] = [1.0, 0.85, 0.90]
    maj_base /= np.linalg.norm(maj_base)

    min_base = np.zeros(12, dtype=np.float64)
    min_base[[0, 3, 7]] = [1.0, 0.85, 0.90]
    min_base /= np.linalg.norm(min_base)

    for r in range(12):
        symbols.append(f"{PITCH_CLASSES[r]}")
        roots.append(r)
        intervals_list.append([0, 4, 7])
        templates.append(np.roll(maj_base, r))

        symbols.append(f"{PITCH_CLASSES[r]}m")
        roots.append(r)
        intervals_list.append([0, 3, 7])
        templates.append(np.roll(min_base, r))

    return symbols, roots, intervals_list, np.vstack(templates)


CHORD_SYMBOLS, CHORD_ROOTS, CHORD_INTERVALS, CHORD_TEMPLATES = _build_chord_templates()


def _chord_voicing_midi(root_pc: int, intervals: list[int]) -> list[int]:
    base = 48 + root_pc
    if base > 57:
        base -= 12
    return [base + iv for iv in intervals]


def analyze_polyphony_and_chords(
    y: np.ndarray,
    active: np.ndarray,
    sr: int = SR,
    chroma_cqt: np.ndarray | None = None,
) -> dict:
    if chroma_cqt is None:
        chroma_cqt = librosa.feature.chroma_cqt(
            y=y, sr=sr, hop_length=HOP_LENGTH, bins_per_octave=36
        )
    chroma = np.asarray(chroma_cqt, dtype=np.float64)
    n_frames = chroma.shape[1]
    frame_s = HOP_LENGTH / sr
    act = active[:n_frames] if len(active) >= n_frames else np.pad(active, (0, n_frames - len(active)))

    active_idx = np.flatnonzero(act)
    if active_idx.size > 0:
        sub = chroma[:, active_idx]
        peaks = np.max(sub, axis=0, keepdims=True)
        norm = np.divide(sub, np.maximum(peaks, 1e-8))
        strong_pcs = np.sum(norm >= 0.52, axis=0)
        col_sum = np.sum(sub, axis=0, keepdims=True)
        p = np.divide(sub, np.maximum(col_sum, 1e-8))
        entropy = -np.sum(p * np.log2(np.maximum(p, 1e-12)), axis=0) / np.log2(12.0)

        med_pcs = float(np.median(strong_pcs))
        p75_pcs = float(np.percentile(strong_pcs, 75))
        med_ent = float(np.median(entropy))

        pcs_score = np.clip((0.6 * med_pcs + 0.4 * p75_pcs - 1.35) / 1.45, 0.0, 1.0)
        ent_score = np.clip((med_ent - 0.35) / 0.45, 0.0, 1.0)
        polyphony_score = float(np.clip(0.75 * pcs_score + 0.25 * ent_score, 0.0, 1.0))
    else:
        polyphony_score = 0.0

    detected_mode = "polyphonic" if polyphony_score >= 0.45 else "monophonic"

    win_frames = max(3, int(round(0.35 / frame_s)))
    if win_frames % 2 == 0:
        win_frames += 1
    chroma_smooth = uniform_filter1d(chroma, size=win_frames, axis=1, mode="nearest")

    norms = np.linalg.norm(chroma_smooth, axis=0, keepdims=True)
    chroma_unit = np.divide(chroma_smooth, np.maximum(norms, 1e-8))
    scores = CHORD_TEMPLATES @ chroma_unit

    best_idx = np.argmax(scores, axis=0)
    best_conf = scores[best_idx, np.arange(n_frames)]

    med_k = max(5, int(round(0.30 / frame_s)))
    if med_k % 2 == 0:
        med_k += 1
    if n_frames >= med_k:
        best_idx = median_filter(best_idx, size=med_k, mode="nearest")

    chords: list[dict] = []
    min_chord_s = 0.22
    t = 0
    while t < n_frames:
        if not act[t] or best_conf[t] < 0.50:
            t += 1
            continue
        cid = int(best_idx[t])
        start_f = t
        while t < n_frames and act[t] and int(best_idx[t]) == cid and best_conf[t] >= 0.45:
            t += 1
        end_f = t
        dur = (end_f - start_f) * frame_s
        if dur < min_chord_s:
            continue
        conf = float(np.mean(scores[cid, start_f:end_f]))
        root_pc = CHORD_ROOTS[cid]
        voicing = _chord_voicing_midi(root_pc, CHORD_INTERVALS[cid])
        chords.append(
            {
                "start_s": round(start_f * frame_s, 3),
                "end_s": round(end_f * frame_s, 3),
                "duration_s": round(dur, 3),
                "symbol": CHORD_SYMBOLS[cid],
                "root_midi": voicing[0],
                "notes_midi": voicing,
                "confidence": round(float(np.clip(conf, 0.0, 1.0)), 3),
            }
        )

    merged: list[dict] = []
    for ch in chords:
        if merged and merged[-1]["symbol"] == ch["symbol"] and (ch["start_s"] - merged[-1]["end_s"]) < 0.12:
            prev = merged[-1]
            prev["end_s"] = ch["end_s"]
            prev["duration_s"] = round(prev["end_s"] - prev["start_s"], 3)
            prev["confidence"] = round(0.5 * (prev["confidence"] + ch["confidence"]), 3)
        else:
            merged.append(ch)

    dominant_chord = None
    if merged:
        by_sym: dict[str, float] = {}
        for ch in merged:
            by_sym[ch["symbol"]] = by_sym.get(ch["symbol"], 0.0) + ch["duration_s"]
        dominant_chord = max(by_sym.items(), key=lambda kv: kv[1])[0]

    return {
        "detected_mode": detected_mode,
        "polyphony_score": round(polyphony_score, 3),
        "chords": merged,
        "dominant_chord": dominant_chord,
        "chroma_cqt": chroma,
    }
