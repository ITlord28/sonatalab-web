"""Monophonic note segmentation (with glide & vibrato flags) and VexFlow score quantization."""

from __future__ import annotations

import numpy as np

from ..config import HOP_LENGTH, SR
from .pitch import midi_to_note_name, midi_to_vexflow_key

TICK_TO_VEX = (
    (16, "w"),
    (12, "hd"),
    (8, "h"),
    (6, "qd"),
    (4, "q"),
    (3, "8d"),
    (2, "8"),
    (1, "16"),
)


def _detect_vibrato(midi_seg: np.ndarray, frame_s: float) -> bool:
    finite = midi_seg[np.isfinite(midi_seg)]
    dur_s = finite.size * frame_s
    if finite.size < 12 or dur_s < 0.25:
        return False
    x = np.arange(finite.size, dtype=np.float64)
    poly = np.polyfit(x, finite, 1)
    residual_cents = (finite - np.polyval(poly, x)) * 100.0
    if float(np.std(residual_cents)) < 12.0:
        return False

    windowed = residual_cents * np.hanning(residual_cents.size)
    spec = np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(residual_cents.size, d=frame_s)
    vib_band = (freqs >= 3.8) & (freqs <= 8.5)
    if not np.any(vib_band):
        return False
    scale = 2.0 / max(float(np.sum(np.hanning(residual_cents.size))), 1e-6)
    peak_cents = float(np.max(spec[vib_band])) * scale
    band_energy = float(np.sum(spec[vib_band] ** 2))
    total_energy = float(np.sum(spec[1:] ** 2)) + 1e-9
    return peak_cents >= 18.0 and (band_energy / total_energy) >= 0.30


def _rms_db_to_velocity(peak_db: float) -> int:
    norm = (peak_db + 48.0) / 42.0
    return int(round(36 + float(np.clip(norm, 0.0, 1.0)) * 84))


def segment_notes(
    times: np.ndarray,
    midi_smooth: np.ndarray,
    midi_raw: np.ndarray,
    voiced: np.ndarray,
    rms_db: np.ndarray,
    onset_frames: np.ndarray,
    min_dur_s: float = 0.085,
    jump_semitones: float = 0.75,
    hold_frames: int = 3,
) -> list[dict]:
    n = len(times)
    if n == 0:
        return []
    frame_s = HOP_LENGTH / SR
    onset_set = set(int(f) for f in onset_frames)
    min_gap_frames = max(4, int(round(0.10 / frame_s)))

    v = np.asarray(voiced, dtype=bool) & np.isfinite(midi_smooth)
    ms = np.array(midi_smooth, dtype=np.float64, copy=True)
    for i in range(1, n - 1):
        if not v[i] and v[i - 1] and v[i + 1]:
            if abs(ms[i - 1] - ms[i + 1]) < 0.75:
                v[i] = True
                ms[i] = 0.5 * (ms[i - 1] + ms[i + 1])

    idx = np.flatnonzero(v)
    if idx.size == 0:
        return []

    raw_runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)

    segments: list[tuple[int, int]] = []
    for run in raw_runs:
        start_f = int(run[0])
        end_f = int(run[-1]) + 1
        cur_start = start_f
        i = start_f + hold_frames
        while i < end_f - hold_frames:
            prev_med = float(np.median(ms[max(cur_start, i - hold_frames) : i]))
            next_med = float(np.median(ms[i : min(end_f, i + hold_frames)]))
            pitch_diff = abs(next_med - prev_med)

            is_onset_split = False
            if i in onset_set and (i - cur_start >= min_gap_frames) and (end_f - i >= min_gap_frames):
                if pitch_diff >= 0.55:
                    is_onset_split = True
                elif i < len(rms_db) - 2 and i >= 2:
                    pre_peak = float(np.max(rms_db[max(cur_start, i - 4) : i]))
                    post_peak = float(np.max(rms_db[i : min(end_f, i + 4)]))
                    valley = float(np.min(rms_db[max(cur_start, i - 1) : min(end_f, i + 2)]))
                    if (pre_peak - valley >= 4.0) and (post_peak - valley >= 4.0):
                        is_onset_split = True

            is_pitch_jump = pitch_diff >= jump_semitones and (i - cur_start >= hold_frames)
            if is_onset_split or is_pitch_jump:
                segments.append((cur_start, i))
                cur_start = i
                i += hold_frames
            else:
                i += 1
        segments.append((cur_start, end_f))

    notes: list[dict] = []
    for st, en in segments:
        dur_s = (en - st) * frame_s
        if dur_s < min_dur_s:
            continue
        seg_smooth = ms[st:en]
        seg_raw = midi_raw[st:en]
        finite_s = seg_smooth[np.isfinite(seg_smooth)]
        if finite_s.size == 0:
            continue

        med_midi = float(np.median(finite_s))
        pitch_midi = int(round(med_midi))
        cents = round((med_midi - pitch_midi) * 100.0, 1)

        if finite_s.size >= 4:
            span = float(np.percentile(finite_s, 95) - np.percentile(finite_s, 5))
        else:
            span = float(np.ptp(finite_s))
        glide = span >= 1.15
        vibrato = _detect_vibrato(seg_raw, frame_s)

        seg_db = rms_db[st:min(en, len(rms_db))]
        peak_db = float(np.max(seg_db)) if seg_db.size else -26.0
        velocity = _rms_db_to_velocity(peak_db)

        notes.append(
            {
                "start_s": round(float(times[st]), 3),
                "end_s": round(float(times[min(en - 1, n - 1)] + frame_s), 3),
                "duration_s": round(dur_s, 3),
                "midi": pitch_midi,
                "name": midi_to_note_name(pitch_midi),
                "cents": cents,
                "velocity": velocity,
                "glide": glide,
                "vibrato": vibrato,
            }
        )

    if len(notes) >= 3:
        cleaned: list[dict] = [notes[0]]
        for idx_n in range(1, len(notes) - 1):
            prev_n, cur_n, next_n = cleaned[-1], notes[idx_n], notes[idx_n + 1]
            lo, hi = min(prev_n["midi"], next_n["midi"]), max(prev_n["midi"], next_n["midi"])
            is_bridge_ghost = (
                cur_n["duration_s"] < 0.105
                and prev_n["midi"] != next_n["midi"]
                and lo < cur_n["midi"] < hi
            )
            if not is_bridge_ghost:
                cleaned.append(cur_n)
        cleaned.append(notes[-1])
        notes = cleaned

    return notes


def _decompose_ticks(ticks: int) -> list[str]:
    tokens: list[str] = []
    rem = ticks
    for unit, name in TICK_TO_VEX:
        while rem >= unit:
            tokens.append(name)
            rem -= unit
    return tokens


def quantize_to_score(
    mode: str,
    notes: list[dict],
    chords: list[dict],
    tempo_bpm: float,
    total_duration_s: float,
) -> dict:
    bpm = int(round(float(np.clip(tempo_bpm, 50.0, 200.0))))
    tick_s = 60.0 / bpm / 4.0

    events: list[dict] = []
    all_midis: list[int] = []
    if mode == "polyphonic" and chords:
        for ch in chords:
            st_tick = max(0, int(round(ch["start_s"] / tick_s)))
            dur_tick = max(2, int(round(ch["duration_s"] / tick_s)))
            keys = [midi_to_vexflow_key(m) for m in sorted(set(ch["notes_midi"]))]
            all_midis.extend(ch["notes_midi"])
            events.append(
                {
                    "start_tick": st_tick,
                    "end_tick": st_tick + dur_tick,
                    "keys": keys,
                    "chord_symbol": ch["symbol"],
                    "glide": False,
                    "vibrato": False,
                }
            )
    else:
        for nt in notes:
            st_tick = max(0, int(round(nt["start_s"] / tick_s)))
            dur_tick = max(1, int(round(nt["duration_s"] / tick_s)))
            all_midis.append(nt["midi"])
            events.append(
                {
                    "start_tick": st_tick,
                    "end_tick": st_tick + dur_tick,
                    "keys": [midi_to_vexflow_key(nt["midi"])],
                    "chord_symbol": None,
                    "glide": bool(nt.get("glide", False)),
                    "vibrato": bool(nt.get("vibrato", False)),
                }
            )

    clef = "bass" if (all_midis and float(np.median(all_midis)) < 57.0) else "treble"
    rest_key = "d/3" if clef == "bass" else "b/4"

    events.sort(key=lambda e: e["start_tick"])
    cleaned: list[dict] = []
    cursor = 0
    for ev in events:
        st = max(cursor, ev["start_tick"])
        en = max(st + 1, ev["end_tick"])
        cleaned.append({**ev, "start_tick": st, "end_tick": en})
        cursor = en

    total_ticks = max(16, int(np.ceil(max(cursor, int(round(total_duration_s / tick_s))) / 16.0)) * 16)
    total_ticks = min(total_ticks, 8 * 16)

    timeline: list[dict] = []
    pos = 0
    for ev in cleaned:
        if ev["start_tick"] >= total_ticks:
            break
        if ev["start_tick"] > pos:
            timeline.append(
                {
                    "start": pos,
                    "end": min(ev["start_tick"], total_ticks),
                    "is_rest": True,
                    "keys": [rest_key],
                    "chord_symbol": None,
                    "glide": False,
                    "vibrato": False,
                }
            )
        ev_end = min(ev["end_tick"], total_ticks)
        if ev_end > ev["start_tick"]:
            timeline.append(
                {
                    "start": ev["start_tick"],
                    "end": ev_end,
                    "is_rest": False,
                    "keys": ev["keys"],
                    "chord_symbol": ev["chord_symbol"],
                    "glide": ev["glide"],
                    "vibrato": ev["vibrato"],
                }
            )
            pos = ev_end
    if pos < total_ticks:
        timeline.append(
            {
                "start": pos,
                "end": total_ticks,
                "is_rest": True,
                "keys": [rest_key],
                "chord_symbol": None,
                "glide": False,
                "vibrato": False,
            }
        )

    n_measures = total_ticks // 16
    measures: list[list[dict]] = [[] for _ in range(n_measures)]
    for seg in timeline:
        s_t, e_t = seg["start"], seg["end"]
        first_piece = True
        while s_t < e_t:
            m_idx = s_t // 16
            m_end = (m_idx + 1) * 16
            chunk_end = min(e_t, m_end)
            chunk_ticks = chunk_end - s_t
            for tok in _decompose_ticks(chunk_ticks):
                measures[m_idx].append(
                    {
                        "keys": seg["keys"],
                        "duration": f"{tok}r" if seg["is_rest"] else tok,
                        "is_rest": seg["is_rest"],
                        "chord_symbol": seg["chord_symbol"] if first_piece else None,
                        "glide": seg["glide"] if first_piece else False,
                        "vibrato": seg["vibrato"] if first_piece else False,
                    }
                )
                first_piece = False
            s_t = chunk_end

    while len(measures) > 1 and all(item["is_rest"] for item in measures[-1]):
        measures.pop()

    return {
        "mode": "polyphonic" if (mode == "polyphonic" and chords) else "monophonic",
        "clef": clef,
        "tempo_bpm": bpm,
        "time_signature": "4/4",
        "measures": measures,
    }
