import io

import librosa
import mido
import numpy as np

from app.analysis.pipeline import run_full_analysis
from app.config import SR
from app.export.midi import build_midi_bytes


def _tone(note: str, dur_s: float) -> np.ndarray:
    f = float(librosa.note_to_hz(note))
    t = np.arange(int(SR * dur_s), dtype=np.float64) / SR
    return (0.25 * np.sin(2.0 * np.pi * f * t)).astype(np.float32)


def test_monophonic_midi_roundtrip():
    gap = np.zeros(int(0.05 * SR), dtype=np.float32)
    y = np.concatenate([_tone("C4", 0.5), gap, _tone("E4", 0.5), gap, _tone("G4", 0.6)])
    meta = {
        "sr": SR,
        "original_duration_s": len(y) / SR,
        "analyzed_start_s": 0.0,
        "analyzed_duration_s": len(y) / SR,
        "max_seconds": 10.0,
        "was_trimmed": False,
        "filename": "test.wav",
    }
    res = run_full_analysis(y, meta, mode="mono")
    raw = build_midi_bytes(res)
    mid = mido.MidiFile(file=io.BytesIO(raw))

    assert len(mid.tracks) >= 2
    note_ons = [msg for tr in mid.tracks for msg in tr if msg.type == "note_on" and msg.velocity > 0]
    note_offs = [msg for tr in mid.tracks for msg in tr if msg.type == "note_off"]
    assert len(note_ons) == len(res.notes) == 3
    assert len(note_offs) == 3
    assert [m.note for m in note_ons] == [60, 64, 67]


def test_polyphonic_midi_roundtrip():
    t = np.arange(int(SR * 2.0), dtype=np.float64) / SR
    y = (
        0.15
        * (
            np.sin(2 * np.pi * librosa.note_to_hz("C4") * t)
            + np.sin(2 * np.pi * librosa.note_to_hz("E4") * t)
            + np.sin(2 * np.pi * librosa.note_to_hz("G4") * t)
        )
    ).astype(np.float32)
    meta = {
        "sr": SR,
        "original_duration_s": 2.0,
        "analyzed_start_s": 0.0,
        "analyzed_duration_s": 2.0,
        "max_seconds": 10.0,
        "was_trimmed": False,
        "filename": "chord.wav",
    }
    res = run_full_analysis(y, meta, mode="poly")
    raw = build_midi_bytes(res)
    mid = mido.MidiFile(file=io.BytesIO(raw))

    chord_track = mid.tracks[1]
    note_ons = [msg for msg in chord_track if msg.type == "note_on" and msg.velocity > 0]
    assert len(note_ons) >= 3
