import librosa
import numpy as np

from app.analysis.dynamics import extract_dynamics
from app.analysis.notes import quantize_to_score, segment_notes
from app.analysis.pitch import extract_pitch
from app.analysis.rhythm import extract_rhythm
from app.config import SR


def _tone(note: str, dur_s: float, amp: float = 0.25) -> np.ndarray:
    f = float(librosa.note_to_hz(note))
    n = int(SR * dur_s)
    t = np.arange(n, dtype=np.float64) / SR
    env = np.ones(n, dtype=np.float64)
    fade = min(int(0.015 * SR), n // 4)
    env[:fade] = np.linspace(0, 1, fade)
    env[-fade:] = np.linspace(1, 0, fade)
    return (amp * env * np.sin(2.0 * np.pi * f * t)).astype(np.float32)


def test_c4_d4_e4_segmentation():
    gap = np.zeros(int(0.05 * SR), dtype=np.float32)
    y = np.concatenate([_tone("C4", 0.5), gap, _tone("D4", 0.5), gap, _tone("E4", 1.0)])
    dyn = extract_dynamics(y)
    rhy = extract_rhythm(y, dyn["rms"], dyn["active"], sr=SR)
    pit = extract_pitch(y, sr=SR, rms=dyn["rms"])
    notes = segment_notes(
        pit["times"], pit["midi_smooth"], pit["midi_raw"], pit["voiced"], dyn["rms_db"], rhy["onset_frames"]
    )
    names = [n["name"] for n in notes]
    assert names == ["C4", "D4", "E4"]
    assert abs(notes[0]["duration_s"] - 0.5) < 0.12
    assert abs(notes[2]["duration_s"] - 1.0) < 0.15


def test_glide_flag_detected():
    dur_s = 1.5
    n = int(SR * dur_s)
    t = np.arange(n, dtype=np.float64) / SR
    # Smooth pitch glide from A4 (440 Hz) up to C5 (~523.25 Hz, 3 semitones)
    f_t = 440.0 * (2.0 ** ((3.0 * t / dur_s) / 12.0))
    phase = 2.0 * np.pi * np.cumsum(f_t) / SR
    y = (0.25 * np.sin(phase)).astype(np.float32)

    dyn = extract_dynamics(y)
    pit = extract_pitch(y, sr=SR, rms=dyn["rms"])
    notes = segment_notes(
        pit["times"], pit["midi_smooth"], pit["midi_raw"], pit["voiced"], dyn["rms_db"], np.array([], dtype=int)
    )
    assert len(notes) >= 1
    assert any(nt["glide"] for nt in notes)


def test_vibrato_flag_detected():
    dur_s = 1.6
    n = int(SR * dur_s)
    t = np.arange(n, dtype=np.float64) / SR
    # A4 with 6 Hz vibrato, +/- 40 cents
    semitone_mod = 0.40 * np.sin(2.0 * np.pi * 6.0 * t)
    f_t = 440.0 * (2.0 ** (semitone_mod / 12.0))
    phase = 2.0 * np.pi * np.cumsum(f_t) / SR
    y = (0.25 * np.sin(phase)).astype(np.float32)

    dyn = extract_dynamics(y)
    pit = extract_pitch(y, sr=SR, rms=dyn["rms"])
    notes = segment_notes(
        pit["times"], pit["midi_smooth"], pit["midi_raw"], pit["voiced"], dyn["rms_db"], np.array([], dtype=int)
    )
    assert len(notes) >= 1
    assert any(nt["vibrato"] for nt in notes)


def test_score_measure_ticks_exact():
    notes = [
        {"start_s": 0.0, "end_s": 0.5, "duration_s": 0.5, "midi": 60, "name": "C4"},
        {"start_s": 0.6, "end_s": 1.35, "duration_s": 0.75, "midi": 64, "name": "E4"},
        {"start_s": 1.5, "end_s": 2.4, "duration_s": 0.9, "midi": 67, "name": "G4"},
    ]
    score = quantize_to_score("monophonic", notes, [], tempo_bpm=120.0, total_duration_s=2.5)
    tick_map = {"w": 16, "hd": 12, "h": 8, "qd": 6, "q": 4, "8d": 3, "8": 2, "16": 1}
    assert len(score["measures"]) >= 1
    for measure in score["measures"]:
        total = sum(tick_map[item["duration"].rstrip("r")] for item in measure)
        assert total == 16
