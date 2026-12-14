import librosa
import numpy as np

from app.analysis.dynamics import extract_dynamics
from app.analysis.polyphony import analyze_polyphony_and_chords
from app.config import SR


def _chord_wave(notes: list[str], dur_s: float, amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(SR * dur_s), dtype=np.float64) / SR
    sig = np.zeros_like(t)
    for n in notes:
        f = float(librosa.note_to_hz(n))
        sig += np.sin(2.0 * np.pi * f * t) + 0.3 * np.sin(4.0 * np.pi * f * t)
    sig /= max(len(notes), 1)
    return (amp * sig).astype(np.float32)


def test_polyphonic_chord_sequence():
    # C major (1.5s) followed by A minor (1.5s)
    y = np.concatenate([
        _chord_wave(["C4", "E4", "G4"], 1.5),
        _chord_wave(["A3", "C4", "E4"], 1.5),
    ])
    dyn = extract_dynamics(y)
    res = analyze_polyphony_and_chords(y, dyn["active"], sr=SR)
    assert res["detected_mode"] == "polyphonic"
    assert res["polyphony_score"] >= 0.45
    symbols = [c["symbol"] for c in res["chords"]]
    assert "C" in symbols
    assert "Am" in symbols


def test_monophonic_single_sine_not_polyphonic():
    t = np.arange(int(SR * 2.0), dtype=np.float64) / SR
    y = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    dyn = extract_dynamics(y)
    res = analyze_polyphony_and_chords(y, dyn["active"], sr=SR)
    assert res["detected_mode"] == "monophonic"
