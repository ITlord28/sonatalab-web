import numpy as np

from app.analysis.dynamics import extract_dynamics
from app.analysis.pitch import extract_pitch
from app.config import SR


def _sine(freq_hz: float, dur_s: float, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(SR * dur_s), dtype=np.float64) / SR
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_pure_a4_pitch():
    y = _sine(440.0, 2.0)
    dyn = extract_dynamics(y)
    res = extract_pitch(y, sr=SR, rms=dyn["rms"])
    pr = res["pitch_range"]
    assert abs(pr["median_hz"] - 440.0) / 440.0 < 0.01
    assert pr["median_note"] == "A4"
    assert pr["span_semitones"] < 0.5
    assert res["voiced_ratio"] > 0.8
