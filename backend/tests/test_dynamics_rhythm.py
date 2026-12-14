import librosa
import numpy as np

from app.analysis.dynamics import db_to_dynamic_label, extract_dynamics
from app.analysis.rhythm import extract_rhythm
from app.config import SR


def test_crescendo_dynamics_monotonic():
    dur_s = 2.0
    n = int(SR * dur_s)
    t = np.arange(n, dtype=np.float64) / SR
    amp = np.geomspace(0.008, 0.50, n)
    y = (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    dyn = extract_dynamics(y)
    rms_db = dyn["rms_db"]
    # Compare early, middle, late windows (skip boundary frames)
    early = float(np.median(rms_db[5:20]))
    mid = float(np.median(rms_db[len(rms_db) // 2 - 5 : len(rms_db) // 2 + 5]))
    late = float(np.median(rms_db[-20:-5]))
    assert early < mid < late
    assert db_to_dynamic_label(early) in ("pp", "p")
    assert db_to_dynamic_label(late) in ("f", "ff")


def test_120_bpm_clicks():
    # 120 BPM = 2 beats per second over 6 seconds
    times = np.arange(0.0, 6.0, 0.5)
    y = librosa.clicks(times=times, sr=SR, length=int(6.0 * SR)).astype(np.float32)
    dyn = extract_dynamics(y)
    rhy = extract_rhythm(y, dyn["rms"], dyn["active"], sr=SR)
    assert abs(rhy["tempo_bpm"] - 120.0) <= 4.0
    assert len(rhy["onsets_s"]) >= 10
