import numpy as np

from app.analysis import l2_audio_core
from app.analysis.l2_features import extract_l2_windows
from app.config import SR


def test_l2_features_match_reference():
    rng = np.random.default_rng(42)
    t = np.arange(l2_audio_core.SAMPLES, dtype=np.float64) / SR
    y = (0.2 * np.sin(2 * np.pi * 330.0 * t) + 0.01 * rng.standard_normal(l2_audio_core.SAMPLES)).astype(np.float32)

    ref_feats, _ = l2_audio_core.audio_features(y)
    windows = extract_l2_windows(y)
    assert len(windows) == 1
    got = windows[0]["features"]
    assert len(got) == 127
    assert set(got.keys()) == set(ref_feats.keys())
    for k, ref_v in ref_feats.items():
        assert abs(got[k] - float(ref_v)) < 1e-5, f"Mismatch on {k}: {got[k]} vs {ref_v}"
