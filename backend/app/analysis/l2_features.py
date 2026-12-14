"""Standalone L2 127-feature + 128x128 Log-Mel extractor using bundled l2_audio_core."""

from __future__ import annotations

import base64

import numpy as np

from . import l2_audio_core


def extract_l2_windows(y: np.ndarray) -> list[dict]:
    """Slice mono 22,050 Hz signal into 3.0s windows (1.5s hop) and run exact L2 127 features."""
    sr = l2_audio_core.SR
    samples = l2_audio_core.SAMPLES
    duration = l2_audio_core.DURATION
    silence_rms = l2_audio_core.SILENCE_RMS

    hop = samples // 2
    last = max(0, len(y) - samples)
    starts = list(range(0, last + 1, hop))
    if starts[-1] != last:
        starts.append(last)

    windows: list[dict] = []
    for start in starts:
        chunk = y[start : start + samples]
        if chunk.size == 0 or float(np.sqrt(np.mean(chunk ** 2))) <= silence_rms:
            continue
        feats, img = l2_audio_core.audio_features(chunk)
        u8 = np.rint(img[0] * 255.0).astype(np.uint8)
        windows.append(
            {
                "start_s": round(start / sr, 3),
                "end_s": round(min(len(y) / sr, start / sr + duration), 3),
                "features": {k: round(float(v), 6) for k, v in feats.items()},
                "logmel_b64": base64.b64encode(u8.tobytes()).decode("ascii"),
            }
        )
    return windows
