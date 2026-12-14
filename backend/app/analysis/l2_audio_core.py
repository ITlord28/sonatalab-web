"""Shared Librosa frontend for preparing data and predicting new audio."""

import librosa
import numpy as np

SR = 22050
DURATION = 3.0
SAMPLES = int(SR * DURATION)
N_FFT = 2048
HOP = 512
MELS = 128
FRAMES = 128
FRONTEND_VERSION = "l2-librosa-1"
SILENCE_RMS = 1e-5


def preprocess(y):
    y = librosa.util.fix_length(np.asarray(y, dtype=np.float32), size=SAMPLES)
    if y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError("Cần tín hiệu mono hữu hạn.")
    rms = float(np.sqrt(np.mean(y ** 2)))
    if rms > SILENCE_RMS:
        y = y * (0.05 / rms)
    if np.max(np.abs(y)) > 0.95:
        y = 0.95 * np.tanh(y / 0.95)
    return y


def _summarize(features, names, values):
    for name, series in zip(names, np.atleast_2d(values), strict=True):
        features[f"{name}_mean"] = float(np.mean(series))
        features[f"{name}_std"] = float(np.std(series))


def audio_features(y):
    """Return named tabular features and a normalized 1 × 128 × 128 Log-Mel image."""
    y = preprocess(y)
    magnitude = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    mel_power = librosa.feature.melspectrogram(
        S=magnitude ** 2, sr=SR, n_fft=N_FFT, n_mels=MELS, fmin=20, fmax=SR / 2
    )
    mel_db = librosa.power_to_db(mel_power)
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP)[0]
    flatness = librosa.feature.spectral_flatness(S=magnitude)[0]
    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=20)
    chroma = librosa.feature.chroma_stft(S=magnitude ** 2, sr=SR, n_fft=N_FFT)
    features = {}
    _summarize(features, [f"mfcc_{i + 1}" for i in range(20)], mfcc)
    _summarize(features, [f"delta_mfcc_{i + 1}" for i in range(20)], librosa.feature.delta(mfcc))
    _summarize(features, [f"chroma_{i + 1}" for i in range(12)], chroma)
    spectral = [
        librosa.feature.spectral_centroid(S=magnitude, sr=SR)[0],
        librosa.feature.spectral_bandwidth(S=magnitude, sr=SR)[0],
        librosa.feature.spectral_rolloff(S=magnitude, sr=SR)[0],
        librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP)[0],
        rms,
    ]
    _summarize(features, ["centroid", "bandwidth", "rolloff", "zcr", "rms"], spectral)

    active = (rms > np.max(rms) * 10 ** (-28 / 20)) & (rms > SILENCE_RMS)
    if np.any(active):
        f0 = librosa.yin(y, fmin=50, fmax=2000, sr=SR, frame_length=N_FFT, hop_length=HOP)
        voiced = active & (flatness < 0.1)
    else:
        f0, voiced = np.zeros_like(rms), active
    f0_values = f0[voiced]
    steps = np.diff(np.log2(np.maximum(f0, 1.0))) * 1200
    voiced_steps = steps[voiced[1:] & voiced[:-1]]
    features.update(
        f0_median_hz=float(np.median(f0_values)) if f0_values.size else 0.0,
        f0_iqr_hz=float(np.ptp(np.percentile(f0_values, [25, 75]))) if f0_values.size else 0.0,
        f0_motion_cents=float(np.median(np.abs(voiced_steps))) if voiced_steps.size else 0.0,
        voiced_ratio=float(np.mean(voiced)),
        rms_p95=float(np.percentile(rms, 95)),
        crest_factor=float(np.max(np.abs(y)) / max(np.sqrt(np.mean(y ** 2)), SILENCE_RMS)),
        spectral_flatness_mean=float(np.mean(flatness)),
    )

    frame_seconds = HOP / SR
    changes = np.diff(np.pad(active.astype(np.int8), 1))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    onsets = librosa.onset.onset_detect(
        onset_envelope=librosa.onset.onset_strength(S=mel_db, sr=SR, hop_length=HOP),
        sr=SR, hop_length=HOP,
    )
    event_lengths, attacks = [], []
    for start, end in zip(starts, ends, strict=True):
        split_points = onsets[(onsets > start) & (onsets < end)]
        boundaries = [start, *split_points, end]
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
            event_lengths.append((right - left) * frame_seconds)
            attacks.append(int(np.argmax(rms[left:right])) * frame_seconds)
    non_silent = int(np.count_nonzero(active))
    features.update(
        active_duration_s=min(DURATION, non_silent * frame_seconds),
        event_duration_median_s=float(np.median(event_lengths)) if event_lengths else 0.0,
        event_duration_max_s=min(DURATION, max(event_lengths, default=0.0)),
        attack_time_median_s=float(np.median(attacks)) if attacks else 0.0,
        onset_count=float(len(onsets)),
        inter_onset_median_s=float(np.median(np.diff(onsets)) * frame_seconds) if len(onsets) > 1 else 0.0,
    )

    relative_mel = mel_db - np.max(mel_db) if non_silent else np.full_like(mel_db, -80)
    relative_mel = librosa.util.fix_length(relative_mel, size=FRAMES, axis=-1, constant_values=-80)
    image = np.clip((relative_mel + 80) / 80, 0, 1)[None, :, :]
    return features, image.astype(np.float32)
