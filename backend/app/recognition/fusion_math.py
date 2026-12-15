"""Pure-NumPy Logit-Simplex Multimodal Council fusion & agreement scoring (V2.1).

Benchmarked on 120 real multi-instrument ensemble clips (T2):
- Full 8-model Multimodal Council (3x 1D + 5x 2D, exact LLM-Guided Fusion 12x8):
  81.07% Macro-mAP | 66.56% Macro-F1 | 88.33% Class Accuracy (91.14% T1 mAP).
- 5-model 2D-only subset (when 1D weights absent or MUSIC_ENABLE_1D=0):
  81.45% Macro-mAP | 68.79% Macro-F1 | 88.89% Class Accuracy.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

COUNCIL_1D_KEYS: tuple[str, ...] = (
    "M01_resmlp_asl_475",
    "M01_svm_rbf_475",
    "M01_lightgbm_475",
)

COUNCIL_2D_KEYS: tuple[str, ...] = (
    "M02_convnext_dry",
    "M02_convnext_acoustic",
    "M04_audiocrnn",
    "M04_cnn14_bigru_sed",
    "M04_mit_ast",
)

COUNCIL_8_KEYS: tuple[str, ...] = COUNCIL_1D_KEYS + COUNCIL_2D_KEYS

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "M01_resmlp_asl_475": "1D ResMLP (ASL)",
    "M01_svm_rbf_475": "1D SVM-RBF",
    "M01_lightgbm_475": "1D LightGBM",
    "M02_convnext_dry": "ConvNeXt (DryMix)",
    "M02_convnext_acoustic": "ConvNeXt (Acoustic)",
    "M04_audiocrnn": "AudioCRNN",
    "M04_cnn14_bigru_sed": "PANNs CNN14-SED",
    "M04_mit_ast": "MIT AST",
}


def prob_to_logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=np.float64), -30.0, 30.0)))


def renormalize_subset_weights(
    weights_full: np.ndarray,
    full_keys: Sequence[str],
    active_keys: Sequence[str],
) -> np.ndarray:
    """Slice weights for active models and renormalize each class row to sum to 1.0."""
    W = np.asarray(weights_full, dtype=np.float64)
    key_to_idx = {k: i for i, k in enumerate(full_keys)}
    indices = [key_to_idx[k] for k in active_keys]
    sub = W[:, indices].copy()
    row_sums = sub.sum(axis=1, keepdims=True)
    # Fallback to uniform if a class row somehow sums to 0 across active models
    zero_rows = (row_sums[:, 0] <= 1e-12)
    if np.any(zero_rows):
        sub[zero_rows] = 1.0 / max(1, len(indices))
        row_sums = sub.sum(axis=1, keepdims=True)
    return (sub / row_sums).astype(np.float32)


def fuse_logit_simplex(
    probs_stack: np.ndarray,
    weights_cxm: np.ndarray,
) -> np.ndarray:
    """Fuse per-model probabilities in logit space.

    Args:
        probs_stack: shape (M, W, C) where M=models, W=windows, C=classes.
        weights_cxm: shape (C, M), each row sums to 1.0.

    Returns:
        Fused probabilities of shape (W, C) as float32.
    """
    arr = np.asarray(probs_stack, dtype=np.float64)
    W = np.asarray(weights_cxm, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected probs_stack shape (M, W, C), got {arr.shape}")
    m_count, n_win, n_cls = arr.shape
    if W.shape != (n_cls, m_count):
        raise ValueError(f"Weight matrix shape {W.shape} does not match (C={n_cls}, M={m_count})")

    logits = prob_to_logit(arr)  # (M, W, C)
    out = np.zeros((n_win, n_cls), dtype=np.float64)
    for c in range(n_cls):
        out[:, c] = sigmoid(np.tensordot(W[c], logits[:, :, c], axes=(0, 0)))
    return out.astype(np.float32)


def aggregate_window_probs(probs_w_c: np.ndarray) -> np.ndarray:
    """Aggregate per-window probabilities into clip-level scores.

    - Short clips (W <= 10, ~<= 15s): 0.65 * max + 0.35 * mean (sensitive to brief entries).
    - Long clips (W > 10, up to 10 min): 0.70 * mean(top-k windows) + 0.30 * mean(all)
      where k = max(2, min(8, ceil(0.15 * W))) to reject single-window noise spikes
      while still capturing instruments appearing in brief solo sections (~6-15s).
    """
    arr = np.asarray(probs_w_c, dtype=np.float32)
    w_count = arr.shape[0]
    if w_count == 1:
        return arr[0].copy()
    if w_count <= 10:
        return (0.65 * np.max(arr, axis=0) + 0.35 * np.mean(arr, axis=0)).astype(np.float32)

    k = max(2, min(8, math.ceil(0.15 * w_count)))
    # Top-k values along window axis (0) for each class independently
    part = np.partition(arr, w_count - k, axis=0)[w_count - k :]
    topk_mean = np.mean(part, axis=0)
    overall_mean = np.mean(arr, axis=0)
    return (0.70 * topk_mean + 0.30 * overall_mean).astype(np.float32)


def score_council_agreement(
    fused_agg: np.ndarray,
    per_model_agg: np.ndarray,
    model_keys: Sequence[str],
    classes: Sequence[str],
    thresholds: np.ndarray,
    fallback_min_score: float = 0.25,
) -> list[dict]:
    """Select active instruments and compute council agreement tier ('high' | 'medium')."""
    n_cls = len(classes)
    n_models = len(model_keys)
    thr = np.asarray(thresholds, dtype=np.float32)

    detected_ids = [i for i in range(n_cls) if float(fused_agg[i]) >= float(thr[i])]
    if not detected_ids:
        best_i = int(np.argmax(fused_agg))
        if float(fused_agg[best_i]) >= fallback_min_score:
            detected_ids = [best_i]
    detected_ids.sort(key=lambda i: float(fused_agg[i]), reverse=True)

    majority_needed = max(1, math.ceil(n_models * 0.6))  # 3/5 for 5 models
    items: list[dict] = []
    for i in detected_ids:
        score = float(fused_agg[i])
        votes = {
            model_keys[m]: round(float(per_model_agg[m, i]), 4)
            for m in range(n_models)
        }
        agree = sum(1 for m in range(n_models) if float(per_model_agg[m, i]) >= float(thr[i]))
        is_high = (agree >= majority_needed) or (score >= min(0.95, float(thr[i]) + 0.18))
        items.append(
            {
                "label": classes[i],
                "score": round(score, 4),
                "confidence_tier": "high" if is_high else "medium",
                "models_agree": agree,
                "total_models": n_models,
                "model_votes": votes,
            }
        )
    return items


def build_all_instrument_meters(
    fused_w: np.ndarray,
    per_model_w: np.ndarray | None,
    model_keys: Sequence[str],
    classes: Sequence[str],
    thresholds: np.ndarray,
    detected_labels: set[str] | None = None,
    window_starts_s: Sequence[float] | None = None,
) -> list[dict]:
    """Build full 12-instrument meter entries (sorted descending by score)."""
    fw = np.asarray(fused_w, dtype=np.float32)  # (W, C)
    agg_fused = aggregate_window_probs(fw)
    max_probs = np.max(fw, axis=0)
    mean_probs = np.mean(fw, axis=0)
    peak_indices = np.argmax(fw, axis=0)
    thr = np.asarray(thresholds, dtype=np.float32)

    n_cls = len(classes)
    n_models = len(model_keys)
    majority_needed = max(1, math.ceil(n_models * 0.6)) if n_models > 0 else 1

    agg_per_model: np.ndarray | None = None
    if per_model_w is not None and n_models > 0:
        pm = np.asarray(per_model_w, dtype=np.float32)  # (M, W, C)
        agg_per_model = np.stack([aggregate_window_probs(pm[m]) for m in range(n_models)], axis=0)

    meters: list[dict] = []
    for i in range(n_cls):
        lbl = classes[i]
        score = float(agg_fused[i])
        t_val = float(thr[i])
        hits_mask = fw[:, i] >= t_val
        active_windows = int(np.sum(hits_mask))
        active_ratio = float(np.mean(hits_mask))
        peak_idx = int(peak_indices[i])
        peak_time_s = (
            round(float(window_starts_s[peak_idx]), 2)
            if window_starts_s is not None and peak_idx < len(window_starts_s)
            else None
        )
        is_detected = (lbl in detected_labels) if detected_labels is not None else (score >= t_val)

        tier: str | None = None
        agree: int | None = None
        total_m: int | None = None
        votes: dict[str, float] | None = None

        if agg_per_model is not None and n_models > 0:
            votes = {model_keys[m]: round(float(agg_per_model[m, i]), 4) for m in range(n_models)}
            agree = sum(1 for m in range(n_models) if float(agg_per_model[m, i]) >= t_val)
            total_m = n_models
            if is_detected:
                is_high = (agree >= majority_needed) or (score >= min(0.95, t_val + 0.18))
                tier = "high" if is_high else "medium"

        meters.append(
            {
                "label": lbl,
                "score": round(score, 4),
                "max_prob": round(float(max_probs[i]), 4),
                "mean_prob": round(float(mean_probs[i]), 4),
                "threshold": round(t_val, 4),
                "active_ratio": round(active_ratio, 4),
                "active_windows": active_windows,
                "peak_time_s": peak_time_s,
                "detected": bool(is_detected),
                "confidence_tier": tier,
                "models_agree": agree,
                "total_models": total_m,
                "model_votes": votes,
            }
        )

    meters.sort(key=lambda item: (item["detected"], item["score"]), reverse=True)
    return meters
