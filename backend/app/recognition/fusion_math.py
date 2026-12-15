"""Pure-NumPy Logit-Simplex 2D Council fusion & agreement scoring (V2.1).

Benchmarked on 120 real multi-instrument ensemble clips (T2):
- 5-model 2D Council (MIT AST, ConvNeXt-Acoustic, ConvNeXt-Dry, CNN14-SED, AudioCRNN):
  81.45% Macro-mAP | 68.79% Macro-F1 | 88.89% Class Accuracy
  (+2.92% mAP / +5.05% F1 over MIT AST solo, +0.38% mAP / +2.23% F1 over full 8-model 1D+2D).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

COUNCIL_2D_KEYS: tuple[str, ...] = (
    "M02_convnext_dry",
    "M02_convnext_acoustic",
    "M04_audiocrnn",
    "M04_cnn14_bigru_sed",
    "M04_mit_ast",
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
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
    """Blend peak presence (0.65) with mean stability (0.35) across 3s windows."""
    arr = np.asarray(probs_w_c, dtype=np.float32)
    if arr.shape[0] == 1:
        return arr[0].copy()
    return (0.65 * np.max(arr, axis=0) + 0.35 * np.mean(arr, axis=0)).astype(np.float32)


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
