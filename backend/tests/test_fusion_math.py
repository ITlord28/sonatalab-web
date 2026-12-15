"""Unit tests for Logit-Simplex 2D Council fusion math and agreement scoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.config import CLASSES, COUNCIL_WEIGHTS_DIR
from app.recognition.branch_1d import extract_batch_475, extract_features_475
from app.recognition.fusion_math import (
    COUNCIL_2D_KEYS,
    COUNCIL_8_KEYS,
    aggregate_window_probs,
    build_all_instrument_meters,
    fuse_logit_simplex,
    renormalize_subset_weights,
    score_council_agreement,
)


def test_renormalize_subset_weights_sums_to_one():
    cfg = json.loads((COUNCIL_WEIGHTS_DIR / "fusion_config_v21.json").read_text(encoding="utf-8"))
    W_full = np.array(cfg["weights_12x8"], dtype=np.float32)
    W_5 = renormalize_subset_weights(W_full, cfg["model_keys"], COUNCIL_2D_KEYS)
    assert W_5.shape == (12, 5)
    assert np.allclose(W_5.sum(axis=1), 1.0, atol=1e-5)
    assert np.all(W_5 >= 0.0)

    # Graceful degradation: only 2 models present
    W_2 = renormalize_subset_weights(W_full, cfg["model_keys"], ["M04_mit_ast", "M02_convnext_acoustic"])
    assert W_2.shape == (12, 2)
    assert np.allclose(W_2.sum(axis=1), 1.0, atol=1e-5)


def test_fuse_logit_simplex_identity_and_symmetry():
    # If all 5 models output identical prob p, fused prob must equal p
    p = np.full((5, 3, 12), 0.72, dtype=np.float32)
    W = np.full((12, 5), 0.2, dtype=np.float32)
    fused = fuse_logit_simplex(p, W)
    assert fused.shape == (3, 12)
    assert np.allclose(fused, 0.72, atol=1e-4)


def test_agreement_scoring_high_vs_medium():
    thresholds = np.full(12, 0.45, dtype=np.float32)
    fused = np.full(12, 0.1, dtype=np.float32)
    per_model = np.full((5, 12), 0.1, dtype=np.float32)

    # Class 2 (dan_bau): 4/5 models agree -> high confidence
    fused[2] = 0.78
    per_model[:, 2] = [0.82, 0.79, 0.40, 0.75, 0.85]

    # Class 7 (piano): fused barely crosses threshold with only 2/5 agreeing -> medium confidence
    fused[7] = 0.48
    per_model[:, 7] = [0.55, 0.52, 0.30, 0.35, 0.40]

    items = score_council_agreement(fused, per_model, COUNCIL_2D_KEYS, list(CLASSES), thresholds)
    assert len(items) == 2
    assert items[0]["label"] == "dan_bau"
    assert items[0]["confidence_tier"] == "high"
    assert items[0]["models_agree"] == 4
    assert items[0]["total_models"] == 5
    assert len(items[0]["model_votes"]) == 5

    assert items[1]["label"] == "piano"
    assert items[1]["confidence_tier"] == "medium"
    assert items[1]["models_agree"] == 2


def test_aggregate_window_probs_single_and_multi():
    single = np.array([[0.2, 0.8]], dtype=np.float32)
    assert np.allclose(aggregate_window_probs(single), [0.2, 0.8])

    multi = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    # 0.65 * max(1.0) + 0.35 * mean(0.5) = 0.825
    assert np.allclose(aggregate_window_probs(multi), [0.825, 0.825])


def test_aggregate_window_probs_long_clip_resists_single_spike():
    # 200 windows (~10 minutes): class 0 has ONE single noisy spike (0.95),
    # while class 1 appears genuinely across 8 windows (24s solo).
    probs = np.full((200, 2), 0.05, dtype=np.float32)
    probs[77, 0] = 0.95
    probs[40:48, 1] = 0.90

    agg = aggregate_window_probs(probs)
    # Single spike must stay well below typical threshold (~0.40)
    assert agg[0] < 0.20
    # Genuine 24s solo section must stay strongly detected (> 0.60)
    assert agg[1] > 0.60


def test_build_all_instrument_meters_returns_12_sorted_with_thresholds():
    fw = np.full((2, 12), 0.12, dtype=np.float32)
    fw[:, 2] = [0.80, 0.90]  # dan_bau high
    fw[:, 7] = [0.50, 0.40]  # piano borderline
    pm = np.stack([fw for _ in range(5)], axis=0)
    thresholds = np.full(12, 0.45, dtype=np.float32)

    meters = build_all_instrument_meters(
        fw, pm, COUNCIL_2D_KEYS, list(CLASSES), thresholds, window_starts_s=[0.0, 1.5]
    )
    assert len(meters) == 12
    assert meters[0]["label"] == "dan_bau"
    assert meters[0]["detected"] is True
    assert meters[0]["threshold"] == 0.45
    assert meters[0]["active_ratio"] == 1.0
    assert meters[0]["active_windows"] == 2
    assert meters[0]["peak_time_s"] == 1.5
    assert meters[0]["models_agree"] == 5
    assert meters[1]["label"] == "piano"
    assert meters[1]["detected"] is True
    assert meters[1]["active_ratio"] == 0.5
    assert meters[1]["active_windows"] == 1
    assert meters[1]["peak_time_s"] == 0.0
    assert all(m["detected"] is False for m in meters[2:])


def test_renormalize_8_models_identity_and_7_model_drop():
    cfg = json.loads((COUNCIL_WEIGHTS_DIR / "fusion_config_v21.json").read_text(encoding="utf-8"))
    W_full = np.array(cfg["weights_12x8"], dtype=np.float32)
    W_8 = renormalize_subset_weights(W_full, cfg["model_keys"], COUNCIL_8_KEYS)
    assert W_8.shape == (12, 8)
    assert np.allclose(W_8, W_full / W_full.sum(axis=1, keepdims=True), atol=1e-5)

    # Dropping SVM-RBF must renormalize remaining 7 rows to sum to 1.0
    keys_7 = [k for k in COUNCIL_8_KEYS if k != "M01_svm_rbf_475"]
    W_7 = renormalize_subset_weights(W_full, cfg["model_keys"], keys_7)
    assert W_7.shape == (12, 7)
    assert np.allclose(W_7.sum(axis=1), 1.0, atol=1e-5)


def test_agreement_scoring_8_models_majority_is_5():
    thresholds = np.full(12, 0.45, dtype=np.float32)
    fused = np.full(12, 0.1, dtype=np.float32)
    per_model = np.full((8, 12), 0.1, dtype=np.float32)

    # 5/8 agreeing -> high confidence
    fused[2] = 0.50
    per_model[:5, 2] = 0.60
    # 4/8 agreeing & barely above threshold -> medium confidence
    fused[7] = 0.48
    per_model[:4, 7] = 0.55

    items = score_council_agreement(fused, per_model, COUNCIL_8_KEYS, list(CLASSES), thresholds)
    assert items[0]["label"] == "dan_bau" and items[0]["confidence_tier"] == "high"
    assert items[0]["models_agree"] == 5 and items[0]["total_models"] == 8
    assert items[1]["label"] == "piano" and items[1]["confidence_tier"] == "medium"
    assert items[1]["models_agree"] == 4 and items[1]["total_models"] == 8


def test_extract_features_475_shape_and_batch():
    rng = np.random.default_rng(7)
    t = np.linspace(0.0, 3.0, 66150, dtype=np.float32)
    chunks = [0.08 * np.sin(2 * np.pi * (220 + 50 * i) * t) + 0.01 * rng.standard_normal(66150).astype(np.float32) for i in range(4)]
    v0 = extract_features_475(chunks[0])
    assert v0.shape == (475,) and v0.dtype == np.float32
    assert np.all(np.isfinite(v0))
    mat = extract_batch_475(chunks, max_workers=2)
    assert mat.shape == (4, 475)
    assert np.allclose(mat[0], v0, atol=1e-6)
