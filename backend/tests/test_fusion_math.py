"""Unit tests for Logit-Simplex 2D Council fusion math and agreement scoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.config import CLASSES, COUNCIL_WEIGHTS_DIR
from app.recognition.fusion_math import (
    COUNCIL_2D_KEYS,
    aggregate_window_probs,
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
