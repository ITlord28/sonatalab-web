"""Optimized 1D Tabular Branch (M01 — 475 Librosa features) for V2.1 8-Model Council.

Contains:
- ``extract_features_475``: bit-exact optimization of M01's 475-dim feature vector
  (reuses complex STFT + single HPSS mask instead of calling ``librosa.effects.hpss``
  a second time, plus cached Mel filterbanks; 0.0 max abs diff vs original, ~4.5x faster
  with multi-threading on Apple Silicon).
- ``TabularResMLP``: matches ``M01_resmlp_asl_475`` PyTorch checkpoint.
- ``PortableScaler``, ``PortableRbfSvm``, ``PortableLgbmForest``: zero-dependency
  pickle-free loaders (.npz / .pt) with transparent ``.joblib`` fallback so neither
  scikit-learn version drift nor macOS dual-libomp LightGBM/PyTorch collisions can
  affect runtime.
- ``Branch1DRunner``: loads any available subset of the 3 M01 models and predicts
  probabilities aligned to ``COUNCIL_1D_KEYS``.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch
import torch.nn as nn

from .fusion_math import COUNCIL_1D_KEYS, sigmoid

logger = logging.getLogger(__name__)

SR_22K = 22050
SVM_WIN_BATCH = 64  # Caps temporary (B, U) RBF distance matrix (~2 MB for U=7.5k)


@lru_cache(maxsize=4)
def _mel_filterbanks(sr: int) -> tuple[np.ndarray, np.ndarray]:
    mel64 = librosa.filters.mel(sr=sr, n_fft=2048, n_mels=64)
    mel128 = librosa.filters.mel(sr=sr, n_fft=2048, n_mels=128)
    return mel64, mel128


def extract_features_475(y: np.ndarray, sr: int = SR_22K) -> np.ndarray:
    """Extract M01's exact 475-dim Librosa feature vector (single-HPSS optimized)."""
    mel64_fb, mel128_fb = _mel_filterbanks(int(sr))
    feats: list[np.ndarray] = []

    D = librosa.stft(y=y, n_fft=2048, hop_length=512)
    S = np.abs(D)
    S_pow = S ** 2

    mel64_db = librosa.power_to_db(mel64_fb @ S_pow, ref=np.max)
    mel128_db = librosa.power_to_db(mel128_fb @ S_pow, ref=np.max)
    mfcc = librosa.feature.mfcc(S=mel128_db, n_mfcc=20)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)

    for mat in (mfcc, d1, d2):
        feats.append(np.mean(mat, axis=1))
        feats.append(np.std(mat, axis=1))

    c_stft = librosa.feature.chroma_stft(S=S_pow, sr=sr)
    c_cqt = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=512)
    for mat in (c_stft, c_cqt):
        feats.append(np.mean(mat, axis=1))
        feats.append(np.std(mat, axis=1))

    contrast = librosa.feature.spectral_contrast(S=S, sr=sr)
    tonnetz = librosa.feature.tonnetz(chroma=c_cqt)
    for mat in (contrast, tonnetz):
        feats.append(np.mean(mat, axis=1))
        feats.append(np.std(mat, axis=1))

    scalars = [
        librosa.feature.spectral_centroid(S=S, sr=sr)[0],
        librosa.feature.spectral_bandwidth(S=S, sr=sr)[0],
        librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85)[0],
        librosa.feature.spectral_flatness(S=S)[0],
        librosa.feature.zero_crossing_rate(y=y, frame_length=2048, hop_length=512)[0],
        librosa.feature.rms(S=S)[0],
    ]
    for vec in scalars:
        feats.append(
            np.array([np.mean(vec), np.std(vec), np.percentile(vec, 90)], dtype=np.float32)
        )

    feats.append(np.percentile(mfcc, 90, axis=1))
    feats.append(np.mean(mel64_db, axis=1))
    feats.append(np.std(mel64_db, axis=1))
    feats.append(np.percentile(mel64_db, 90, axis=1))

    # Reuse single HPSS mask and complex STFT D (bit-identical to librosa.effects.hpss)
    mask_h, mask_p = librosa.decompose.hpss(S, mask=True)
    S_h, S_p = S * mask_h, S * mask_p
    e_h, e_p = float(np.sum(S_h ** 2)), float(np.sum(S_p ** 2))
    e_tot = e_h + e_p + 1e-12
    rms_h, rms_p = librosa.feature.rms(S=S_h)[0], librosa.feature.rms(S=S_p)[0]
    cent_h = librosa.feature.spectral_centroid(S=S_h, sr=sr)[0]
    cent_p = librosa.feature.spectral_centroid(S=S_p, sr=sr)[0]
    flat_h = librosa.feature.spectral_flatness(S=S_h + 1e-10)[0]
    flat_p = librosa.feature.spectral_flatness(S=S_p + 1e-10)[0]
    y_h = librosa.istft(D * mask_h, hop_length=512, length=len(y))
    y_p = librosa.istft(D * mask_p, hop_length=512, length=len(y))
    zcr_h = librosa.feature.zero_crossing_rate(y=y_h, frame_length=2048, hop_length=512)[0]
    zcr_p = librosa.feature.zero_crossing_rate(y=y_p, frame_length=2048, hop_length=512)[0]
    feats.append(
        np.array(
            [
                e_p / e_tot,
                e_h / e_tot,
                np.mean(rms_h),
                np.std(rms_h),
                np.mean(rms_p),
                np.std(rms_p),
                np.mean(cent_h),
                np.mean(cent_p),
                np.mean(flat_h),
                np.mean(flat_p),
                np.mean(zcr_h),
                np.mean(zcr_p),
            ],
            dtype=np.float32,
        )
    )

    n_frames = mfcc.shape[1]
    t1, t2 = n_frames // 3, (2 * n_frames) // 3
    for seg_mat in (mfcc[:13, :t1], mfcc[:13, t1:t2], mfcc[:13, t2:]):
        feats.append(np.mean(seg_mat, axis=1))

    out = np.concatenate(feats).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def extract_batch_475(
    chunks_22k: list[np.ndarray], max_workers: int | None = None
) -> np.ndarray:
    """Extract 475-dim features for a list of 3 s windows (shape [W, 475])."""
    if not chunks_22k:
        return np.zeros((0, 475), dtype=np.float32)
    if len(chunks_22k) <= 2:
        return np.vstack([extract_features_475(w) for w in chunks_22k]).astype(np.float32)

    cpu = os.cpu_count() or 4
    workers = max_workers if max_workers is not None else min(6, max(2, cpu - 2))
    workers = max(1, min(workers, len(chunks_22k)))
    if workers == 1:
        return np.vstack([extract_features_475(w) for w in chunks_22k]).astype(np.float32)

    # Warm filterbank cache on caller thread before spawning pool
    _mel_filterbanks(SR_22K)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(extract_features_475, chunks_22k))
    return np.vstack(rows).astype(np.float32)


class ResMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.30):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TabularResMLP(nn.Module):
    def __init__(
        self,
        in_dim: int = 475,
        hidden_dim: int = 512,
        n_blocks: int = 3,
        dropout: float = 0.30,
        n_classes: int = 12,
    ):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.SiLU())
        self.blocks = nn.Sequential(*[ResMLPBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.in_proj(x)))


class PortableScaler:
    """Pickle-free StandardScaler using (mean, scale) vectors from .npz."""

    def __init__(self, mean: np.ndarray, scale: np.ndarray) -> None:
        self.mean = np.asarray(mean, dtype=np.float64)
        sc = np.asarray(scale, dtype=np.float64)
        self.scale = np.where(sc == 0.0, 1.0, sc)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((np.asarray(x, dtype=np.float64) - self.mean) / self.scale).astype(np.float32)


class PortableRbfSvm:
    """Pickle-free 12-class OvR (Calibrated) RBF-SVC on PyTorch with deduplicated SVs.

    All 36 calibrated sub-SVCs (12 classes x 3 CV folds) share the same training pool,
    so deduplicating ``support_vectors_`` cuts storage ~20x (286 MB -> ~14 MB FP32)
    and lets us compute the squared Euclidean distance matrix ``||x - s||^2`` once
    per window batch instead of 36 times.
    """

    def __init__(self, payload: dict[str, Any], device: torch.device) -> None:
        self.device = device
        self.num_classes = int(payload["num_classes"])
        sv = payload["unique_sv"].float().contiguous()
        self.sv = sv.to(device)
        self.sv_norm2 = (self.sv * self.sv).sum(dim=1)  # (U,)
        self.sub_estimators: list[dict[str, Any]] = []
        self.class_counts = np.zeros(self.num_classes, dtype=np.float64)
        for item in payload["sub_estimators"]:
            cls_idx = int(item["class_idx"])
            self.class_counts[cls_idx] += 1.0
            self.sub_estimators.append(
                {
                    "class_idx": cls_idx,
                    "sv_idx": item["sv_indices"].long().contiguous().to(device),
                    "dual_coef": item["dual_coef"].float().contiguous().to(device),
                    "intercept": float(item["intercept"]),
                    "gamma": float(item["gamma"]),
                    "cal_a": float(item["cal_a"]),
                    "cal_b": float(item["cal_b"]),
                    "dec_sign": float(item.get("dec_sign", 1.0)),
                    "flip_prob": bool(item.get("flip_prob", False)),
                }
            )
        self.class_counts = np.maximum(self.class_counts, 1.0)

    @torch.inference_mode()
    def predict_proba(self, x_scaled: np.ndarray) -> np.ndarray:
        x_np = np.ascontiguousarray(x_scaled, dtype=np.float32)
        n_win = x_np.shape[0]
        acc = np.zeros((n_win, self.num_classes), dtype=np.float64)

        for b0 in range(0, n_win, SVM_WIN_BATCH):
            b1 = min(n_win, b0 + SVM_WIN_BATCH)
            x_t = torch.from_numpy(x_np[b0:b1]).to(self.device)
            x_n2 = (x_t * x_t).sum(dim=1, keepdim=True)  # (B, 1)
            dist2 = (x_n2 + self.sv_norm2.unsqueeze(0) - 2.0 * (x_t @ self.sv.T)).clamp_min_(0.0)

            batch_acc = torch.zeros((b1 - b0, self.num_classes), dtype=torch.float32, device=self.device)
            for est in self.sub_estimators:
                sub_d2 = dist2.index_select(1, est["sv_idx"])
                k_mat = torch.exp(-est["gamma"] * sub_d2)
                dec = (k_mat @ est["dual_coef"]).add_(est["intercept"])
                p = torch.sigmoid(-(est["cal_a"] * (dec * est["dec_sign"]) + est["cal_b"]))
                if est["flip_prob"]:
                    p = 1.0 - p
                batch_acc[:, est["class_idx"]].add_(p)
            acc[b0:b1] = batch_acc.cpu().numpy().astype(np.float64)

        return (acc / self.class_counts[None, :]).astype(np.float32)


class PortableLgbmForest:
    """Zero-dependency, pickle-free LightGBM binary OvR forest evaluator in NumPy.

    Evaluates all trees across all 12 classes via vectorized float64 ``<=`` traversal
    matching LightGBM's C++ split semantics (no ``lightgbm`` / ``libomp`` required at
    runtime, eliminating macOS dual-libomp SIGSEGV with PyTorch).
    """

    def __init__(self, npz_path: Path) -> None:
        data = np.load(npz_path)
        self.feature = np.asarray(data["feature"], dtype=np.int16)  # (T, N)
        self.threshold = np.asarray(data["threshold"], dtype=np.float64)  # (T, N)
        self.left = np.asarray(data["left"], dtype=np.int16)  # (T, N), leaf points to self
        self.right = np.asarray(data["right"], dtype=np.int16)  # (T, N), leaf points to self
        self.default_left = np.asarray(data["default_left"], dtype=bool)  # (T, N)
        self.is_leaf = np.asarray(data["is_leaf"], dtype=bool)  # (T, N)
        self.leaf_value = np.asarray(data["leaf_value"], dtype=np.float64)  # (T, N)
        self.tree_class = np.asarray(data["tree_class"], dtype=np.int16)  # (T,)
        self.invert = np.asarray(data["invert"], dtype=bool)  # (C,)
        self.max_depth = int(data["max_depth"])
        self.num_classes = len(self.invert)
        self.num_trees = self.feature.shape[0]
        self._tree_ids = np.arange(self.num_trees, dtype=np.int32)[None, :]
        # Build boolean/index mask for fast per-class summation
        self._cls_slices = [np.flatnonzero(self.tree_class == c) for c in range(self.num_classes)]

    def predict_proba(self, x_scaled: np.ndarray, row_batch: int = 64) -> np.ndarray:
        # Match LightGBM's internal float32->double input behavior identically
        x64 = np.ascontiguousarray(np.asarray(x_scaled, dtype=np.float32), dtype=np.float64)
        n_win = x64.shape[0]
        raw = np.zeros((n_win, self.num_classes), dtype=np.float64)
        t_ids = self._tree_ids

        for b0 in range(0, n_win, row_batch):
            b1 = min(n_win, b0 + row_batch)
            xb = x64[b0:b1]
            r_ids = np.arange(b1 - b0, dtype=np.int32)[:, None]
            nodes = np.zeros((b1 - b0, self.num_trees), dtype=np.int16)
            for _ in range(self.max_depth):
                if bool(self.is_leaf[t_ids, nodes].all()):
                    break
                feats = self.feature[t_ids, nodes]
                vals = xb[r_ids, feats]
                thr = self.threshold[t_ids, nodes]
                go_left = vals <= thr
                if bool(np.isnan(vals).any()):
                    go_left |= np.isnan(vals) & self.default_left[t_ids, nodes]
                nodes = np.where(go_left, self.left[t_ids, nodes], self.right[t_ids, nodes])
            leaf_vals = self.leaf_value[t_ids, nodes]  # (B, T)
            for c, idx in enumerate(self._cls_slices):
                raw[b0:b1, c] = leaf_vals[:, idx].sum(axis=1)

        probs = sigmoid(raw)
        if bool(self.invert.any()):
            probs[:, self.invert] = 1.0 - probs[:, self.invert]
        return probs.astype(np.float32)


def _normalize_proba_2d(raw: Any) -> np.ndarray:
    """Normalize sklearn OvR or MultiOutput predict_proba output to shape (W, C)."""
    if isinstance(raw, list):
        return np.stack(
            [np.asarray(arr, dtype=np.float32)[:, -1] if np.asarray(arr).ndim == 2 else np.asarray(arr, dtype=np.float32) for arr in raw],
            axis=1,
        )
    return np.asarray(raw, dtype=np.float32)


def _load_fp32_sd(ckpt_path: Path) -> dict[str, torch.Tensor]:
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = (
        ckpt.get("model", ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt)))
        if isinstance(ckpt, dict)
        else ckpt
    )
    return {
        k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
        for k, v in sd.items()
    }


def _load_joblib_safe(path: Path) -> Any:
    import joblib

    return joblib.load(path)


class Branch1DRunner:
    """Loads whichever M01 1D models are present in ``weights_root``."""

    def __init__(self, weights_root: Path, device: torch.device, num_classes: int = 12) -> None:
        self.weights_root = Path(weights_root)
        self.device = device
        self.num_classes = num_classes
        self.scalers: dict[str, Any] = {}
        self.resmlp: TabularResMLP | None = None
        self.svm: Any = None
        self.lgb: Any = None

        self._load_scalers()
        self._load_models()
        self.active_keys: list[str] = [
            k
            for k in COUNCIL_1D_KEYS
            if (
                (k == "M01_resmlp_asl_475" and self.resmlp is not None)
                or (k == "M01_svm_rbf_475" and self.svm is not None)
                or (k == "M01_lightgbm_475" and self.lgb is not None)
            )
        ]

    def _load_scalers(self) -> None:
        npz_p = self.weights_root / "scalers_1d_v21.npz"
        if npz_p.is_file():
            data = np.load(npz_p)
            for key in COUNCIL_1D_KEYS:
                mk, sk = f"{key}__mean", f"{key}__scale"
                if mk in data and sk in data:
                    self.scalers[key] = PortableScaler(data[mk], data[sk])

        for key in COUNCIL_1D_KEYS:
            if key in self.scalers:
                continue
            jb_p = self.weights_root / f"{key}_scaler.joblib"
            if jb_p.is_file():
                try:
                    self.scalers[key] = _load_joblib_safe(jb_p)
                except Exception as exc:
                    logger.warning("Failed to load scaler %s: %s", jb_p.name, exc)

    def _load_models(self) -> None:
        # 1. Tabular ResMLP (ASL)
        key = "M01_resmlp_asl_475"
        if key in self.scalers:
            for cand in (
                self.weights_root / f"{key}_fp16.pt",
                self.weights_root / f"{key}.pt",
                self.weights_root / key / "fold_1.pt",
            ):
                if cand.is_file():
                    try:
                        m = TabularResMLP(475, 512, 3, 0.30, self.num_classes).to(self.device)
                        m.load_state_dict(_load_fp32_sd(cand), strict=True)
                        m.eval()
                        self.resmlp = m
                    except Exception as exc:
                        logger.warning("Failed to load %s from %s: %s", key, cand.name, exc)
                    break

        # 2. SVM-RBF (portable PyTorch tensor preferred; joblib fallback)
        key = "M01_svm_rbf_475"
        if key in self.scalers:
            for cand in (
                self.weights_root / f"{key}_fp32.pt",
                self.weights_root / f"{key}_fp16.pt",
            ):
                if cand.is_file():
                    try:
                        payload = torch.load(cand, map_location="cpu", weights_only=True)
                        self.svm = PortableRbfSvm(payload, self.device)
                        break
                    except Exception as exc:
                        logger.warning("Failed to load portable %s (%s): %s", key, cand.name, exc)
            if self.svm is None:
                jb_p = self.weights_root / f"{key}.joblib"
                if jb_p.is_file():
                    try:
                        self.svm = _load_joblib_safe(jb_p)
                    except Exception as exc:
                        logger.warning("Failed to load joblib %s: %s", jb_p.name, exc)

        # 3. LightGBM (pure-NumPy vectorized tree forest preferred; joblib fallback)
        key = "M01_lightgbm_475"
        if key in self.scalers:
            lgb_npz = self.weights_root / f"{key}_trees.npz"
            if lgb_npz.is_file():
                try:
                    self.lgb = PortableLgbmForest(lgb_npz)
                except Exception as exc:
                    logger.warning("Failed to load portable %s: %s", lgb_npz.name, exc)
            if self.lgb is None:
                jb_p = self.weights_root / f"{key}.joblib"
                if jb_p.is_file():
                    try:
                        self.lgb = _load_joblib_safe(jb_p)
                    except Exception as exc:
                        logger.warning("Failed to load joblib %s: %s", jb_p.name, exc)

    @property
    def has_models(self) -> bool:
        return bool(self.active_keys)

    @torch.inference_mode()
    def predict_features(self, x_475: np.ndarray) -> dict[str, np.ndarray]:
        """Run all loaded 1D models on pre-extracted features ``x_475`` [W, 475]."""
        results: dict[str, np.ndarray] = {}
        if self.resmlp is not None:
            xs = self.scalers["M01_resmlp_asl_475"].transform(x_475).astype(np.float32)
            logits = self.resmlp(torch.from_numpy(xs).to(self.device)).float().cpu().numpy()
            results["M01_resmlp_asl_475"] = sigmoid(logits).astype(np.float32)

        if self.svm is not None:
            xs = self.scalers["M01_svm_rbf_475"].transform(x_475).astype(np.float32)
            if isinstance(self.svm, PortableRbfSvm):
                results["M01_svm_rbf_475"] = self.svm.predict_proba(xs)
            else:
                results["M01_svm_rbf_475"] = _normalize_proba_2d(self.svm.predict_proba(xs))

        if self.lgb is not None:
            xs = self.scalers["M01_lightgbm_475"].transform(x_475).astype(np.float32)
            if isinstance(self.lgb, PortableLgbmForest):
                results["M01_lightgbm_475"] = self.lgb.predict_proba(xs)
            else:
                results["M01_lightgbm_475"] = _normalize_proba_2d(self.lgb.predict_proba(xs))

        return results
