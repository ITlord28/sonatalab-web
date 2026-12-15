"""Pack V2.1 8-model Council checkpoints (3x 1D portable + 5x 2D FP16) & SHA-256 manifest.

Usage:
    # Pack only the 3 1D models (portable, pickle-free) without touching manifest.json:
    PYTHONPATH=. ../.venv/bin/python scripts/pack_weights_v21.py --only-1d

    # Pack all 8 models and stage release_assets/ + manifest.json:
    PYTHONPATH=. ../.venv/bin/python scripts/pack_weights_v21.py --all --update-manifest --stage-release
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

BACKEND_DIR = Path(__file__).resolve().parents[1]
WEB_ROOT = BACKEND_DIR.parent
PROJECT_ROOT = WEB_ROOT.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.recognition.branch_1d import (  # noqa: E402
    PortableLgbmForest,
    PortableRbfSvm,
    PortableScaler,
    TabularResMLP,
)
from app.recognition.fusion_math import COUNCIL_1D_KEYS, sigmoid  # noqa: E402

SRC_2D_ROOT = PROJECT_ROOT / "experiments" / "v21_checkpoints"
SRC_1D_ROOT = PROJECT_ROOT / "experiments" / "v21_checkpoints_1d"
SRC_FUSION_CFG = (
    PROJECT_ROOT / "experiments" / "03_ngoc_tran" / "gd3_fusion_outputs_v21" / "fusion_config_for_webapp.json"
)
SRC_AUDIO_CFG = PROJECT_ROOT / "data" / "mir_12_multilabel_v2" / "audio_config.json"

OUT_DIR = BACKEND_DIR / "weights" / "council_v21"
RELEASE_DIR = WEB_ROOT / "release_assets"
RELEASE_TAG = "v2.1-council-8m"
RELEASE_BASE_URL = f"https://github.com/ITlord28/sonatalab-web/releases/download/{RELEASE_TAG}"

MODEL_2D_SOURCES: list[tuple[str, str, str]] = [
    ("M02_convnext_dry", "M02_convnext_dry_v21", "ConvNeXt-Tiny DryMix V2.1"),
    ("M02_convnext_acoustic", "M02_convnext_acoustic_v21", "ConvNeXt-Tiny AcousticMix V2.1"),
    ("M04_audiocrnn", "M04_audiocrnn_v21", "AudioCRNN V2.1"),
    ("M04_cnn14_bigru_sed", "M04_cnn14_bigru_sed_v21", "PANNs CNN14-BiGRU-SED V2.1"),
    ("M04_mit_ast", "M04_mit_ast_v21", "MIT AST V2.1"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_fp16_state_dict(ckpt_path: Path) -> dict[str, torch.Tensor]:
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = (
        ckpt.get("model", ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt)))
        if isinstance(ckpt, dict)
        else ckpt
    )
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if torch.is_tensor(v) and v.is_floating_point():
            out[k] = v.detach().cpu().to(torch.float16)
        elif torch.is_tensor(v):
            out[k] = v.detach().cpu()
    return out


def _make_entry(model_key: str, label: str, out_path: Path) -> dict[str, Any]:
    return {
        "model_key": model_key,
        "label": label,
        "filename": out_path.name,
        "size_bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "url": f"{RELEASE_BASE_URL}/{out_path.name}",
    }


def _pack_1d_branch(out_dir: Path, stage_release: bool) -> list[dict[str, Any]]:
    import joblib

    x_t2_path = SRC_1D_ROOT / "X_t2_475.npy"
    x_t2 = np.load(x_t2_path).astype(np.float32) if x_t2_path.is_file() else None
    if x_t2 is None:
        rng = np.random.default_rng(0)
        x_t2 = rng.standard_normal((32, 475)).astype(np.float32)

    entries: list[dict[str, Any]] = []

    # 1. Pack 3 StandardScalers into single pickle-free .npz
    npz_dict: dict[str, np.ndarray] = {}
    raw_scalers: dict[str, Any] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for key in COUNCIL_1D_KEYS:
            sc_path = SRC_1D_ROOT / key / "scaler_fold_1.joblib"
            if not sc_path.is_file():
                raise FileNotFoundError(f"Missing 1D scaler: {sc_path}")
            sc = joblib.load(sc_path)
            raw_scalers[key] = sc
            npz_dict[f"{key}__mean"] = np.asarray(sc.mean_, dtype=np.float64)
            npz_dict[f"{key}__scale"] = np.asarray(sc.scale_, dtype=np.float64)

            ps = PortableScaler(sc.mean_, sc.scale_)
            diff = float(np.max(np.abs(ps.transform(x_t2) - sc.transform(x_t2).astype(np.float32))))
            assert diff < 1e-4, f"Scaler parity failed for {key}: max_diff={diff}"

    npz_out = out_dir / "scalers_1d_v21.npz"
    np.savez(npz_out, **npz_dict)
    entries.append(_make_entry("M01_scalers_1d", "1D StandardScalers (3x M01)", npz_out))
    print(f"PACKED {'scalers_1d_v21':22s}: {npz_out.stat().st_size / 1e3:6.2f} KB (parity < 1e-4)")

    # 2. Pack ResMLP-ASL (FP16)
    res_src = SRC_1D_ROOT / "M01_resmlp_asl_475" / "fold_1.pt"
    res_out = out_dir / "M01_resmlp_asl_475_fp16.pt"
    sd_fp16 = extract_fp16_state_dict(res_src)
    torch.save(sd_fp16, res_out)
    # Parity check vs raw checkpoint
    m_raw = TabularResMLP().eval()
    raw_ckpt = torch.load(res_src, map_location="cpu", weights_only=False)
    m_raw.load_state_dict(raw_ckpt.get("model", raw_ckpt) if isinstance(raw_ckpt, dict) else raw_ckpt, strict=True)
    m_pkg = TabularResMLP().eval()
    m_pkg.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(res_out, map_location="cpu", weights_only=True).items()}, strict=True)
    xs_res = torch.from_numpy(raw_scalers["M01_resmlp_asl_475"].transform(x_t2).astype(np.float32))
    with torch.inference_mode():
        d_res = float(np.max(np.abs(torch.sigmoid(m_raw(xs_res)).numpy() - torch.sigmoid(m_pkg(xs_res)).numpy())))
    assert d_res < 1e-3, f"ResMLP parity failed: {d_res}"
    entries.append(_make_entry("M01_resmlp_asl_475", "1D Tabular ResMLP (ASL) V2.1", res_out))
    print(f"PACKED {'M01_resmlp_asl_475':22s}: {res_src.stat().st_size/1e6:6.2f} MB -> {res_out.stat().st_size/1e6:6.2f} MB | max_diff={d_res:.2e}")

    # 3. Pack SVM-RBF (deduplicated CalibratedClassifierCV(SVC) -> FP32 tensor, ~20x smaller)
    svm_src = SRC_1D_ROOT / "M01_svm_rbf_475" / "fold_1.joblib"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        svm_ovr = joblib.load(svm_src)
    xs_svm = raw_scalers["M01_svm_rbf_475"].transform(x_t2).astype(np.float32)
    ref_svm = svm_ovr.predict_proba(xs_svm).astype(np.float64)

    raw_sv_list: list[np.ndarray] = []
    sub_meta: list[tuple[int, Any, float, float, int, int, np.ndarray]] = []
    cursor = 0
    for c_idx, cal_cv in enumerate(svm_ovr.estimators_):
        if hasattr(cal_cv, "calibrated_classifiers_") and getattr(cal_cv, "method", None) == "sigmoid":
            for cc in cal_cv.calibrated_classifiers_:
                est = cc.estimator
                cal = cc.calibrators[0]
                assert est.kernel == "rbf", f"Unsupported SVM kernel: {est.kernel}"
                sv = np.ascontiguousarray(est.support_vectors_, dtype=np.float64)
                n_sv = sv.shape[0]
                raw_sv_list.append(sv)
                ref_cc = cc.predict_proba(xs_svm).astype(np.float64)[:, 1]
                sub_meta.append((c_idx, est, float(cal.a_), float(cal.b_), cursor, cursor + n_sv, ref_cc))
                cursor += n_sv
        elif hasattr(cal_cv, "kernel") and cal_cv.kernel == "rbf":
            est = cal_cv
            sv = np.ascontiguousarray(est.support_vectors_, dtype=np.float64)
            n_sv = sv.shape[0]
            raw_sv_list.append(sv)
            ref_cc = est.predict_proba(xs_svm).astype(np.float64)[:, 1]
            sub_meta.append((c_idx, est, float(est.probA_[0]), float(est.probB_[0]), cursor, cursor + n_sv, ref_cc))
            cursor += n_sv
        else:
            raise TypeError(f"Unsupported SVM estimator wrapper: {type(cal_cv)}")

    all_sv = np.vstack(raw_sv_list)
    row_view = np.ascontiguousarray(all_sv).view(np.dtype((np.void, all_sv.dtype.itemsize * all_sv.shape[1]))).ravel()
    _, first_idx, inv_idx = np.unique(row_view, return_index=True, return_inverse=True)
    unique_sv = all_sv[first_idx].astype(np.float32)

    sub_estimators: list[dict[str, Any]] = []
    for c_idx, est, cal_a, cal_b, s0, s1, ref_cc in sub_meta:
        dual = np.asarray(est.dual_coef_, dtype=np.float64).ravel()
        intercept = float(np.asarray(est.intercept_, dtype=np.float64).ravel()[0])
        gamma = float(est._gamma)
        sv_idx = inv_idx[s0:s1].astype(np.int32)
        # Verify exact sign/flip convention against sklearn reference on X_t2
        sv_sub = unique_sv[sv_idx].astype(np.float64)
        x64 = xs_svm.astype(np.float64)
        d2 = np.maximum(
            (x64 * x64).sum(1, keepdims=True) + (sv_sub * sv_sub).sum(1)[None, :] - 2.0 * (x64 @ sv_sub.T),
            0.0,
        )
        dec = np.exp(-gamma * d2) @ dual + intercept
        best_cfg = None
        best_err = float("inf")
        for dec_sign in (1.0, -1.0):
            for flip_prob in (False, True):
                p = sigmoid(-(cal_a * (dec * dec_sign) + cal_b))
                if flip_prob:
                    p = 1.0 - p
                err = float(np.max(np.abs(p - ref_cc)))
                if err < best_err:
                    best_err = err
                    best_cfg = (dec_sign, flip_prob)
        assert best_cfg is not None and best_err < 1e-4, f"SVM sub-est parity failed (cls={c_idx}): err={best_err}"
        sub_estimators.append(
            {
                "class_idx": c_idx,
                "sv_indices": torch.from_numpy(sv_idx),
                "dual_coef": torch.from_numpy(dual.astype(np.float32)),
                "intercept": intercept,
                "gamma": gamma,
                "cal_a": cal_a,
                "cal_b": cal_b,
                "dec_sign": best_cfg[0],
                "flip_prob": best_cfg[1],
            }
        )

    svm_payload = {
        "format": "calibrated_rbf_svc_dedup_v1",
        "num_classes": len(svm_ovr.estimators_),
        "unique_sv": torch.from_numpy(unique_sv),
        "sub_estimators": sub_estimators,
    }
    svm_out = out_dir / "M01_svm_rbf_475_fp32.pt"
    torch.save(svm_payload, svm_out)
    # Remove any stale joblib copy
    (out_dir / "M01_svm_rbf_475.joblib").unlink(missing_ok=True)
    # Parity check on CPU and MPS (if available)
    reloaded_payload = torch.load(svm_out, map_location="cpu", weights_only=True)
    for dev_name in (["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]):
        psvm = PortableRbfSvm(reloaded_payload, torch.device(dev_name))
        p_got = psvm.predict_proba(xs_svm).astype(np.float64)
        d_svm = float(np.max(np.abs(p_got - ref_svm)))
        assert d_svm < 5e-4, f"PortableRbfSvm parity failed on {dev_name}: max_diff={d_svm}"
        print(f"  SVM parity ({dev_name:3s}): max_diff={d_svm:.2e}")
    entries.append(_make_entry("M01_svm_rbf_475", "1D Calibrated SVM-RBF (dedup FP32) V2.1", svm_out))
    print(
        f"PACKED {'M01_svm_rbf_475':22s}: {svm_src.stat().st_size/1e6:6.2f} MB -> {svm_out.stat().st_size/1e6:6.2f} MB "
        f"({len(unique_sv)} unique / {len(all_sv)} total SVs across {len(sub_estimators)} sub-SVCs)"
    )

    # 4. Pack LightGBM in a torch-free subprocess (avoids macOS dual-libomp SIGSEGV)
    #    and export to a zero-dependency pure-NumPy flat tree forest (.npz).
    lgb_src = SRC_1D_ROOT / "M01_lightgbm_475" / "fold_1.joblib"
    lgb_sc_src = SRC_1D_ROOT / "M01_lightgbm_475" / "scaler_fold_1.joblib"
    lgb_out = out_dir / "M01_lightgbm_475_trees.npz"
    (out_dir / "M01_lightgbm_475.lgb.json.gz").unlink(missing_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as tf_x, tempfile.NamedTemporaryFile(
        suffix=".npy", delete=False
    ) as tf_ref:
        x_tmp, ref_tmp = Path(tf_x.name), Path(tf_ref.name)
    try:
        np.save(x_tmp, x_t2)
        helper = r"""
import sys, warnings, joblib, numpy as np
warnings.filterwarnings("ignore")
lgb_src, sc_src, x_p, out_npz, ref_p = sys.argv[1:]
x = np.load(x_p).astype(np.float32)
sc = joblib.load(sc_src)
xs = sc.transform(x).astype(np.float32)
ovr = joblib.load(lgb_src)
ref = ovr.predict_proba(xs).astype(np.float64)
np.save(ref_p, ref)

dumps = []
invert = []
max_nodes = 0
max_depth = 0
for c, est in enumerate(ovr.estimators_):
    invert.append(bool(list(est.classes_)[0] == 1))
    d = est.booster_.dump_model()
    assert d.get("objective") == "binary sigmoid:1", f"Unsupported objective: {d.get('objective')}"
    assert not d.get("average_output", False), "average_output=True unsupported"
    for ti in d["tree_info"]:
        nodes = []
        def flatten(nd, depth=0):
            global max_depth
            idx = len(nodes)
            if "leaf_value" in nd:
                max_depth = max(max_depth, depth)
                nodes.append((0, 0.0, idx, idx, True, True, float(nd["leaf_value"])))
                return idx
            assert nd.get("decision_type") == "<=", f"Unsupported split: {nd.get('decision_type')}"
            nodes.append(None)
            li = flatten(nd["left_child"], depth + 1)
            ri = flatten(nd["right_child"], depth + 1)
            nodes[idx] = (
                int(nd["split_feature"]),
                float(nd["threshold"]),
                li, ri,
                bool(nd.get("default_left", True)),
                False,
                0.0,
            )
            return idx
        flatten(ti["tree_structure"])
        max_nodes = max(max_nodes, len(nodes))
        dumps.append((c, nodes))

T = len(dumps)
N = max_nodes
feature = np.zeros((T, N), dtype=np.int16)
threshold = np.zeros((T, N), dtype=np.float64)
left = np.zeros((T, N), dtype=np.int16)
right = np.zeros((T, N), dtype=np.int16)
default_left = np.ones((T, N), dtype=bool)
is_leaf = np.ones((T, N), dtype=bool)
leaf_value = np.zeros((T, N), dtype=np.float64)
tree_class = np.zeros(T, dtype=np.int16)
for t, (c, nodes) in enumerate(dumps):
    tree_class[t] = c
    for i, (f, thr, li, ri, dl, lf, lv) in enumerate(nodes):
        feature[t, i] = f
        threshold[t, i] = thr
        left[t, i] = li
        right[t, i] = ri
        default_left[t, i] = dl
        is_leaf[t, i] = lf
        leaf_value[t, i] = lv

np.savez_compressed(
    out_npz,
    feature=feature, threshold=threshold, left=left, right=right,
    default_left=default_left, is_leaf=is_leaf, leaf_value=leaf_value,
    tree_class=tree_class, invert=np.asarray(invert, dtype=bool),
    max_depth=np.int32(max_depth),
)
"""
        subprocess.run(
            [sys.executable, "-c", helper, str(lgb_src), str(lgb_sc_src), str(x_tmp), str(lgb_out), str(ref_tmp)],
            check=True,
        )
        ref_lgb = np.load(ref_tmp)
    finally:
        x_tmp.unlink(missing_ok=True)
        ref_tmp.unlink(missing_ok=True)

    xs_lgb = raw_scalers["M01_lightgbm_475"].transform(x_t2).astype(np.float32)
    plgb = PortableLgbmForest(lgb_out)
    d_lgb = float(np.max(np.abs(plgb.predict_proba(xs_lgb).astype(np.float64) - ref_lgb)))
    assert d_lgb < 1e-5, f"LightGBM parity failed: max_diff={d_lgb}"
    entries.append(_make_entry("M01_lightgbm_475", "1D LightGBM (NumPy forest) V2.1", lgb_out))
    print(f"PACKED {'M01_lightgbm_475':22s}: {lgb_src.stat().st_size/1e6:6.2f} MB -> {lgb_out.stat().st_size/1e6:6.2f} MB | max_diff={d_lgb:.2e}")

    if stage_release:
        RELEASE_DIR.mkdir(parents=True, exist_ok=True)
        for e in entries:
            shutil.copy2(out_dir / e["filename"], RELEASE_DIR / e["filename"])
    return entries


def _pack_2d_branch(out_dir: Path, stage_release: bool) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if stage_release:
        RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    for model_key, folder_name, label in MODEL_2D_SOURCES:
        src_dir = SRC_2D_ROOT / folder_name
        src_pt = src_dir / "fold_1.pt"
        src_cfg = src_dir / "model_config.json"
        if not src_pt.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {src_pt}")
        out_name = f"{model_key}_fp16.pt"
        out_pt = out_dir / out_name
        torch.save(extract_fp16_state_dict(src_pt), out_pt)
        if src_cfg.is_file():
            shutil.copy2(src_cfg, out_dir / f"{model_key}_config.json")
        if stage_release:
            shutil.copy2(out_pt, RELEASE_DIR / out_name)
        entry = _make_entry(model_key, label, out_pt)
        entries.append(entry)
        print(f"PACKED {model_key:22s}: {src_pt.stat().st_size/1e6:6.2f} MB -> {out_pt.stat().st_size/1e6:6.2f} MB | sha256={entry['sha256'][:12]}...")
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack V2.1 8-model Council checkpoints")
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument("--only-1d", action="store_true", help="Pack only the 3 M01 1D models")
    grp.add_argument("--only-2d", action="store_true", help="Pack only the 5 M02/M04 2D models")
    grp.add_argument("--all", action="store_true", help="Pack all 8 models (default)")
    parser.add_argument("--update-manifest", action="store_true", help="Rewrite manifest.json")
    parser.add_argument("--stage-release", action="store_true", help="Copy packed files to release_assets/")
    args = parser.parse_args()

    do_1d = args.only_1d or args.all or (not args.only_2d)
    do_2d = args.only_2d or args.all or (not args.only_1d)
    update_manifest = args.update_manifest or (args.all and not args.only_1d)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if SRC_FUSION_CFG.is_file() and not (OUT_DIR / "fusion_config_v21.json").is_file():
        shutil.copy2(SRC_FUSION_CFG, OUT_DIR / "fusion_config_v21.json")
    if SRC_AUDIO_CFG.is_file() and not (OUT_DIR / "audio_config.json").is_file():
        shutil.copy2(SRC_AUDIO_CFG, OUT_DIR / "audio_config.json")

    entries_by_file: dict[str, dict[str, Any]] = {}
    manifest_path = OUT_DIR / "manifest.json"
    if manifest_path.is_file() and not args.all:
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        for e in old.get("files", []):
            entries_by_file[e["filename"]] = e

    new_entries: list[dict[str, Any]] = []
    if do_1d:
        new_entries.extend(_pack_1d_branch(OUT_DIR, args.stage_release))
    if do_2d:
        new_entries.extend(_pack_2d_branch(OUT_DIR, args.stage_release))

    total_new = sum(e["size_bytes"] for e in new_entries)
    print(f"\nDONE: packed {len(new_entries)} file(s), total {total_new / 1e6:.2f} MB into {OUT_DIR}")

    if update_manifest:
        for e in new_entries:
            entries_by_file[e["filename"]] = e
        manifest = {
            "version": RELEASE_TAG,
            "benchmark_t2": {
                "macro_map": 81.07,
                "macro_f1": 66.56,
                "class_accuracy": 88.33,
                "clips": 120,
            },
            "release_base_url": RELEASE_BASE_URL,
            "files": list(entries_by_file.values()),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if args.stage_release:
            shutil.copy2(manifest_path, RELEASE_DIR / "manifest.json")
        print(f"Manifest written to: {manifest_path}")


if __name__ == "__main__":
    main()
