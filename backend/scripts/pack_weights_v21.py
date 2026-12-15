"""Convert the 5 V2.1 2D checkpoints to compact FP16 and build GitHub Release manifest.

Usage:
    PYTHONPATH=. ../.venv/bin/python scripts/pack_weights_v21.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import torch

BACKEND_DIR = Path(__file__).resolve().parents[1]
WEB_ROOT = BACKEND_DIR.parent
PROJECT_ROOT = WEB_ROOT.parent

SRC_CKPT_ROOT = PROJECT_ROOT / "experiments" / "v21_checkpoints"
SRC_FUSION_CFG = PROJECT_ROOT / "experiments" / "03_ngoc_tran" / "gd3_fusion_outputs_v21" / "fusion_config_for_webapp.json"
SRC_AUDIO_CFG = PROJECT_ROOT / "data" / "mir_12_multilabel_v2" / "audio_config.json"

OUT_DIR = BACKEND_DIR / "weights" / "council_v21"
RELEASE_DIR = WEB_ROOT / "release_assets"
RELEASE_TAG = "v2.1-council"
RELEASE_BASE_URL = f"https://github.com/ITlord28/sonatalab-web/releases/download/{RELEASE_TAG}"

MODEL_SOURCES: list[tuple[str, str, str]] = [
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


def extract_state_dict(ckpt_path: Path) -> dict[str, torch.Tensor]:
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
            # Keep float16 for compact ~50% storage with negligible numerical delta
            out[k] = v.detach().cpu().to(torch.float16)
        elif torch.is_tensor(v):
            out[k] = v.detach().cpu()
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)

    if not SRC_FUSION_CFG.is_file():
        raise FileNotFoundError(f"Missing {SRC_FUSION_CFG}")
    shutil.copy2(SRC_FUSION_CFG, OUT_DIR / "fusion_config_v21.json")
    if SRC_AUDIO_CFG.is_file():
        shutil.copy2(SRC_AUDIO_CFG, OUT_DIR / "audio_config.json")

    manifest_files: list[dict] = []
    total_src = 0
    total_fp16 = 0

    for model_key, folder_name, label in MODEL_SOURCES:
        src_dir = SRC_CKPT_ROOT / folder_name
        src_pt = src_dir / "fold_1.pt"
        src_cfg = src_dir / "model_config.json"
        if not src_pt.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {src_pt}")

        out_name = f"{model_key}_fp16.pt"
        out_pt = OUT_DIR / out_name

        sd_fp16 = extract_state_dict(src_pt)
        torch.save(sd_fp16, out_pt)

        # Copy config JSON alongside
        if src_cfg.is_file():
            shutil.copy2(src_cfg, OUT_DIR / f"{model_key}_config.json")

        # Copy fp16 file to release_assets/ for direct GitHub Release upload
        shutil.copy2(out_pt, RELEASE_DIR / out_name)

        src_sz = src_pt.stat().st_size
        fp16_sz = out_pt.stat().st_size
        digest = sha256_file(out_pt)
        total_src += src_sz
        total_fp16 += fp16_sz

        manifest_files.append(
            {
                "model_key": model_key,
                "label": label,
                "filename": out_name,
                "size_bytes": fp16_sz,
                "sha256": digest,
                "url": f"{RELEASE_BASE_URL}/{out_name}",
            }
        )
        print(
            f"PACKED {model_key:22s}: {src_sz / 1e6:6.2f} MB -> {fp16_sz / 1e6:6.2f} MB | sha256={digest[:12]}..."
        )

    manifest = {
        "version": RELEASE_TAG,
        "benchmark_t2": {
            "macro_map": 81.45,
            "macro_f1": 68.79,
            "class_accuracy": 88.89,
            "clips": 120,
        },
        "release_base_url": RELEASE_BASE_URL,
        "files": manifest_files,
    }
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    shutil.copy2(manifest_path, RELEASE_DIR / "manifest.json")

    print(
        f"\nDONE: {total_src / 1e6:.2f} MB (fp32) -> {total_fp16 / 1e6:.2f} MB (fp16) across {len(manifest_files)} models."
    )
    print(f"Manifest written to: {manifest_path}")
    print(f"Release assets staged in: {RELEASE_DIR}")


if __name__ == "__main__":
    main()
