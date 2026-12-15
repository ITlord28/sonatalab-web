"""8-Model Multimodal Council V2.1 Recognizer (LLM-Guided Fusion 12x8: 3x 1D + 5x 2D).

Combines all eight V2.1 models trained on mir_12_multilabel_v2_1 (8,641 WAVs):
- Branch 1 (M01, 475 Librosa features): Tabular ResMLP (ASL), SVM-RBF, LightGBM
- Branch 2 (M02, 22.05 kHz): ConvNeXt-Tiny (DryMix), ConvNeXt-Tiny (AcousticMix)
- Branch 2 (M04, 22.05 / 16 kHz): AudioCRNN, PANNs CNN14-BiGRU-SED, MIT AST

Benchmarked on 120 real multi-instrument ensemble clips (T2):
- Full 8/8: 81.07% Macro-mAP | 66.56% Macro-F1 | 88.33% Class Accuracy (91.14% T1 mAP).
- Supports graceful degradation (or MUSIC_ENABLE_1D=0): missing models are skipped and
  each instrument row is automatically renormalized to sum to 1.0.
"""

from __future__ import annotations

import json
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from scipy.signal.windows import hann as scipy_hann

from ..config import CLASSES, COUNCIL_WEIGHTS_DIR, ENABLE_1D_BRANCH
from ..schemas import Candidate, InstrumentMeter, RecognitionResult, RecognitionWindow
from .ast_model import (
    AST_SR,
    MultiLabelAST,
    _default_device,
    _normalize_window,
    _resample_to_16k,
)
from .branch_1d import Branch1DRunner, extract_batch_475
from .fusion_math import (
    COUNCIL_2D_KEYS,
    COUNCIL_8_KEYS,
    aggregate_window_probs,
    build_all_instrument_meters,
    fuse_logit_simplex,
    renormalize_subset_weights,
    score_council_agreement,
    sigmoid,
)

logger = logging.getLogger(__name__)

SR_22K = 22050
N_SAMPLES_22K = 66150
HOP_22K = 33075  # 1.5 s hop for clips <= 60s
HOP_LONG_22K = 66150  # 3.0 s non-overlapping hop for clips > 60s (up to 10 min)
INFER_BATCH_SIZE = 16  # Caps peak GPU/MPS memory < 0.7 GB even on 10-minute clips

DEFAULT_AUDIO_CFG: dict[str, Any] = {
    "sr": 22050,
    "n_fft": 2048,
    "hop_length": 512,
    "n_mels": 128,
    "fmin": 20.0,
    "fmax": 11025.0,
    "instance_norm": True,
    "rms_target": 0.05,
    "max_peak": 0.99,
    "classes": list(CLASSES),
}


def _normalize_22k(
    chunk: np.ndarray, rms_target: float = 0.05, max_peak: float = 0.99
) -> np.ndarray:
    x = np.asarray(chunk, dtype=np.float32)
    if len(x) < N_SAMPLES_22K:
        x = np.pad(x, (0, N_SAMPLES_22K - len(x)))
    elif len(x) > N_SAMPLES_22K:
        x = x[:N_SAMPLES_22K]
    rms = float(np.sqrt(np.mean(x ** 2)))
    if rms > 1e-6:
        x = x * (rms_target / rms)
    peak = float(np.max(np.abs(x)))
    if peak > max_peak:
        x = x * (max_peak / peak)
    return x


# ---------------------------------------------------------------------------
# 2D Architectures matching V2.1 training checkpoints (100% offline, pretrained=False)
# ---------------------------------------------------------------------------


class TemporalAttentionHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int, drop_rate: float = 0.2):
        super().__init__()
        self.drop = nn.Dropout(drop_rate)
        self.att_conv = nn.Conv1d(in_features, num_classes, kernel_size=1)
        self.cls_conv = nn.Conv1d(in_features, num_classes, kernel_size=1)

    def forward(self, feat_map: torch.Tensor) -> torch.Tensor:
        x_t = self.drop(feat_map.mean(dim=2))
        att_weights = F.softmax(self.att_conv(x_t), dim=-1)
        return (att_weights * self.cls_conv(x_t)).sum(dim=-1)


class ConvNeXtAudioGD3(nn.Module):
    def __init__(
        self,
        cfg: dict[str, Any],
        model_name: str = "convnext_tiny.fb_in22k_ft_in1k",
        drop_rate: float = 0.2,
        hop_length: int = 256,
    ):
        super().__init__()
        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=int(cfg["sr"]),
            n_fft=int(cfg["n_fft"]),
            hop_length=int(hop_length),
            n_mels=int(cfg["n_mels"]),
            f_min=float(cfg["fmin"]),
            f_max=float(cfg["fmax"]),
            power=2.0,
        )
        self.amp_to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80.0)
        self.instance_norm = bool(cfg.get("instance_norm", True))
        self.backbone = timm.create_model(
            model_name, pretrained=False, in_chans=1, num_classes=0, drop_rate=drop_rate
        )
        self.head = TemporalAttentionHead(
            self.backbone.num_features, len(cfg["classes"]), drop_rate=drop_rate
        )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        mel = self.amp_to_db(self.melspec(wav.float()))
        if self.instance_norm:
            mel = (mel - mel.mean(dim=(1, 2), keepdim=True)) / (
                mel.std(dim=(1, 2), keepdim=True) + 1e-6
            )
        return self.head(self.backbone.forward_features(mel.unsqueeze(1)))


def _hz_to_mel(hz: Any) -> Any:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: Any) -> Any:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_filterbank(
    sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float
) -> torch.Tensor:
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    hz_pts = _mel_to_hz(
        np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2, dtype=np.float64)
    )
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        lower = (fft_freqs - f_l) / max(f_c - f_l, 1e-12)
        upper = (f_r - fft_freqs) / max(f_r - f_c, 1e-12)
        fb[m] = (
            np.maximum(0.0, np.minimum(lower, upper)) * (2.0 / max(f_r - f_l, 1e-12))
        ).astype(np.float32)
    return torch.from_numpy(fb)


class LogMelFrontend(nn.Module):
    def __init__(self, audio_cfg: dict[str, Any]):
        super().__init__()
        self.n_fft = int(audio_cfg["n_fft"])
        self.hop_length = int(audio_cfg["hop_length"])
        self.register_buffer("window", torch.hann_window(self.n_fft, dtype=torch.float32))
        self.register_buffer(
            "mel_fb",
            _build_mel_filterbank(
                int(audio_cfg["sr"]),
                self.n_fft,
                int(audio_cfg["n_mels"]),
                float(audio_cfg["fmin"]),
                float(audio_cfg["fmax"]),
            ),
        )

    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        stft = torch.stft(
            wav.float(),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            return_complex=True,
        )
        mel = torch.matmul(self.mel_fb, stft.abs().pow(2))
        log_mel = 10.0 * torch.log10(mel.clamp_min(1e-10))
        normed = (log_mel - log_mel.mean(dim=(-2, -1), keepdim=True)) / (
            log_mel.std(dim=(-2, -1), keepdim=True) + 1e-6
        )
        return normed.unsqueeze(1)


class ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, pool_size: tuple[int, int] = (2, 2), drop: float = 0.15):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.pool = nn.MaxPool2d(pool_size)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.pool(self.act(self.bn(self.conv(x)))))


class MultiLabelAudioCRNN(nn.Module):
    def __init__(self, num_classes: int = 12):
        super().__init__()
        self.b1 = ConvBlock(1, 32, (2, 1), 0.10)
        self.b2 = ConvBlock(32, 64, (2, 1), 0.15)
        self.b3 = ConvBlock(64, 128, (2, 2), 0.20)
        self.b4 = ConvBlock(128, 128, (2, 2), 0.20)
        self.rnn = nn.GRU(
            1024, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25
        )
        self.frame_proj = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.30),
        )
        self.attn_logits = nn.Linear(128, num_classes)
        self.frame_logits = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.b4(self.b3(self.b2(self.b1(x))))
        b, c, f, t = feat.size()
        seq = feat.permute(0, 3, 1, 2).contiguous().view(b, t, c * f)
        rnn_out, _ = self.rnn(seq)
        h = self.frame_proj(rnn_out)
        weights = F.softmax(self.attn_logits(h), dim=1)
        return (self.frame_logits(h) * weights).sum(dim=1)


def _hz_to_mel_slaney(freq: Any) -> np.ndarray:
    f_min, f_sp = 0.0, 200.0 / 3.0
    min_log_hz, min_log_mel = 1000.0, (1000.0 - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    freq_arr = np.asarray(freq, dtype=np.float64)
    return np.where(
        freq_arr >= min_log_hz,
        min_log_mel + np.log(np.maximum(freq_arr, min_log_hz) / min_log_hz) / logstep,
        (freq_arr - f_min) / f_sp,
    )


def _mel_to_hz_slaney(mels: Any) -> np.ndarray:
    f_min, f_sp = 0.0, 200.0 / 3.0
    min_log_hz, min_log_mel = 1000.0, (1000.0 - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    mels_arr = np.asarray(mels, dtype=np.float64)
    return np.where(
        mels_arr >= min_log_mel,
        min_log_hz * np.exp(logstep * np.maximum(mels_arr - min_log_mel, 0.0)),
        f_min + f_sp * mels_arr,
    )


def _build_slaney_fb(
    sr: int = 16000, n_fft: int = 512, n_mels: int = 64, fmin: float = 50.0, fmax: float = 8000.0
) -> np.ndarray:
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, float(sr) / 2.0, n_freqs, dtype=np.float64)
    hz_pts = _mel_to_hz_slaney(
        np.linspace(_hz_to_mel_slaney(fmin), _hz_to_mel_slaney(fmax), n_mels + 2, dtype=np.float64)
    )
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        f_l, f_c, f_r = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        lower = (fft_freqs - f_l) / max(f_c - f_l, 1e-12)
        upper = (f_r - fft_freqs) / max(f_r - f_c, 1e-12)
        fb[m] = (
            np.maximum(0.0, np.minimum(lower, upper)) * (2.0 / max(f_r - f_l, 1e-12))
        ).astype(np.float32)
    return fb


class PureSTFT(nn.Module):
    def __init__(self, n_fft: int = 512, hop_length: int = 160, win_length: int = 512, center: bool = True, pad_mode: str = "reflect"):
        super().__init__()
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.center = bool(center)
        self.pad_mode = str(pad_mode)
        win = scipy_hann(int(win_length), sym=False).astype(np.float64)
        k, n = np.meshgrid(np.arange(self.n_fft), np.arange(self.n_fft))
        dft = np.exp(-2j * np.pi * k * n / float(self.n_fft))
        out_ch = self.n_fft // 2 + 1
        self.conv_real = nn.Conv1d(1, out_ch, kernel_size=self.n_fft, stride=self.hop_length, bias=False)
        self.conv_imag = nn.Conv1d(1, out_ch, kernel_size=self.n_fft, stride=self.hop_length, bias=False)
        self.conv_real.weight.data = torch.from_numpy(
            np.real(dft[:, :out_ch] * win[:, None]).T[:, None, :].copy()
        ).float()
        self.conv_imag.weight.data = torch.from_numpy(
            np.imag(dft[:, :out_ch] * win[:, None]).T[:, None, :].copy()
        ).float()

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = wav[:, None, :]
        if self.center:
            x = F.pad(x, pad=(self.n_fft // 2, self.n_fft // 2), mode=self.pad_mode)
        return (
            self.conv_real(x)[:, None, :, :].transpose(2, 3),
            self.conv_imag(x)[:, None, :, :].transpose(2, 3),
        )


class PureSpectrogram(nn.Module):
    def __init__(self, n_fft: int = 512, hop_length: int = 160):
        super().__init__()
        self.stft = PureSTFT(n_fft=n_fft, hop_length=hop_length, win_length=n_fft)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        real, imag = self.stft(wav)
        return real.pow(2) + imag.pow(2)


class PureLogmelFilterBank(nn.Module):
    def __init__(self, sr: int = 16000, n_fft: int = 512, n_mels: int = 64, fmin: float = 50.0, fmax: float = 8000.0, ref: float = 1.0, amin: float = 1e-10):
        super().__init__()
        self.ref = float(ref)
        self.amin = float(amin)
        fb = _build_slaney_fb(sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
        self.melW = nn.Parameter(torch.from_numpy(fb.T.copy()), requires_grad=False)

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        mel = torch.matmul(spec, self.melW)
        return 10.0 * torch.log10(mel.clamp_min(self.amin)) - 10.0 * math.log10(
            max(self.amin, self.ref)
        )


class PANNsConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, 1, 1, bias=False)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.bn2 = nn.BatchNorm2d(out_c)

    def forward(self, x: torch.Tensor, pool_size: tuple[int, int] = (2, 2)) -> torch.Tensor:
        x = F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))))
        return F.avg_pool2d(x, kernel_size=pool_size) if pool_size != (1, 1) else x


class MultiLabelCnn14SED(nn.Module):
    def __init__(self, num_classes: int = 12):
        super().__init__()
        self.spectrogram_extractor = PureSpectrogram(n_fft=512, hop_length=160)
        self.logmel_extractor = PureLogmelFilterBank(
            sr=16000, n_fft=512, n_mels=64, fmin=50.0, fmax=8000.0
        )
        self.bn0 = nn.BatchNorm2d(64)
        self.conv_block1 = PANNsConvBlock(1, 64)
        self.conv_block2 = PANNsConvBlock(64, 128)
        self.conv_block3 = PANNsConvBlock(128, 256)
        self.conv_block4 = PANNsConvBlock(256, 512)
        self.conv_block5 = PANNsConvBlock(512, 1024)
        self.conv_block6 = PANNsConvBlock(1024, 2048)
        self.fc1 = nn.Linear(2048, 2048, bias=True)
        self.head_proj = nn.Sequential(nn.Linear(2048, 256), nn.LayerNorm(256), nn.GELU())
        self.temporal_rnn = nn.GRU(256, 128, num_layers=1, batch_first=True, bidirectional=True)
        self.head_drop = nn.Dropout(0.30)
        self.head_norm = nn.LayerNorm(256)
        self.attn_logits = nn.Linear(256, num_classes)
        self.frame_logits = nn.Linear(256, num_classes)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        logmel = self.logmel_extractor(self.spectrogram_extractor(wav.float()))
        x = self.bn0(logmel.transpose(1, 3)).transpose(1, 3)
        x = self.conv_block1(x, (2, 2))
        x = self.conv_block2(x, (2, 2))
        x = self.conv_block3(x, (2, 2))
        x = self.conv_block4(x, (2, 2))
        x = self.conv_block5(x, (2, 2))
        x = self.conv_block6(x, (1, 1))
        x = torch.mean(x, dim=3)
        x = F.max_pool1d(x, 3, 1, 1) + F.avg_pool1d(x, 3, 1, 1)
        seq = F.relu(self.fc1(x.transpose(1, 2)))
        proj = self.head_proj(seq)
        rnn_out, _ = self.temporal_rnn(proj)
        h = self.head_norm(proj + self.head_drop(rnn_out))
        attn_w = F.softmax(torch.clamp(self.attn_logits(h), -10.0, 10.0), dim=1)
        return (self.frame_logits(h) * attn_w).sum(dim=1)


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


def _remap_ast_state_dict(sd: dict[str, torch.Tensor], target_keys: set[str]) -> dict[str, torch.Tensor]:
    if any(k.startswith("backbone.audio_spectrogram_transformer.encoder.layer.") for k in target_keys):
        out: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            nk = k.replace(
                "backbone.audio_spectrogram_transformer.layers.",
                "backbone.audio_spectrogram_transformer.encoder.layer.",
            )
            nk = nk.replace(".attention.q_proj.", ".attention.attention.query.")
            nk = nk.replace(".attention.k_proj.", ".attention.attention.key.")
            nk = nk.replace(".attention.v_proj.", ".attention.attention.value.")
            nk = nk.replace(".attention.o_proj.", ".attention.output.dense.")
            nk = nk.replace(".mlp.fc1.", ".intermediate.dense.")
            nk = nk.replace(".mlp.fc2.", ".output.dense.")
            out[nk] = v
        return out
    return sd


def _read_temps(cfg_path: Path, classes: list[str]) -> np.ndarray:
    if not cfg_path.is_file():
        return np.ones(len(classes), dtype=np.float32)
    mc = json.loads(cfg_path.read_text(encoding="utf-8"))
    temps = mc.get("temperatures")
    if not temps:
        return np.ones(len(classes), dtype=np.float32)
    return np.array([float(temps[c]) for c in classes], dtype=np.float32)


class CouncilV21Recognizer:
    """8-Model Multimodal Council V2.1 recognizer (LLM-Guided Fusion 12x8)."""

    name = "LLM-Guided Fusion V2.1 (8/8 models)"

    def __init__(
        self,
        weights_root: Path = COUNCIL_WEIGHTS_DIR,
        enable_1d: bool | None = None,
    ) -> None:
        self.weights_root = Path(weights_root)
        cfg_p = self.weights_root / "fusion_config_v21.json"
        if not cfg_p.is_file():
            raise FileNotFoundError(f"Missing fusion_config_v21.json in {self.weights_root}")

        self.fcfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        self.classes: list[str] = list(self.fcfg["classes"])
        self.full_model_keys: list[str] = list(self.fcfg["model_keys"])
        self.full_weights = np.array(self.fcfg["weights_12x8"], dtype=np.float32)
        self.thresholds = np.array(self.fcfg["thresholds_12_oof"], dtype=np.float32)

        audio_cfg_p = self.weights_root / "audio_config.json"
        self.audio_cfg = (
            json.loads(audio_cfg_p.read_text(encoding="utf-8"))
            if audio_cfg_p.is_file()
            else dict(DEFAULT_AUDIO_CFG)
        )
        self.device = _default_device()

        self.models: dict[str, tuple[nn.Module, np.ndarray | None, str]] = {}
        self.crnn_fe: LogMelFrontend | None = None
        self.branch_1d: Branch1DRunner | None = None

        use_1d = ENABLE_1D_BRANCH if enable_1d is None else bool(enable_1d)
        if use_1d:
            runner = Branch1DRunner(self.weights_root, self.device, num_classes=len(self.classes))
            if runner.has_models:
                self.branch_1d = runner
            else:
                logger.info("No 1D V2.1 weights found in %s; running 2D-only subset.", self.weights_root)

        self._load_all_available()
        loaded_2d = [k for k in COUNCIL_2D_KEYS if k in self.models]
        loaded_1d = list(self.branch_1d.active_keys) if self.branch_1d is not None else []
        loaded_set = set(loaded_1d) | set(loaded_2d)
        if not loaded_set:
            raise FileNotFoundError(
                f"No V2.1 council weights found in {self.weights_root}. "
                "Run `python backend/scripts/download_weights.py` to fetch weights from GitHub Release."
            )

        self.active_2d_keys: list[str] = loaded_2d
        self.active_keys: list[str] = [k for k in COUNCIL_8_KEYS if k in loaded_set]
        self.weights_active = renormalize_subset_weights(
            self.full_weights, self.full_model_keys, self.active_keys
        )
        self.name = f"LLM-Guided Fusion V2.1 ({len(self.active_keys)}/8 models)"
        logger.info("Loaded %s on %s: %s", self.name, self.device, ", ".join(self.active_keys))

    def _find_weight_file(self, model_key: str) -> Path | None:
        for cand in (
            self.weights_root / f"{model_key}_fp16.pt",
            self.weights_root / model_key / "fold_1_fp16.pt",
            self.weights_root / model_key / "fold_1.pt",
        ):
            if cand.is_file():
                return cand
        return None

    def _load_all_available(self) -> None:
        # 1. ConvNeXt DryMix (22k)
        p = self._find_weight_file("M02_convnext_dry")
        if p:
            m = ConvNeXtAudioGD3(self.audio_cfg, hop_length=256).to(self.device)
            m.load_state_dict(_load_fp32_sd(p), strict=True)
            m.eval()
            self.models["M02_convnext_dry"] = (m, None, "22k")

        # 2. ConvNeXt AcousticMix (22k)
        p = self._find_weight_file("M02_convnext_acoustic")
        if p:
            m = ConvNeXtAudioGD3(self.audio_cfg, hop_length=256).to(self.device)
            m.load_state_dict(_load_fp32_sd(p), strict=True)
            m.eval()
            self.models["M02_convnext_acoustic"] = (m, None, "22k")

        # 3. AudioCRNN (22k + LogMelFrontend)
        p = self._find_weight_file("M04_audiocrnn")
        if p:
            self.crnn_fe = LogMelFrontend(self.audio_cfg).to(self.device).eval()
            m = MultiLabelAudioCRNN(len(self.classes)).to(self.device)
            m.load_state_dict(_load_fp32_sd(p), strict=True)
            m.eval()
            temps = _read_temps(self.weights_root / "M04_audiocrnn_config.json", self.classes)
            self.models["M04_audiocrnn"] = (m, temps, "crnn")

        # 4. PANNs CNN14-BiGRU-SED (16k)
        p = self._find_weight_file("M04_cnn14_bigru_sed")
        if p:
            m = MultiLabelCnn14SED(len(self.classes)).to(self.device)
            m.load_state_dict(_load_fp32_sd(p), strict=True)
            m.eval()
            temps = _read_temps(self.weights_root / "M04_cnn14_bigru_sed_config.json", self.classes)
            self.models["M04_cnn14_bigru_sed"] = (m, temps, "16k")

        # 5. MIT AST (16k)
        p = self._find_weight_file("M04_mit_ast")
        if p:
            ast_cfg_p = self.weights_root / "M04_mit_ast_config.json"
            ast_cfg = json.loads(ast_cfg_p.read_text(encoding="utf-8")) if ast_cfg_p.is_file() else {}
            m = MultiLabelAST(
                num_classes=len(self.classes),
                max_length=int(ast_cfg.get("max_length", 306)),
                mean=float(ast_cfg.get("ast_mean", -4.2677393)),
                std=float(ast_cfg.get("ast_std", 4.5689974)),
            ).to(self.device)
            sd = _load_fp32_sd(p)
            sd = _remap_ast_state_dict(sd, set(m.state_dict().keys()))
            m.load_state_dict(sd, strict=True)
            m.eval()
            temps = _read_temps(ast_cfg_p, self.classes)
            self.models["M04_mit_ast"] = (m, temps, "16k")

    @torch.inference_mode()
    def predict_windows(
        self, chunks_22k: list[np.ndarray], chunks_16k: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run every active council model in bounded mini-batches of 3 s windows.

        When an accelerator (MPS/CUDA) is active, CPU extraction of the 475-dim 1D
        features overlaps the 2D neural mini-batch loop (PyTorch/MPS stays strictly
        on the caller thread to avoid Metal/CUDA concurrency hazards).

        Returns:
            (fused_probs [W, 12], per_model_probs [M, W, 12])
        """
        n_win = len(chunks_22k)
        use_1d = self.branch_1d is not None and self.branch_1d.has_models
        overlap_cpu_1d = use_1d and bool(self.active_2d_keys) and self.device.type != "cpu"
        cpu = os.cpu_count() or 4

        feat_pool: ThreadPoolExecutor | None = None
        feat_future = None
        x_475: np.ndarray | None = None

        if overlap_cpu_1d:
            # Leave ~2 cores free for the caller thread driving MPS/CUDA dispatch
            feat_workers = min(6, max(2, cpu - 2))
            feat_pool = ThreadPoolExecutor(max_workers=1)
            feat_future = feat_pool.submit(extract_batch_475, chunks_22k, feat_workers)
        elif use_1d:
            x_475 = extract_batch_475(chunks_22k, max_workers=min(4, max(1, cpu)))

        probs_by_key: dict[str, np.ndarray] = {}
        try:
            if self.active_2d_keys:
                per_2d_batches: list[list[np.ndarray]] = [[] for _ in self.active_2d_keys]
                for b0 in range(0, n_win, INFER_BATCH_SIZE):
                    b1 = min(n_win, b0 + INFER_BATCH_SIZE)
                    b22 = torch.from_numpy(np.stack(chunks_22k[b0:b1], axis=0)).to(self.device)
                    b16 = torch.from_numpy(np.stack(chunks_16k[b0:b1], axis=0)).to(self.device)
                    crnn_mel = self.crnn_fe(b22) if self.crnn_fe is not None else None

                    for m_idx, key in enumerate(self.active_2d_keys):
                        model, temps, inp_kind = self.models[key]
                        if inp_kind == "22k":
                            logits = model(b22).float().cpu().numpy()
                        elif inp_kind == "crnn":
                            logits = model(crnn_mel).float().cpu().numpy()
                        else:
                            logits = model(b16).float().cpu().numpy()
                        if temps is not None:
                            logits = logits / temps[None, :]
                        per_2d_batches[m_idx].append(sigmoid(logits).astype(np.float32))

                for m_idx, key in enumerate(self.active_2d_keys):
                    probs_by_key[key] = np.concatenate(per_2d_batches[m_idx], axis=0)

            if feat_future is not None:
                x_475 = feat_future.result()
        finally:
            if feat_pool is not None:
                feat_pool.shutdown(wait=True)

        if use_1d and x_475 is not None:
            assert self.branch_1d is not None
            probs_by_key.update(self.branch_1d.predict_features(x_475))

        probs_stack = np.stack([probs_by_key[k] for k in self.active_keys], axis=0)  # (M, W, 12)
        fused = fuse_logit_simplex(probs_stack, self.weights_active)  # (W, 12)
        return fused, probs_stack

    @torch.inference_mode()
    def recognize(self, y: np.ndarray, sr: int) -> RecognitionResult:
        wav_22k = _resample_to_16k(y, sr, SR_22K) if sr != SR_22K else y.astype(np.float32, copy=False)
        total_s = len(wav_22k) / SR_22K
        hop = HOP_LONG_22K if total_s > 60.0 else HOP_22K
        last = max(0, len(wav_22k) - N_SAMPLES_22K)
        starts = list(range(0, last + 1, hop))
        if starts[-1] != last and (last - starts[-1]) >= SR_22K * 0.4:
            starts.append(last)

        rms_target = float(self.audio_cfg.get("rms_target", 0.05))
        max_peak = float(self.audio_cfg.get("max_peak", 0.99))

        chunks_22k: list[np.ndarray] = []
        chunks_16k: list[np.ndarray] = []
        spans: list[tuple[float, float]] = []
        for st in starts:
            seg = wav_22k[st : st + N_SAMPLES_22K]
            if float(np.sqrt(np.mean(seg ** 2))) <= 1e-5:
                continue
            w22 = _normalize_22k(seg, rms_target=rms_target, max_peak=max_peak)
            w16 = _normalize_window(_resample_to_16k(w22, SR_22K, AST_SR), rms_target=rms_target, max_peak=max_peak)
            chunks_22k.append(w22)
            chunks_16k.append(w16)
            spans.append((round(st / SR_22K, 2), round(min(total_s, (st + N_SAMPLES_22K) / SR_22K), 2)))

        if not chunks_22k:
            return RecognitionResult(
                status="ok",
                model_name=self.name,
                active_models=list(self.active_keys),
                windows=[],
                summary=[],
            )

        fused_w, stack_mw = self.predict_windows(chunks_22k, chunks_16k)

        windows: list[RecognitionWindow] = []
        for idx, (s0, s1) in enumerate(spans):
            row = fused_w[idx]
            active_ids = [i for i in range(len(self.classes)) if row[i] >= self.thresholds[i]]
            if not active_ids:
                best_i = int(np.argmax(row))
                if row[best_i] >= 0.25:
                    active_ids = [best_i]
            active_ids.sort(key=lambda i: float(row[i]), reverse=True)
            windows.append(
                RecognitionWindow(
                    start_s=s0,
                    end_s=s1,
                    top=[Candidate(label=self.classes[i], score=round(float(row[i]), 4)) for i in active_ids[:4]],
                )
            )

        agg_fused = aggregate_window_probs(fused_w)
        agg_per_model = np.stack([aggregate_window_probs(stack_mw[m]) for m in range(len(self.active_keys))], axis=0)
        scored = score_council_agreement(
            fused_agg=agg_fused,
            per_model_agg=agg_per_model,
            model_keys=self.active_keys,
            classes=self.classes,
            thresholds=self.thresholds,
        )
        detected_set = {item["label"] for item in scored}
        all_meters = build_all_instrument_meters(
            fused_w=fused_w,
            per_model_w=stack_mw,
            model_keys=self.active_keys,
            classes=self.classes,
            thresholds=self.thresholds,
            detected_labels=detected_set,
            window_starts_s=[s0 for s0, _ in spans],
        )

        return RecognitionResult(
            status="ok",
            model_name=self.name,
            active_models=list(self.active_keys),
            windows=windows,
            summary=[Candidate(**item) for item in scored],
            all_scores=[InstrumentMeter(**m) for m in all_meters],
        )
