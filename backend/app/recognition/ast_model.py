"""Multi-label MIT Audio Spectrogram Transformer (M04_mit_ast) recognizer.

Highest-performing single model across projectMusic benchmarks:
- Test Macro-mAP: 90.62% (Solo k=1: 96.01%, Duo k=2: 91.60%, Trio k=3: 85.28%)
- Test Macro-F1: 82.19%, Micro-F1: 82.05%, Dan Bau AP: 88.96%
Runs 100% offline from sharded float16 weights inside backend/weights/m04_mit_ast/.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np
from scipy.signal import resample, resample_poly
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ASTConfig, ASTForAudioClassification
from transformers.audio_utils import mel_filter_bank, window_function

from ..config import CLASSES, WEIGHTS_DIR
from ..schemas import Candidate, InstrumentMeter, RecognitionResult, RecognitionWindow
from .fusion_math import aggregate_window_probs, build_all_instrument_meters

AST_SR = 16000
AST_N_SAMPLES = 48000  # 3.0 seconds @ 16 kHz
AST_HOP_SAMPLES = 24000  # 1.5 seconds hop for <= 60s
AST_HOP_LONG_SAMPLES = 48000  # 3.0 seconds hop for > 60s
AST_BATCH_SIZE = 16
AST_MAX_LENGTH = 306


def _default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _resample_to_16k(wav_f32: np.ndarray, src_sr: int, target_sr: int = AST_SR) -> np.ndarray:
    if src_sr == target_sr or wav_f32.size <= 1:
        return wav_f32.astype(np.float32, copy=False)
    g = math.gcd(int(target_sr), int(src_sr))
    up, down = int(target_sr) // g, int(src_sr) // g
    if down <= 1000:
        return resample_poly(wav_f32, up, down).astype(np.float32)
    new_len = max(1, int(round(len(wav_f32) * target_sr / src_sr)))
    return resample(wav_f32, new_len).astype(np.float32)


def _normalize_window(chunk: np.ndarray, rms_target: float = 0.05, max_peak: float = 0.99) -> np.ndarray:
    x = np.asarray(chunk, dtype=np.float32)
    if len(x) < AST_N_SAMPLES:
        x = np.pad(x, (0, AST_N_SAMPLES - len(x)))
    elif len(x) > AST_N_SAMPLES:
        x = x[:AST_N_SAMPLES]
    rms = float(np.sqrt(np.mean(x ** 2)))
    if rms > 1e-6:
        x = x * (rms_target / rms)
    peak = float(np.max(np.abs(x)))
    if peak > max_peak:
        x = x * (max_peak / peak)
    return x


class ASTKaldiFbankFrontend(nn.Module):
    """Exact float32 Kaldi fbank frontend matching M04_mit_ast training notebook."""

    def __init__(
        self,
        sr: int = AST_SR,
        frame_length: int = 400,
        hop_length: int = 160,
        fft_length: int = 512,
        num_mel_bins: int = 128,
        max_length: int = AST_MAX_LENGTH,
        mean: float = -4.2677393,
        std: float = 4.5689974,
    ) -> None:
        super().__init__()
        self.sr = int(sr)
        self.frame_length = int(frame_length)
        self.hop_length = int(hop_length)
        self.fft_length = int(fft_length)
        self.num_mel_bins = int(num_mel_bins)
        self.max_length = int(max_length)
        self.mean = float(mean)
        self.std = float(std)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fb = mel_filter_bank(
                num_frequency_bins=self.fft_length // 2 + 1,
                num_mel_filters=self.num_mel_bins,
                min_frequency=20,
                max_frequency=self.sr // 2,
                sampling_rate=self.sr,
                norm=None,
                mel_scale="kaldi",
                triangularize_in_mel_space=True,
            ).astype(np.float32)
        win = window_function(self.frame_length, "hann", periodic=False).astype(np.float32)
        self.register_buffer("mel_fb", torch.from_numpy(fb))
        self.register_buffer("window", torch.from_numpy(win))

    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        x = wav.float()
        frames = x.unfold(-1, self.frame_length, self.hop_length)
        frames = frames - frames.mean(dim=-1, keepdim=True)
        pre = torch.cat(
            [frames[..., :1] * (1.0 - 0.97), frames[..., 1:] - 0.97 * frames[..., :-1]],
            dim=-1,
        )
        spec = torch.fft.rfft(pre * self.window, n=self.fft_length, dim=-1).abs().pow(2.0)
        mel = torch.matmul(spec, self.mel_fb).clamp_min(1.192092955078125e-07).log()
        n_frames = mel.shape[1]
        if n_frames < self.max_length:
            mel = F.pad(mel, (0, 0, 0, self.max_length - n_frames))
        elif n_frames > self.max_length:
            mel = mel[:, : self.max_length, :]
        return (mel - self.mean) / (self.std * 2.0)


class MultiLabelAST(nn.Module):
    """Offline MultiLabelAST architecture matching saved M04_mit_ast checkpoint."""

    def __init__(
        self,
        num_classes: int = 12,
        max_length: int = AST_MAX_LENGTH,
        mean: float = -4.2677393,
        std: float = 4.5689974,
        num_mel_bins: int = 128,
    ) -> None:
        super().__init__()
        self.fbank_frontend = ASTKaldiFbankFrontend(
            sr=AST_SR,
            num_mel_bins=num_mel_bins,
            max_length=max_length,
            mean=mean,
            std=std,
        )
        cfg = ASTConfig(
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            patch_size=16,
            frequency_stride=10,
            time_stride=10,
            num_mel_bins=num_mel_bins,
            max_length=max_length,
            num_labels=num_classes,
        )
        self.backbone = ASTForAudioClassification(cfg)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        fbank = self.fbank_frontend(wav)
        return self.backbone(input_values=fbank).logits


def _load_sharded_state_dict(weights_dir: Path) -> dict[str, torch.Tensor]:
    parts = sorted(weights_dir.glob("fold_*_part*.pt"))
    if parts:
        merged: dict[str, torch.Tensor] = {}
        for part in parts:
            shard = torch.load(part, map_location="cpu", weights_only=True)
            merged.update(shard)
        return merged
    single = weights_dir / "fold_1.pt"
    if single.is_file():
        return torch.load(single, map_location="cpu", weights_only=True)
    raise FileNotFoundError(f"No M04_mit_ast weights found in {weights_dir}")


class ASTRecognizer:
    """Multi-label 12-instrument recognizer backed by M04_mit_ast (fold 1, 90.62% Test mAP)."""

    name = "M04_mit_ast"

    def __init__(self, weights_dir: Path = WEIGHTS_DIR) -> None:
        self.weights_dir = Path(weights_dir)
        cfg_path = self.weights_dir / "model_config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing model_config.json in {self.weights_dir}")
        self.cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.classes: list[str] = list(self.cfg.get("classes", CLASSES))
        self.temperatures = np.array(
            [float(self.cfg["temperatures"][c]) for c in self.classes], dtype=np.float32
        )
        self.thresholds = np.array(
            [float(x) for x in self.cfg["thresholds"]], dtype=np.float32
        )
        audio_cfg = self.cfg.get("audio_config", {})
        self.rms_target = float(audio_cfg.get("rms_target", 0.05))
        self.max_peak = float(audio_cfg.get("max_peak", 0.99))

        self.device = _default_device()
        self.model = MultiLabelAST(
            num_classes=len(self.classes),
            max_length=int(self.cfg.get("max_length", AST_MAX_LENGTH)),
            mean=float(self.cfg.get("ast_mean", -4.2677393)),
            std=float(self.cfg.get("ast_std", 4.5689974)),
            num_mel_bins=int(audio_cfg.get("num_mel_bins", 128)),
        )
        raw_state = _load_sharded_state_dict(self.weights_dir)
        # Cast fp16 stored weights cleanly to float32 for rock-solid CPU/MPS inference
        state_f32 = {
            k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
            for k, v in raw_state.items()
        }
        self.model.load_state_dict(state_f32, strict=True)
        self.model.eval().to(self.device)

    @torch.inference_mode()
    def recognize(self, y: np.ndarray, sr: int) -> RecognitionResult:
        wav_16k = _resample_to_16k(y, sr, AST_SR)
        total_s = len(wav_16k) / AST_SR

        hop = AST_HOP_LONG_SAMPLES if total_s > 60.0 else AST_HOP_SAMPLES
        last = max(0, len(wav_16k) - AST_N_SAMPLES)
        starts = list(range(0, last + 1, hop))
        if starts[-1] != last and (last - starts[-1]) >= AST_SR * 0.4:
            starts.append(last)

        chunks: list[np.ndarray] = []
        spans: list[tuple[float, float]] = []
        for st in starts:
            seg = wav_16k[st : st + AST_N_SAMPLES]
            if float(np.sqrt(np.mean(seg ** 2))) <= 1e-5:
                continue
            chunks.append(_normalize_window(seg, self.rms_target, self.max_peak))
            spans.append((round(st / AST_SR, 2), round(min(total_s, (st + AST_N_SAMPLES) / AST_SR), 2)))

        if not chunks:
            return RecognitionResult(
                status="ok",
                model_name="MIT AST (Test mAP 90.6%)",
                windows=[],
                summary=[],
            )

        logit_parts: list[np.ndarray] = []
        for b0 in range(0, len(chunks), AST_BATCH_SIZE):
            batch = torch.from_numpy(np.stack(chunks[b0 : b0 + AST_BATCH_SIZE], axis=0)).to(self.device)
            logit_parts.append(self.model(batch).float().cpu().numpy())
        logits = np.concatenate(logit_parts, axis=0)  # (W, 12)
        scaled = logits / self.temperatures[None, :]
        probs = 1.0 / (1.0 + np.exp(-np.clip(scaled, -30.0, 30.0)))  # (W, 12)

        # Build per-window detections
        windows: list[RecognitionWindow] = []
        for idx, (s0, s1) in enumerate(spans):
            row = probs[idx]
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

        agg = aggregate_window_probs(probs)

        detected_ids = [i for i in range(len(self.classes)) if agg[i] >= self.thresholds[i]]
        if not detected_ids:
            best_i = int(np.argmax(agg))
            if agg[best_i] >= 0.25:
                detected_ids = [best_i]
        detected_ids.sort(key=lambda i: float(agg[i]), reverse=True)

        summary = [
            Candidate(label=self.classes[i], score=round(float(agg[i]), 4))
            for i in detected_ids
        ]
        all_meters = build_all_instrument_meters(
            fused_w=probs,
            per_model_w=probs[None, :, :],
            model_keys=["M04_mit_ast"],
            classes=self.classes,
            thresholds=self.thresholds,
            detected_labels={c.label for c in summary},
            window_starts_s=[s0 for s0, _ in spans],
        )

        return RecognitionResult(
            status="ok",
            model_name="MIT AST (Test mAP 90.6%)",
            active_models=["M04_mit_ast"],
            windows=windows,
            summary=summary,
            all_scores=[InstrumentMeter(**m) for m in all_meters],
        )
