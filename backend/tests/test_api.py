import io

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.config import CLASSES, SR
from app.main import app

client = TestClient(app)


def _wav_bytes(dur_s: float = 2.0, freq_hz: float = 440.0) -> bytes:
    t = np.arange(int(SR * dur_s), dtype=np.float64) / SR
    y = (0.25 * np.sin(2 * np.pi * freq_hz * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, y, SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_health_and_instruments_bilingual():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["max_seconds"] == 10.0
    assert body["recognizer"] in (
        "LLM-Guided Fusion V2.1 (8/8 models)",
        "LLM-Guided Fusion V2.1 (5/8 models)",
        "M04_mit_ast",
    )
    assert body["recognizer_configured"] is True

    r2 = client.get("/api/instruments")
    assert r2.status_code == 200
    insts = r2.json()["instruments"]
    assert len(insts) == len(CLASSES) == 12
    for inst in insts:
        assert inst["name"]["vi"] and inst["name"]["en"]
        assert inst["origin"]["vi"] and inst["origin"]["en"]
        assert inst["quick_guide"]["how_it_sounds"]["vi"]
        assert inst["quick_guide"]["how_it_sounds"]["en"]


def test_analyze_upload_and_midi_download():
    wav = _wav_bytes(dur_s=2.0, freq_hz=440.0)
    r = client.post(
        "/api/analyze",
        files={"file": ("sine_a4.wav", wav, "audio/wav")},
        data={"start_s": "0", "mode": "auto"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["summary"]["effective_mode"] == "monophonic"
    assert data["summary"]["pitch_range"]["median_note"] == "A4"
    assert data["recognition"]["status"] == "ok"
    assert len(data["l2_windows"]) >= 1
    assert len(data["l2_windows"][0]["features"]) == 127

    r_midi = client.get(data["midi_url"])
    assert r_midi.status_code == 200
    assert r_midi.headers["content-type"].startswith("audio/midi")
    assert r_midi.content[:4] == b"MThd"


def test_analyze_trims_over_10s():
    wav = _wav_bytes(dur_s=12.5, freq_hz=330.0)
    r = client.post(
        "/api/analyze",
        files={"file": ("long.wav", wav, "audio/wav")},
        data={"start_s": "1.0", "duration_s": "15.0", "mode": "mono"},
    )
    assert r.status_code == 200
    audio = r.json()["audio"]
    assert audio["was_trimmed"] is True
    assert audio["analyzed_duration_s"] <= 10.05


def test_analyze_corrupted_file_returns_400_bilingual():
    r = client.post(
        "/api/analyze",
        files={"file": ("broken.wav", b"not a real wav file at all", "audio/wav")},
    )
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert "message_vi" in detail and "message_en" in detail


def test_fast_recognize_trims_18s_to_10s():
    wav = _wav_bytes(dur_s=18.0, freq_hz=440.0)
    r = client.post(
        "/api/recognize",
        files={"file": ("long_song.wav", wav, "audio/wav")},
        data={"start_s": "5.0", "duration_s": "10.0"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["audio"]["was_trimmed"] is True
    assert abs(body["audio"]["analyzed_start_s"] - 5.0) < 0.05
    assert abs(body["audio"]["analyzed_duration_s"] - 10.0) < 0.05
    assert body["recognition"]["status"] == "ok"


def test_recognize_accepts_long_slice_over_10s():
    # Verify /api/recognize supports >10s slices up to 600s via mini-batch inference
    wav = _wav_bytes(dur_s=24.0, freq_hz=440.0)
    r = client.post(
        "/api/recognize",
        files={"file": ("long_24s.wav", wav, "audio/wav")},
        data={"start_s": "0.0", "duration_s": "24.0"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["audio"]["max_seconds"] == 600.0
    assert abs(body["audio"]["analyzed_duration_s"] - 24.0) < 0.05
    assert body["recognition"]["status"] == "ok"
    assert len(body["recognition"]["all_scores"]) == 12


def test_council_recognize_sample_returns_votes_and_confidence():
    r_samples = client.get("/api/samples")
    assert r_samples.status_code == 200
    dan_bau_group = next(g for g in r_samples.json()["groups"] if g["id"] == "dan_bau")
    fname = dan_bau_group["samples"][0]["filename"]

    r = client.post(
        "/api/recognize-sample",
        data={"cls_id": "dan_bau", "filename": fname, "start_s": "0", "duration_s": "3.0"},
    )
    assert r.status_code == 200
    rec = r.json()["recognition"]
    assert rec["status"] == "ok"
    n_models = len(rec["active_models"])
    assert n_models in (5, 8)
    assert len(rec["summary"]) >= 1
    top = rec["summary"][0]
    assert top["label"] == "dan_bau"
    assert top["confidence_tier"] in ("high", "medium")
    assert top["total_models"] == n_models
    assert 0 <= top["models_agree"] <= n_models
    assert top["model_votes"] and len(top["model_votes"]) == n_models
    all_scores = rec["all_scores"]
    assert len(all_scores) == 12
    assert all_scores[0]["label"] == "dan_bau"
    assert all_scores[0]["detected"] is True
    assert 0.0 < all_scores[0]["threshold"] < 1.0
    assert all_scores[0]["active_windows"] >= 1
    assert all_scores[0]["peak_time_s"] == 0.0
