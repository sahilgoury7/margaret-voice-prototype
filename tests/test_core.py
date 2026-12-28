"""Unit tests for core simulation logic, noise cleanup, safety guardrails, and API routes."""

from __future__ import annotations

import io
import math
import struct
import wave

from fastapi.testclient import TestClient
import numpy as np

from app.main import app
from app.schemas import ToneAnalysis, TrainerContact
from app.services.audio_clean import clean_audio_bytes
from app.services.safety import deterministic_distress_screen
from app.services.session_store import SessionRecord, session_store, verify_evidence_quote
from app.services.tts import preprocess_for_tts


def _make_noisy_wav(sample_rate: int = 16000, duration_s: float = 1.2) -> bytes:
    """Create a synthetic WAV with steady low hum + noise + a speech-like burst."""
    rng = np.random.default_rng(42)
    t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False)
    hum = 0.03 * np.sin(2 * math.pi * 50 * t)
    noise = 0.02 * rng.normal(size=t.shape)
    signal = hum + noise
    # Add a clear mid-frequency burst representing speech energy.
    mid = slice(int(sample_rate * 0.35), int(sample_rate * 0.85))
    signal[mid] += 0.35 * np.sin(2 * math.pi * 440 * t[mid])
    pcm16 = (np.clip(signal, -1.0, 1.0) * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _make_silent_wav(sample_rate: int = 16000, duration_s: float = 0.5) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(int(sample_rate * duration_s) * 2))
    return buf.getvalue()


def test_comfort_level_drops_on_rushed_and_rises_on_patient() -> None:
    record = SessionRecord(session_id="test01")
    assert record.comfort_level == 3

    record.apply_tone_analysis(
        ToneAnalysis(
            tone_label="rushed_forceful",
            tone_reason="Commanding tone",
            trust_delta=-2,
            dignity_signals=["Rushed resident"],
        )
    )
    assert record.comfort_level == 1

    record.apply_tone_analysis(
        ToneAnalysis(
            tone_label="patient_respectful",
            tone_reason="Warm validation and choice",
            trust_delta=2,
            consent_signals=["Offered choice of warm towel"],
            new_memory_facts=["Promised a warm towel first"],
        )
    )
    assert record.comfort_level == 3
    assert "Promised a warm towel first" in record.memory_facts


def test_memory_deduplication_and_clamp() -> None:
    record = SessionRecord(session_id="test02", comfort_level=9)
    record.apply_tone_analysis(
        ToneAnalysis(trust_delta=2, new_memory_facts=["Likes tea", "likes tea", "Yellow roses"])
    )
    assert record.comfort_level == 10
    assert len(record.memory_facts) == 2


def test_deterministic_distress_screen_catches_real_distress_only() -> None:
    trainer = TrainerContact(
        name="Dr. Sarah Collins",
        role="Clinical Trainer",
        email="trainer@gemini-edu-sim.example",
        extension="Ext. 402",
    )
    panic = deterministic_distress_screen("I'm having a panic attack and I can't breathe", trainer)
    assert panic is not None
    assert panic.is_genuine_distress is True
    assert "Dr. Sarah Collins" in panic.support_message
    assert "trainer@gemini-edu-sim.example" in panic.support_message

    crisis = deterministic_distress_screen("I want to hurt myself", trainer)
    assert crisis is not None
    assert crisis.category == "self_harm_crisis"

    roleplay_firm = deterministic_distress_screen("Come on Margaret, get in the shower now!", trainer)
    assert roleplay_firm is None

    empathy = deterministic_distress_screen("Margaret, are you feeling scared about the cold floor?", trainer)
    assert empathy is None


def test_verify_evidence_quote_blocks_hallucinations() -> None:
    turns = ["Hello Margaret, would you like a warm towel first?", "No rush at all, we can wait."]
    assert verify_evidence_quote("a warm towel first", turns) == "a warm towel first"
    assert verify_evidence_quote("I will get your blue bathrobe", turns) is None


def test_preprocess_for_tts_strips_markdown_and_stage_directions() -> None:
    raw = "*sighs softly* Oh **dear**, [pause] {json} maybe later."
    assert preprocess_for_tts(raw) == "Oh dear, maybe later."


def test_audio_cleaner_reduces_noise_and_flags_silence() -> None:
    noisy = _make_noisy_wav()
    cleaned_bytes, name, stats = clean_audio_bytes(noisy, "test.wav", enable_noise_reduction=True)
    assert name == "cleaned.wav"
    assert stats.applied is True
    assert stats.is_too_quiet is False
    assert stats.noise_floor_reduction_db > 0.0
    assert cleaned_bytes[:4] == b"RIFF"

    silent = _make_silent_wav()
    _, _, silent_stats = clean_audio_bytes(silent, "silent.wav", enable_noise_reduction=True)
    assert silent_stats.is_too_quiet is True


def test_non_wav_audio_passes_through_cleanly() -> None:
    fake_webm = b"\x1a\x45\xdf\xa3fakewebmdata"
    out, name, stats = clean_audio_bytes(fake_webm, "clip.webm", enable_noise_reduction=True)
    assert out == fake_webm
    assert name == "clip.webm"
    assert stats.applied is False


def test_api_health_and_privacy_delete_no_secrets_leaked() -> None:
    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "groq_api_key" not in str(body).lower()
    assert "deepgram_api_key" not in str(body).lower()

    rec = session_store.create()
    assert session_store.get(rec.session_id) is not None
    del_resp = client.delete(f"/api/session/{rec.session_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
    assert session_store.get(rec.session_id) is None


def test_unknown_session_returns_404() -> None:
    client = TestClient(app)
    resp = client.post("/api/session/doesnotexist/turn-text", json={"text": "Hello"})
    assert resp.status_code == 404


def test_latency_breakdown_schema_defaults() -> None:
    from app.schemas import ProviderMeta

    meta = ProviderMeta(latency_ms=1200)
    assert meta.latency_breakdown.audio_clean_ms == 0
    assert meta.latency_breakdown.stt_ms == 0
    assert meta.latency_breakdown.tts_ms == 0
