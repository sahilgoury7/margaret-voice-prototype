"""Environment configuration loaded once from .env (no hardcoded secrets or models)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _to_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    app_env: str
    backend_url: str

    # LLM settings
    groq_api_key: str
    groq_llm_model: str
    gemini_api_key: str
    gemini_llm_model: str
    openai_api_key: str
    openai_llm_model: str

    # STT settings
    stt_provider: str
    deepgram_api_key: str
    deepgram_stt_model: str
    groq_stt_model: str

    # TTS settings
    tts_provider: str
    edge_margaret_voice: str
    edge_margaret_rate: str
    edge_support_voice: str
    edge_support_rate: str
    deepgram_margaret_voice: str
    deepgram_support_voice: str
    deepgram_tts_fallback_margaret: str
    deepgram_tts_fallback_support: str
    sarvam_api_key: str
    sarvam_tts_model: str
    sarvam_tts_lang: str
    sarvam_margaret_speaker: str
    sarvam_support_speaker: str

    # Audio cleanup settings
    enable_noise_reduction: bool
    silence_rms_threshold: float

    # Fictional trainer escalation details
    trainer_name: str
    trainer_role: str
    trainer_email: str
    trainer_ext: str

    # Operational defaults
    http_timeout_seconds: float = 25.0
    max_audio_bytes: int = 12 * 1024 * 1024  # 12 MB safety cap


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        app_env=os.getenv("APP_ENV", "dev").strip().lower(),
        backend_url=os.getenv("BACKEND_URL", "http://127.0.0.1:8000").strip(),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_llm_model=os.getenv("GROQ_LLM_MODEL", "qwen/qwen3.8-27b").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_llm_model=os.getenv("GEMINI_LLM_MODEL", "gemini-2.5-flash").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_llm_model=os.getenv("OPENAI_LLM_MODEL", "gpt-4o-mini").strip(),
        stt_provider=os.getenv("STT_PROVIDER", "deepgram").strip().lower(),
        deepgram_api_key=os.getenv("DEEPGRAM_API_KEY", "").strip(),
        deepgram_stt_model=os.getenv("DEEPGRAM_STT_MODEL", "nova-3").strip(),
        groq_stt_model=os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo").strip(),
        tts_provider=os.getenv("TTS_PROVIDER", "edge").strip().lower(),
        edge_margaret_voice=os.getenv("EDGE_MARGARET_VOICE", "en-GB-SoniaNeural").strip(),
        edge_margaret_rate=os.getenv("EDGE_MARGARET_RATE", "-10%").strip(),
        edge_support_voice=os.getenv("EDGE_SUPPORT_VOICE", "en-US-AriaNeural").strip(),
        edge_support_rate=os.getenv("EDGE_SUPPORT_RATE", "+0%").strip(),
        deepgram_margaret_voice=os.getenv("DEEPGRAM_MARGARET_VOICE", "aura-2-athena-en").strip(),
        deepgram_support_voice=os.getenv("DEEPGRAM_SUPPORT_VOICE", "aura-2-thalia-en").strip(),
        deepgram_tts_fallback_margaret=os.getenv(
            "DEEPGRAM_TTS_FALLBACK_MARGARET", "aura-2-pandora-en"
        ).strip(),
        deepgram_tts_fallback_support=os.getenv(
            "DEEPGRAM_TTS_FALLBACK_SUPPORT", "aura-asteria-en"
        ).strip(),
        sarvam_api_key=os.getenv("SARVAM_API_KEY", "").strip(),
        sarvam_tts_model=os.getenv("SARVAM_TTS_MODEL", "bulbul:v3").strip(),
        sarvam_tts_lang=os.getenv("SARVAM_TTS_LANG", "en-IN").strip(),
        sarvam_margaret_speaker=os.getenv("SARVAM_MARGARET_SPEAKER", "roopa").strip(),
        sarvam_support_speaker=os.getenv("SARVAM_SUPPORT_SPEAKER", "priya").strip(),
        enable_noise_reduction=_to_bool(os.getenv("ENABLE_NOISE_REDUCTION"), default=True),
        silence_rms_threshold=float(os.getenv("SILENCE_RMS_THRESHOLD", "0.008")),
        trainer_name=os.getenv("TRAINER_NAME", "Dr. Sarah Collins").strip(),
        trainer_role=os.getenv("TRAINER_ROLE", "Clinical Trainer").strip(),
        trainer_email=os.getenv("TRAINER_EMAIL", "trainer@gemini-edu-sim.example").strip(),
        trainer_ext=os.getenv("TRAINER_EXT", "Ext. 402").strip(),
    )
