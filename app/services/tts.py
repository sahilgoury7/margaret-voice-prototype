"""Pluggable async TTS service with build_tts() helper.

Supports DISTINCT voices for:
- 'margaret': warm, mature, calm elderly resident voice
- 'support':  clear, neutral, calm clinical trainer/support voice

Primary: Edge Neural TTS (free, ~1.2s, British Margaret + distinct Support voice).
Fallback #1: Deepgram Aura-2 / Aura (models configured in .env).
Fallback #2: Sarvam bulbul:v3 (with target_language_code from .env).
"""

from __future__ import annotations

import base64
import logging
import re
from typing import Literal

from app.config import Settings
from app.services.http_client import get_http_client

logger = logging.getLogger(__name__)

VoicePersona = Literal["margaret", "support"]


def preprocess_for_tts(text: str) -> str:
    """Strip markdown, stage directions, asterisks, or accidental JSON blocks before speaking."""
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    cleaned = re.sub(r"\*[^*]*\*", " ", cleaned)
    cleaned = re.sub(r"\[[^\]]*\]", " ", cleaned)
    cleaned = re.sub(r"\{[^}]*\}", " ", cleaned)
    cleaned = re.sub(r"[`#_{}<>]", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


class DeepgramTTS:
    def __init__(
        self,
        api_key: str,
        margaret_voice: str,
        support_voice: str,
        fallback_margaret: str,
        fallback_support: str,
        timeout_s: float = 25.0,
    ) -> None:
        self._api_key = api_key
        self._voices: dict[VoicePersona, list[str]] = {
            "margaret": [margaret_voice, fallback_margaret],
            "support": [support_voice, fallback_support],
        }
        self._timeout = timeout_s

    async def synthesize(self, text: str, persona: VoicePersona) -> tuple[str, str, str, str]:
        """Return (base64_audio, mime_type, provider_label, voice_name)."""
        url = "https://api.deepgram.com/v1/speak"
        headers = {
            "Authorization": f"Token {self._api_key}",
            "Content-Type": "application/json",
        }
        last_err: Exception | None = None
        for voice in self._voices[persona]:
            if not voice:
                continue
            try:
                client = get_http_client(self._timeout)
                resp = await client.post(
                    url,
                    params={"model": voice, "encoding": "mp3"},
                    headers=headers,
                    json={"text": text},
                    timeout=self._timeout,
                )
                resp.raise_for_status()
                audio_bytes = resp.content
                if not audio_bytes:
                    raise RuntimeError(f"Deepgram returned empty audio for voice {voice}.")
                return (
                    base64.b64encode(audio_bytes).decode("ascii"),
                    "audio/mpeg",
                    "deepgram",
                    voice,
                )
            except Exception as exc:
                last_err = exc
                logger.warning("Deepgram TTS voice '%s' failed (%s); trying next.", voice, exc)

        raise RuntimeError(f"Deepgram TTS failed: {last_err}") from last_err


class SarvamTTS:
    def __init__(
        self,
        api_key: str,
        model: str,
        target_language_code: str,
        margaret_speaker: str,
        support_speaker: str,
        timeout_s: float = 25.0,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._lang = target_language_code
        self._speakers: dict[VoicePersona, str] = {
            "margaret": margaret_speaker,
            "support": support_speaker,
        }
        self._timeout = timeout_s

    async def synthesize(self, text: str, persona: VoicePersona) -> tuple[str, str, str, str]:
        url = "https://api.sarvam.ai/text-to-speech"
        speaker = self._speakers[persona]
        headers = {
            "api-subscription-key": self._api_key,
            "Content-Type": "application/json",
        }
        payload: dict[str, object] = {
            "text": text,
            "target_language_code": self._lang,
            "model": self._model,
            "speaker": speaker,
            "pace": 0.90 if persona == "margaret" else 0.98,
        }
        client = get_http_client(self._timeout)
        resp = await client.post(url, headers=headers, json=payload, timeout=self._timeout)
        resp.raise_for_status()
        data = resp.json()

        audios = data.get("audios") or []
        if not audios:
            raise RuntimeError("Sarvam TTS returned no audio payload.")
        return (
            str(audios[0]),
            "audio/wav",
            f"sarvam:{self._model}",
            speaker,
        )


class EdgeTTS:
    """Fast free neural TTS using edge-tts with distinct Margaret vs Support voices."""

    def __init__(
        self,
        margaret_voice: str,
        margaret_rate: str,
        support_voice: str,
        support_rate: str,
    ) -> None:
        self._voices: dict[VoicePersona, tuple[str, str]] = {
            "margaret": (margaret_voice, margaret_rate),
            "support": (support_voice, support_rate),
        }

    async def synthesize(self, text: str, persona: VoicePersona) -> tuple[str, str, str, str]:
        import edge_tts

        voice, rate = self._voices[persona]
        communicator = edge_tts.Communicate(text=text, voice=voice, rate=rate)
        audio_chunks = bytearray()
        async for chunk in communicator.stream():
            if chunk.get("type") == "audio":
                audio_chunks.extend(chunk["data"])
        if not audio_chunks:
            raise RuntimeError(f"edge-tts returned empty audio for voice {voice}.")
        return (
            base64.b64encode(bytes(audio_chunks)).decode("ascii"),
            "audio/mpeg",
            "edge-tts",
            voice,
        )


class FallbackTTS:
    def __init__(self, providers: list[EdgeTTS | DeepgramTTS | SarvamTTS]) -> None:
        self._providers = providers

    async def synthesize(
        self, text: str, persona: VoicePersona = "margaret"
    ) -> tuple[str | None, str, str | None, str | None]:
        """Synthesize spoken audio; returns None base64 on total failure so UI stays alive."""
        spoken = preprocess_for_tts(text)
        if not spoken:
            return None, "audio/mpeg", None, None

        for provider in self._providers:
            try:
                return await provider.synthesize(spoken, persona)
            except Exception as exc:
                logger.warning("TTS provider failed (%s); trying fallback.", exc)

        return None, "audio/mpeg", "unavailable", None


def build_tts(settings: Settings) -> FallbackTTS:
    edge = EdgeTTS(
        margaret_voice=settings.edge_margaret_voice,
        margaret_rate=settings.edge_margaret_rate,
        support_voice=settings.edge_support_voice,
        support_rate=settings.edge_support_rate,
    )
    deepgram = (
        DeepgramTTS(
            api_key=settings.deepgram_api_key,
            margaret_voice=settings.deepgram_margaret_voice,
            support_voice=settings.deepgram_support_voice,
            fallback_margaret=settings.deepgram_tts_fallback_margaret,
            fallback_support=settings.deepgram_tts_fallback_support,
            timeout_s=settings.http_timeout_seconds,
        )
        if settings.deepgram_api_key
        else None
    )
    sarvam = (
        SarvamTTS(
            api_key=settings.sarvam_api_key,
            model=settings.sarvam_tts_model,
            target_language_code=settings.sarvam_tts_lang,
            margaret_speaker=settings.sarvam_margaret_speaker,
            support_speaker=settings.sarvam_support_speaker,
            timeout_s=settings.http_timeout_seconds,
        )
        if settings.sarvam_api_key
        else None
    )

    if settings.tts_provider == "deepgram":
        ordered = [deepgram, edge, sarvam]
    elif settings.tts_provider == "sarvam":
        ordered = [sarvam, edge, deepgram]
    else:
        ordered = [edge, deepgram, sarvam]
    return FallbackTTS([p for p in ordered if p is not None])
