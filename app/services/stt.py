"""Pluggable async STT service with build_stt() helper.

Primary: Deepgram (nova-3 from .env).
Fallback: Groq Whisper (whisper-large-v3-turbo from .env).
"""

from __future__ import annotations

import logging

from app.config import Settings
from app.services.http_client import get_http_client

logger = logging.getLogger(__name__)


def _guess_content_type(filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".wav"):
        return "audio/wav"
    if lower.endswith(".mp3"):
        return "audio/mpeg"
    if lower.endswith(".m4a"):
        return "audio/mp4"
    if lower.endswith(".ogg"):
        return "audio/ogg"
    return "audio/webm"


class DeepgramSTT:
    def __init__(self, api_key: str, model: str, timeout_s: float = 25.0) -> None:
        self.name = f"deepgram:{model}"
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_s

    async def transcribe(self, audio_bytes: bytes, filename: str) -> tuple[str, str]:
        url = "https://api.deepgram.com/v1/listen"
        params = {
            "model": self._model,
            "smart_format": "true",
            "punctuate": "true",
            "language": "en",
        }
        headers = {
            "Authorization": f"Token {self._api_key}",
            "Content-Type": _guess_content_type(filename),
        }
        client = get_http_client(self._timeout)
        resp = await client.post(
            url, params=params, headers=headers, content=audio_bytes, timeout=self._timeout
        )
        resp.raise_for_status()
        data = resp.json()

        channels = data.get("results", {}).get("channels") or []
        if not channels:
            return "", self.name
        alts = channels[0].get("alternatives") or []
        transcript = str(alts[0].get("transcript", "")).strip() if alts else ""
        return transcript, self.name


class GroqWhisperSTT:
    def __init__(self, api_key: str, model: str, timeout_s: float = 25.0) -> None:
        self.name = f"groq:{model}"
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_s

    async def transcribe(self, audio_bytes: bytes, filename: str) -> tuple[str, str]:
        url = "https://api.groq.com/openai/v1/audio/transcriptions"
        headers = {"Authorization": f"Bearer {self._api_key}"}
        files = {
            "file": (filename, audio_bytes, _guess_content_type(filename)),
        }
        data = {
            "model": self._model,
            "language": "en",
            "response_format": "json",
        }
        client = get_http_client(self._timeout)
        resp = await client.post(
            url, headers=headers, files=files, data=data, timeout=self._timeout
        )
        resp.raise_for_status()
        payload = resp.json()
        return str(payload.get("text", "")).strip(), self.name


class FallbackSTT:
    def __init__(self, providers: list[DeepgramSTT | GroqWhisperSTT]) -> None:
        self._providers = providers

    async def transcribe(self, audio_bytes: bytes, filename: str) -> tuple[str, str]:
        if not self._providers:
            raise RuntimeError("No STT API keys are configured in .env.")

        last_err: Exception | None = None
        for provider in self._providers:
            try:
                return await provider.transcribe(audio_bytes, filename)
            except Exception as exc:
                last_err = exc
                logger.warning("STT provider '%s' failed (%s); trying fallback.", provider.name, exc)

        raise RuntimeError(f"All STT providers failed. Last error: {last_err}") from last_err


def build_stt(settings: Settings) -> FallbackSTT:
    deepgram = (
        DeepgramSTT(
            api_key=settings.deepgram_api_key,
            model=settings.deepgram_stt_model,
            timeout_s=settings.http_timeout_seconds,
        )
        if settings.deepgram_api_key
        else None
    )
    groq = (
        GroqWhisperSTT(
            api_key=settings.groq_api_key,
            model=settings.groq_stt_model,
            timeout_s=settings.http_timeout_seconds,
        )
        if settings.groq_api_key
        else None
    )

    ordered = [groq, deepgram] if settings.stt_provider == "groq" else [deepgram, groq]
    return FallbackSTT([p for p in ordered if p is not None])
