"""Pluggable async LLM service with build_llm() helper and automatic fallback.

No model names are hardcoded here: everything comes from Settings (.env).
- APP_ENV=dev  -> Groq primary, Gemini fallback (plus OpenAI if configured)
- APP_ENV=prod -> OpenAI primary, Groq fallback, Gemini fallback
"""

from __future__ import annotations

import json
import logging
import re
from typing import Protocol

from app.config import Settings
from app.services.http_client import get_http_client

logger = logging.getLogger(__name__)


class LLMMessage(dict[str, str]):
    """Simple chat message dict with 'role' and 'content'."""


class LLMClient(Protocol):
    name: str

    async def complete(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        temperature: float = 0.6,
        max_tokens: int = 240,
        json_mode: bool = False,
    ) -> tuple[str, str]:
        """Return (text, provider_label)."""
        ...


class OpenAICompatibleLLM:
    """Async client for OpenAI-compatible chat completion APIs (Groq, OpenAI)."""

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 25.0,
    ) -> None:
        self.name = name
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_s

    async def complete(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        temperature: float = 0.6,
        max_tokens: int = 240,
        json_mode: bool = False,
    ) -> tuple[str, str]:
        payload: dict[str, object] = {
            "model": self._model,
            "messages": [{"role": "system", "content": system_prompt}, *messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        client = get_http_client(self._timeout)
        resp = await client.post(self._url, headers=headers, json=payload, timeout=self._timeout)
        resp.raise_for_status()
        data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"{self.name} returned no choices.")
        content = str(choices[0].get("message", {}).get("content", "")).strip()
        if not content:
            raise RuntimeError(f"{self.name} returned empty content.")
        return content, f"{self.name}:{self._model}"


class GeminiRESTLLM:
    """Async client for Google Gemini generateContent REST API."""

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_s: float = 25.0,
    ) -> None:
        self.name = "gemini"
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_s

    async def complete(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        temperature: float = 0.6,
        max_tokens: int = 240,
        json_mode: bool = False,
    ) -> tuple[str, str]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self._model}:generateContent"
        contents: list[dict[str, object]] = []
        for msg in messages:
            role = "model" if msg.get("role") == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": msg.get("content", "")}]})
        if not contents:
            contents.append({"role": "user", "parts": [{"text": "Begin."}]})

        gen_cfg: dict[str, object] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        payload: dict[str, object] = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }

        client = get_http_client(self._timeout)
        resp = await client.post(url, headers=headers, json=payload, timeout=self._timeout)
        resp.raise_for_status()
        data = resp.json()

        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError("Gemini returned no candidates.")
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "".join(str(p.get("text", "")) for p in parts).strip()
        if not text:
            raise RuntimeError("Gemini returned empty text.")
        return text, f"gemini:{self._model}"


class FallbackLLM:
    """Tries configured LLM providers in order until one succeeds."""

    def __init__(self, providers: list[LLMClient]) -> None:
        self._providers = providers
        self.name = "->".join(p.name for p in providers) if providers else "unconfigured"

    async def complete(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
        temperature: float = 0.6,
        max_tokens: int = 240,
        json_mode: bool = False,
    ) -> tuple[str, str]:
        if not self._providers:
            raise RuntimeError("No LLM API keys are configured in .env.")

        last_err: Exception | None = None
        for provider in self._providers:
            try:
                return await provider.complete(
                    system_prompt=system_prompt,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                )
            except Exception as exc:
                last_err = exc
                logger.warning("LLM provider '%s' failed (%s); trying fallback.", provider.name, exc)

        raise RuntimeError(f"All LLM providers failed. Last error: {last_err}") from last_err


def build_llm(settings: Settings) -> FallbackLLM:
    """Factory that constructs the LLM fallback chain based on APP_ENV."""
    groq = (
        OpenAICompatibleLLM(
            name="groq",
            base_url="https://api.groq.com/openai/v1",
            api_key=settings.groq_api_key,
            model=settings.groq_llm_model,
            timeout_s=settings.http_timeout_seconds,
        )
        if settings.groq_api_key
        else None
    )
    gemini = (
        GeminiRESTLLM(
            api_key=settings.gemini_api_key,
            model=settings.gemini_llm_model,
            timeout_s=settings.http_timeout_seconds,
        )
        if settings.gemini_api_key
        else None
    )
    openai = (
        OpenAICompatibleLLM(
            name="openai",
            base_url="https://api.openai.com/v1",
            api_key=settings.openai_api_key,
            model=settings.openai_llm_model,
            timeout_s=settings.http_timeout_seconds,
        )
        if settings.openai_api_key
        else None
    )

    ordered: list[LLMClient] = []
    if settings.app_env == "prod":
        candidates = [openai, groq, gemini]
    else:
        candidates = [groq, gemini, openai]

    for candidate in candidates:
        if candidate is not None:
            ordered.append(candidate)

    return FallbackLLM(ordered)


def parse_json_object(raw_text: str) -> dict[str, object]:
    """Safely extract a JSON object even if a model wraps it in markdown fences."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("Model output did not contain a valid JSON object.")
