"""Strict Pydantic v2 schemas for API requests, responses, and internal state."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SpeakerRole = Literal["student", "margaret", "support"]
SessionMode = Literal["in_character", "support_pause", "ended"]
ToneLabel = Literal["patient_respectful", "neutral", "rushed_forceful"]
FeedbackRating = Literal["Strong", "Developing", "Needs Focus"]


class TrainerContact(BaseModel):
    name: str
    role: str
    email: str
    extension: str


class TranscriptEntry(BaseModel):
    turn_number: int
    speaker: SpeakerRole
    text: str
    tone_label: ToneLabel | None = None
    comfort_after: int | None = None
    timestamp_iso: str


class AudioCleanStats(BaseModel):
    applied: bool = False
    original_duration_s: float = 0.0
    cleaned_duration_s: float = 0.0
    rms_before: float = 0.0
    rms_after: float = 0.0
    noise_floor_reduction_db: float = 0.0
    is_too_quiet: bool = False
    note: str = ""


class ToneAnalysis(BaseModel):
    tone_label: ToneLabel = "neutral"
    tone_reason: str = "Neutral phrasing detected."
    trust_delta: int = Field(default=0, ge=-2, le=2)
    consent_signals: list[str] = Field(default_factory=list)
    dignity_signals: list[str] = Field(default_factory=list)
    new_memory_facts: list[str] = Field(default_factory=list)


class SafetyResult(BaseModel):
    is_genuine_distress: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    category: str = "none"
    reason: str = ""
    trigger_layer: Literal["none", "deterministic", "llm"] = "none"
    support_message: str = ""


class FeedbackDomain(BaseModel):
    rating: FeedbackRating
    bullets: list[str] = Field(default_factory=list)
    evidence_quote: str | None = None


class FeedbackReport(BaseModel):
    session_id: str
    summary: str
    communication: FeedbackDomain
    consent: FeedbackDomain
    dignity: FeedbackDomain
    key_strength: str
    next_practice_tip: str
    wellbeing_pause_noted: bool = False
    turns_evaluated: int = 0
    final_comfort_level: int = 3
    privacy_notice: str = (
        "Generated from this fictional in-memory practice session only. "
        "No student or resident data is stored."
    )


class LatencyBreakdown(BaseModel):
    audio_clean_ms: int = 0
    stt_ms: int = 0
    safety_analyze_ms: int = 0
    reply_llm_ms: int = 0
    tts_ms: int = 0
    total_ms: int = 0


class ProviderMeta(BaseModel):
    stt_provider: str | None = None
    llm_provider: str | None = None
    tts_provider: str | None = None
    tts_voice: str | None = None
    latency_ms: int = 0
    latency_breakdown: LatencyBreakdown = Field(default_factory=LatencyBreakdown)


class SessionStateSnapshot(BaseModel):
    session_id: str
    mode: SessionMode
    comfort_level: int = Field(ge=0, le=10)
    mood_label: str
    memory_facts: list[str] = Field(default_factory=list)
    turn_count: int = 0
    support_pause_count: int = 0
    last_tone: ToneLabel | None = None
    last_tone_reason: str | None = None
    consent_events: list[str] = Field(default_factory=list)
    dignity_events: list[str] = Field(default_factory=list)


class StartSessionResponse(BaseModel):
    session: SessionStateSnapshot
    assistant_role: SpeakerRole
    assistant_text: str
    audio_base64: str | None = None
    audio_mime: str = "audio/mpeg"
    provider_meta: ProviderMeta
    trainer_contact: TrainerContact


class TextTurnRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1500)


class TurnResponse(BaseModel):
    session: SessionStateSnapshot
    student_text: str
    assistant_role: SpeakerRole
    assistant_text: str
    audio_base64: str | None = None
    audio_mime: str = "audio/mpeg"
    safety_triggered: bool = False
    safety_category: str = "none"
    tone_analysis: ToneAnalysis | None = None
    audio_clean: AudioCleanStats | None = None
    warning: str | None = None
    provider_meta: ProviderMeta
    trainer_contact: TrainerContact
    transcript: list[TranscriptEntry] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    app_env: str
    configured_providers: dict[str, bool]
    defaults: dict[str, str]
    privacy_mode: str = "in-memory-only (no database, no audio saved)"


class ResumeResponse(BaseModel):
    session: SessionStateSnapshot
    assistant_role: SpeakerRole
    assistant_text: str
    audio_base64: str | None = None
    audio_mime: str = "audio/mpeg"
    provider_meta: ProviderMeta


class DeleteSessionResponse(BaseModel):
    session_id: str
    deleted: bool
