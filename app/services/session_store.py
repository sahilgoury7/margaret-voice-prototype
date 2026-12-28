"""In-memory session store, deterministic state updates, and quote verification.

No database is used and no real student or resident data is persisted.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
from uuid import uuid4

from app.prompts import mood_label_from_comfort
from app.schemas import (
    SessionMode,
    SessionStateSnapshot,
    ToneAnalysis,
    ToneLabel,
    TranscriptEntry,
)

INITIAL_COMFORT_LEVEL = 3
MAX_MEMORY_FACTS = 20
MAX_SIGNAL_ITEMS = 12


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def clamp_comfort(level: int) -> int:
    return max(0, min(10, level))


def _normalize_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip().strip("\"'“”‘’")


def verify_evidence_quote(
    candidate_quote: str | None,
    student_turns: list[str],
) -> str | None:
    """Return candidate_quote only if it genuinely appears in a student turn."""
    if not candidate_quote:
        return None
    norm_quote = _normalize_for_match(candidate_quote)
    if len(norm_quote) < 4:
        return None
    for turn in student_turns:
        if norm_quote in _normalize_for_match(turn):
            return candidate_quote.strip().strip("\"'“”")
    return None


@dataclass
class SessionRecord:
    session_id: str
    mode: SessionMode = "in_character"
    comfort_level: int = INITIAL_COMFORT_LEVEL
    memory_facts: list[str] = field(default_factory=list)
    transcript: list[TranscriptEntry] = field(default_factory=list)
    support_pause_count: int = 0
    last_tone: ToneLabel | None = None
    last_tone_reason: str | None = None
    consent_events: list[str] = field(default_factory=list)
    dignity_events: list[str] = field(default_factory=list)
    turn_counter: int = 0

    def add_entry(
        self,
        speaker: str,
        text: str,
        tone_label: ToneLabel | None = None,
        comfort_after: int | None = None,
    ) -> TranscriptEntry:
        self.turn_counter += 1
        entry = TranscriptEntry(
            turn_number=self.turn_counter,
            speaker=speaker,  # type: ignore[arg-type]
            text=text.strip(),
            tone_label=tone_label,
            comfort_after=comfort_after,
            timestamp_iso=utc_now_iso(),
        )
        self.transcript.append(entry)
        return entry

    def apply_tone_analysis(self, analysis: ToneAnalysis) -> None:
        self.last_tone = analysis.tone_label
        self.last_tone_reason = analysis.tone_reason
        self.comfort_level = clamp_comfort(self.comfort_level + analysis.trust_delta)

        for sig in analysis.consent_signals:
            clean = sig.strip()
            if clean and clean not in self.consent_events:
                self.consent_events.append(clean)
        self.consent_events = self.consent_events[-MAX_SIGNAL_ITEMS:]

        for sig in analysis.dignity_signals:
            clean = sig.strip()
            if clean and clean not in self.dignity_events:
                self.dignity_events.append(clean)
        self.dignity_events = self.dignity_events[-MAX_SIGNAL_ITEMS:]

        existing_lower = {f.lower() for f in self.memory_facts}
        for fact in analysis.new_memory_facts:
            clean = fact.strip()
            if clean and clean.lower() not in existing_lower:
                self.memory_facts.append(clean)
                existing_lower.add(clean.lower())
        self.memory_facts = self.memory_facts[-MAX_MEMORY_FACTS:]

    def student_utterances(self) -> list[str]:
        return [e.text for e in self.transcript if e.speaker == "student"]

    def llm_history(self, max_entries: int = 16) -> list[dict[str, str]]:
        """Convert transcript to chat history messages (excluding support pauses)."""
        messages: list[dict[str, str]] = []
        for entry in self.transcript[-max_entries:]:
            if entry.speaker == "student":
                messages.append({"role": "user", "content": entry.text})
            elif entry.speaker == "margaret":
                messages.append({"role": "assistant", "content": entry.text})
        return messages

    def snapshot(self) -> SessionStateSnapshot:
        return SessionStateSnapshot(
            session_id=self.session_id,
            mode=self.mode,
            comfort_level=self.comfort_level,
            mood_label=mood_label_from_comfort(self.comfort_level),
            memory_facts=list(self.memory_facts),
            turn_count=len(self.student_utterances()),
            support_pause_count=self.support_pause_count,
            last_tone=self.last_tone,
            last_tone_reason=self.last_tone_reason,
            consent_events=list(self.consent_events),
            dignity_events=list(self.dignity_events),
        )


class InMemorySessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, SessionRecord] = {}

    def create(self) -> SessionRecord:
        session_id = uuid4().hex[:12]
        record = SessionRecord(session_id=session_id)
        self._sessions[session_id] = record
        return record

    def get(self, session_id: str) -> SessionRecord | None:
        return self._sessions.get(session_id)

    def delete(self, session_id: str) -> bool:
        return self._sessions.pop(session_id, None) is not None


session_store = InMemorySessionStore()
