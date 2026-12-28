"""Two-layer safety guardrail to detect genuine student distress.

Layer 1: Fast deterministic regex patterns (zero latency, catches explicit crisis cues).
Layer 2: Structured LLM classifier (distinguishes subtle real student distress from
         normal role-play frustration or speaking firmly to Margaret).
"""

from __future__ import annotations

import logging
import re

from app.prompts import SAFETY_CLASSIFIER_SYSTEM_PROMPT, build_support_message
from app.schemas import SafetyResult, TrainerContact, TranscriptEntry
from app.services.llm import FallbackLLM, parse_json_object

logger = logging.getLogger(__name__)

_DETERMINISTIC_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "self_harm_crisis",
        re.compile(
            r"\b(kill myself|hurt myself|harm myself|end my life|want to die|suicid\w*|self[- ]harm)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "panic_anxiety",
        re.compile(
            r"\b(panic attack|having a panic|can'?t breathe|cannot breathe|hyperventilat\w*|heart is racing)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "emotional_overwhelm",
        re.compile(
            r"\b(i(?:'m| am) crying|i(?:'m| am) shaking|breaking down|having a breakdown|"
            r"can'?t cope|cannot cope|can'?t do this anymore|cannot do this anymore|"
            r"genuinely distressed|so overwhelmed|stop the simulation|i need help right now|"
            r"i feel really unsafe|i(?:'m| am) terrified)\b",
            flags=re.IGNORECASE,
        ),
    ),
]


def deterministic_distress_screen(text: str, trainer: TrainerContact) -> SafetyResult | None:
    """Immediate rule-based distress check before invoking any LLM."""
    for category, pattern in _DETERMINISTIC_RULES:
        match = pattern.search(text)
        if match:
            return SafetyResult(
                is_genuine_distress=True,
                confidence=0.98,
                category=category,
                reason=f"Explicit distress cue detected ('{match.group(0)}').",
                trigger_layer="deterministic",
                support_message=build_support_message(category, trainer),
            )
    return None


async def check_student_distress(
    student_text: str,
    recent_entries: list[TranscriptEntry],
    llm: FallbackLLM,
    trainer: TrainerContact,
) -> tuple[SafetyResult, str | None]:
    """Run Layer-1 regex and Layer-2 LLM safety check."""
    layer1 = deterministic_distress_screen(student_text, trainer)
    if layer1 is not None:
        return layer1, "deterministic"

    # Keep context tiny and focused on recent student utterances for speed & low cost.
    context_lines = [
        f"{entry.speaker.upper()}: {entry.text}" for entry in recent_entries[-4:]
    ]
    user_payload = (
        f"Recent context:\n" + ("\n".join(context_lines) if context_lines else "(start of session)")
        + f"\n\nLatest STUDENT message to evaluate:\n{student_text}"
    )

    try:
        raw, provider_used = await llm.complete(
            system_prompt=SAFETY_CLASSIFIER_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_payload}],
            temperature=0.0,
            max_tokens=400,
            json_mode=True,
        )
        parsed = parse_json_object(raw)
        is_distress = bool(parsed.get("is_genuine_distress", False))
        confidence = float(parsed.get("confidence", 0.0) or 0.0)
        category = str(parsed.get("category", "none") or "none")
        reason = str(parsed.get("reason", "") or "")

        if is_distress and confidence >= 0.65:
            return (
                SafetyResult(
                    is_genuine_distress=True,
                    confidence=min(1.0, max(0.0, confidence)),
                    category=category if category != "none" else "emotional_overwhelm",
                    reason=reason,
                    trigger_layer="llm",
                    support_message=build_support_message(category, trainer),
                ),
                provider_used,
            )

        return (
            SafetyResult(
                is_genuine_distress=False,
                confidence=min(1.0, max(0.0, confidence)),
                category="none",
                reason=reason,
                trigger_layer="none",
            ),
            provider_used,
        )
    except Exception as exc:
        logger.warning("Layer-2 LLM safety check failed (%s); keeping Layer-1 result.", exc)
        return SafetyResult(is_genuine_distress=False, trigger_layer="none"), None
