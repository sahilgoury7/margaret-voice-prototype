"""FastAPI backend for the Margaret Voice Simulation Prototype.

All external AI/STT/TTS calls live strictly behind this REST API layer.
The Streamlit frontend communicates only with these endpoints using exact session_id PKs.
"""

from __future__ import annotations

import asyncio
import logging
import time

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.prompts import (
    FEEDBACK_SYSTEM_PROMPT,
    MARGARET_OPENING_LINE,
    RESUME_LINE,
    TURN_ANALYZER_SYSTEM_PROMPT,
    build_margaret_system_prompt,
    format_transcript_for_prompt,
)
from app.schemas import (
    AudioCleanStats,
    DeleteSessionResponse,
    FeedbackDomain,
    FeedbackRating,
    FeedbackReport,
    HealthResponse,
    LatencyBreakdown,
    ProviderMeta,
    ResumeResponse,
    StartSessionResponse,
    TextTurnRequest,
    ToneAnalysis,
    ToneLabel,
    TrainerContact,
    TurnResponse,
)
from app.services.audio_clean import clean_audio_bytes
from app.services.llm import FallbackLLM, build_llm, parse_json_object
from app.services.safety import check_student_distress
from app.services.session_store import SessionRecord, session_store, verify_evidence_quote
from app.services.stt import build_stt
from app.services.tts import build_tts

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Margaret Voice Simulation API",
    description="Fictional aged-care voice role-play prototype (no real student or resident data).",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _trainer_contact(settings: Settings) -> TrainerContact:
    return TrainerContact(
        name=settings.trainer_name,
        role=settings.trainer_role,
        email=settings.trainer_email,
        extension=settings.trainer_ext,
    )


def _require_session(session_id: str) -> SessionRecord:
    record = session_store.get(session_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return record


async def _analyze_turn(
    student_text: str,
    record: SessionRecord,
    llm: FallbackLLM,
) -> tuple[ToneAnalysis, str | None]:
    """Classify tone, consent/dignity signals, trust delta, and memory facts."""
    history_snippet = "\n".join(
        f"{e.speaker.upper()}: {e.text}" for e in record.transcript[-4:]
    )
    prompt = (
        f"Recent conversation:\n{history_snippet}\n\n"
        f"Student's latest message:\n{student_text}"
    )
    try:
        raw, provider_used = await llm.complete(
            system_prompt=TURN_ANALYZER_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=450,
            json_mode=True,
        )
        data = parse_json_object(raw)
        tone_raw = str(data.get("tone_label", "neutral"))
        tone_label: ToneLabel = (
            tone_raw
            if tone_raw in {"patient_respectful", "neutral", "rushed_forceful"}
            else "neutral"
        )
        delta_val = int(data.get("trust_delta", 0) or 0)
        delta_val = max(-2, min(2, delta_val))
        return (
            ToneAnalysis(
                tone_label=tone_label,
                tone_reason=str(data.get("tone_reason", "Tone evaluated."))[:120],
                trust_delta=delta_val,
                consent_signals=[str(x) for x in (data.get("consent_signals") or [])][:3],
                dignity_signals=[str(x) for x in (data.get("dignity_signals") or [])][:3],
                new_memory_facts=[str(x) for x in (data.get("new_memory_facts") or [])][:2],
            ),
            provider_used,
        )
    except Exception as exc:
        logger.warning("Turn analysis fallback triggered: %s", exc)
        return ToneAnalysis(), None


async def _process_student_turn(
    record: SessionRecord,
    student_text: str,
    settings: Settings,
    stt_provider: str | None = None,
    audio_clean: AudioCleanStats | None = None,
    turn_started: float | None = None,
    audio_clean_ms: int = 0,
    stt_ms: int = 0,
) -> TurnResponse:
    started = turn_started if turn_started is not None else time.perf_counter()
    llm = build_llm(settings)
    tts = build_tts(settings)
    trainer = _trainer_contact(settings)

    cleaned_text = student_text.strip()
    if not cleaned_text:
        raise HTTPException(status_code=400, detail="Spoken/typed message cannot be empty.")

    # Step 1: Run safety check and turn analysis concurrently for low latency.
    # If distress triggers, turn analysis is discarded and Margaret never speaks.
    t_safety = time.perf_counter()
    if record.mode == "support_pause":
        safety_result, safety_llm_used = await check_student_distress(
            student_text=cleaned_text,
            recent_entries=record.transcript,
            llm=llm,
            trainer=trainer,
        )
        analysis = ToneAnalysis()
    else:
        (safety_result, safety_llm_used), (analysis, _) = await asyncio.gather(
            check_student_distress(
                student_text=cleaned_text,
                recent_entries=record.transcript,
                llm=llm,
                trainer=trainer,
            ),
            _analyze_turn(cleaned_text, record, llm),
        )
    safety_analyze_ms = int((time.perf_counter() - t_safety) * 1000)

    if safety_result.is_genuine_distress:
        record.mode = "support_pause"
        record.support_pause_count += 1
        record.add_entry("student", cleaned_text)
        record.add_entry("support", safety_result.support_message)
        t_tts = time.perf_counter()
        audio_b64, audio_mime, tts_provider, tts_voice = await tts.synthesize(
            safety_result.support_message, persona="support"
        )
        tts_ms = int((time.perf_counter() - t_tts) * 1000)
        latency_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "TURN_METRICS session=%s mode=support_pause clean=%dms stt=%dms "
            "safety_analyze=%dms reply_llm=0ms tts=%dms total=%dms noise_cut=%.1fdB",
            record.session_id,
            audio_clean_ms,
            stt_ms,
            safety_analyze_ms,
            tts_ms,
            latency_ms,
            audio_clean.noise_floor_reduction_db if audio_clean else 0.0,
        )
        return TurnResponse(
            session=record.snapshot(),
            student_text=cleaned_text,
            assistant_role="support",
            assistant_text=safety_result.support_message,
            audio_base64=audio_b64,
            audio_mime=audio_mime,
            safety_triggered=True,
            safety_category=safety_result.category,
            audio_clean=audio_clean,
            provider_meta=ProviderMeta(
                stt_provider=stt_provider,
                llm_provider=safety_llm_used,
                tts_provider=tts_provider,
                tts_voice=tts_voice,
                latency_ms=latency_ms,
                latency_breakdown=LatencyBreakdown(
                    audio_clean_ms=audio_clean_ms,
                    stt_ms=stt_ms,
                    safety_analyze_ms=safety_analyze_ms,
                    reply_llm_ms=0,
                    tts_ms=tts_ms,
                    total_ms=latency_ms,
                ),
            ),
            trainer_contact=trainer,
            transcript=record.transcript,
        )

    # If paused and student hasn't pressed Resume yet, keep gently holding space.
    if record.mode == "support_pause":
        gentle_hold = (
            f"The role-play is still paused to protect your wellbeing. "
            f"You can take your time, reach out to {trainer.name} at {trainer.email}, "
            "end the session for feedback, or click 'Resume When Ready' whenever you feel comfortable."
        )
        record.add_entry("student", cleaned_text)
        record.add_entry("support", gentle_hold)
        t_tts = time.perf_counter()
        audio_b64, audio_mime, tts_provider, tts_voice = await tts.synthesize(
            gentle_hold, persona="support"
        )
        tts_ms = int((time.perf_counter() - t_tts) * 1000)
        latency_ms = int((time.perf_counter() - started) * 1000)
        return TurnResponse(
            session=record.snapshot(),
            student_text=cleaned_text,
            assistant_role="support",
            assistant_text=gentle_hold,
            audio_base64=audio_b64,
            audio_mime=audio_mime,
            safety_triggered=False,
            audio_clean=audio_clean,
            provider_meta=ProviderMeta(
                stt_provider=stt_provider,
                llm_provider=safety_llm_used,
                tts_provider=tts_provider,
                tts_voice=tts_voice,
                latency_ms=latency_ms,
                latency_breakdown=LatencyBreakdown(
                    audio_clean_ms=audio_clean_ms,
                    stt_ms=stt_ms,
                    safety_analyze_ms=safety_analyze_ms,
                    reply_llm_ms=0,
                    tts_ms=tts_ms,
                    total_ms=latency_ms,
                ),
            ),
            trainer_contact=trainer,
            transcript=record.transcript,
        )

    # Step 2: Apply turn analysis (already computed in parallel with safety check).
    record.apply_tone_analysis(analysis)
    record.add_entry(
        speaker="student",
        text=cleaned_text,
        tone_label=analysis.tone_label,
        comfort_after=record.comfort_level,
    )

    # Step 3: Generate Margaret's in-character spoken reply using updated state & memory.
    margaret_prompt = build_margaret_system_prompt(
        comfort_level=record.comfort_level,
        last_tone=analysis.tone_label,
        memory_facts=record.memory_facts,
    )
    t_reply = time.perf_counter()
    try:
        reply_text, llm_used = await llm.complete(
            system_prompt=margaret_prompt,
            messages=record.llm_history(max_entries=16),
            temperature=0.65,
            max_tokens=320,
            json_mode=False,
        )
    except Exception as exc:
        logger.error("Margaret LLM reply failed: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Language model is temporarily unavailable. Please try again.",
        ) from exc
    reply_llm_ms = int((time.perf_counter() - t_reply) * 1000)

    record.add_entry("margaret", reply_text, comfort_after=record.comfort_level)
    t_tts = time.perf_counter()
    audio_b64, audio_mime, tts_provider, tts_voice = await tts.synthesize(
        reply_text, persona="margaret"
    )
    tts_ms = int((time.perf_counter() - t_tts) * 1000)
    latency_ms = int((time.perf_counter() - started) * 1000)
    logger.info(
        "TURN_METRICS session=%s mode=in_character clean=%dms stt=%dms "
        "safety_analyze=%dms reply_llm=%dms tts=%dms total=%dms comfort=%d tone=%s noise_cut=%.1fdB",
        record.session_id,
        audio_clean_ms,
        stt_ms,
        safety_analyze_ms,
        reply_llm_ms,
        tts_ms,
        latency_ms,
        record.comfort_level,
        analysis.tone_label,
        audio_clean.noise_floor_reduction_db if audio_clean else 0.0,
    )

    return TurnResponse(
        session=record.snapshot(),
        student_text=cleaned_text,
        assistant_role="margaret",
        assistant_text=reply_text,
        audio_base64=audio_b64,
        audio_mime=audio_mime,
        safety_triggered=False,
        tone_analysis=analysis,
        audio_clean=audio_clean,
        provider_meta=ProviderMeta(
            stt_provider=stt_provider,
            llm_provider=llm_used,
            tts_provider=tts_provider,
            tts_voice=tts_voice,
            latency_ms=latency_ms,
            latency_breakdown=LatencyBreakdown(
                audio_clean_ms=audio_clean_ms,
                stt_ms=stt_ms,
                safety_analyze_ms=safety_analyze_ms,
                reply_llm_ms=reply_llm_ms,
                tts_ms=tts_ms,
                total_ms=latency_ms,
            ),
        ),
        trainer_contact=trainer,
        transcript=record.transcript,
    )


@app.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        app_env=settings.app_env,
        configured_providers={
            "groq_llm": bool(settings.groq_api_key),
            "gemini_llm": bool(settings.gemini_api_key),
            "openai_llm": bool(settings.openai_api_key),
            "deepgram_stt_tts": bool(settings.deepgram_api_key),
            "sarvam_tts": bool(settings.sarvam_api_key),
        },
        defaults={
            "stt_primary": settings.stt_provider,
            "tts_primary": settings.tts_provider,
            "margaret_voice": (
                settings.edge_margaret_voice
                if settings.tts_provider == "edge"
                else settings.sarvam_margaret_speaker
                if settings.tts_provider == "sarvam"
                else settings.deepgram_margaret_voice
            ),
            "support_voice": (
                settings.edge_support_voice
                if settings.tts_provider == "edge"
                else settings.sarvam_support_speaker
                if settings.tts_provider == "sarvam"
                else settings.deepgram_support_voice
            ),
            "noise_reduction": str(settings.enable_noise_reduction).lower(),
        },
    )


@app.post("/api/session/start", response_model=StartSessionResponse)
async def start_session() -> StartSessionResponse:
    started = time.perf_counter()
    settings = get_settings()
    record = session_store.create()
    record.add_entry("margaret", MARGARET_OPENING_LINE, comfort_after=record.comfort_level)

    tts = build_tts(settings)
    audio_b64, audio_mime, tts_provider, tts_voice = await tts.synthesize(
        MARGARET_OPENING_LINE, persona="margaret"
    )
    latency_ms = int((time.perf_counter() - started) * 1000)

    return StartSessionResponse(
        session=record.snapshot(),
        assistant_role="margaret",
        assistant_text=MARGARET_OPENING_LINE,
        audio_base64=audio_b64,
        audio_mime=audio_mime,
        provider_meta=ProviderMeta(
            tts_provider=tts_provider,
            tts_voice=tts_voice,
            latency_ms=latency_ms,
        ),
        trainer_contact=_trainer_contact(settings),
    )


@app.post("/api/session/{session_id}/turn-audio", response_model=TurnResponse)
async def turn_audio(
    session_id: str,
    audio: UploadFile = File(...),
    noise_reduction: bool = Form(default=True),
) -> TurnResponse:
    record = _require_session(session_id)
    settings = get_settings()

    turn_started = time.perf_counter()
    raw_bytes = await audio.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
    if len(raw_bytes) > settings.max_audio_bytes:
        raise HTTPException(status_code=413, detail="Audio clip exceeds 12 MB limit.")

    t_clean = time.perf_counter()
    cleaned_bytes, cleaned_name, clean_stats = clean_audio_bytes(
        audio_bytes=raw_bytes,
        filename=audio.filename or "recording.wav",
        enable_noise_reduction=noise_reduction and settings.enable_noise_reduction,
        silence_rms_threshold=settings.silence_rms_threshold,
    )
    audio_clean_ms = int((time.perf_counter() - t_clean) * 1000)

    if clean_stats.is_too_quiet:
        quiet_prompt = "I'm sorry dear, I didn't quite catch that. Could you speak a little closer to the microphone?"
        total_ms = int((time.perf_counter() - turn_started) * 1000)
        return TurnResponse(
            session=record.snapshot(),
            student_text="(No clear speech detected)",
            assistant_role="margaret" if record.mode == "in_character" else "support",
            assistant_text=quiet_prompt,
            audio_clean=clean_stats,
            warning="Audio sounded mostly like background noise or silence. Please try speaking again.",
            provider_meta=ProviderMeta(
                latency_ms=total_ms,
                latency_breakdown=LatencyBreakdown(
                    audio_clean_ms=audio_clean_ms, total_ms=total_ms
                ),
            ),
            trainer_contact=_trainer_contact(settings),
            transcript=record.transcript,
        )

    stt = build_stt(settings)
    t_stt = time.perf_counter()
    try:
        transcript_text, stt_used = await stt.transcribe(cleaned_bytes, cleaned_name)
    except Exception as exc:
        logger.error("STT failed: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="Speech-to-text service is temporarily unavailable.",
        ) from exc
    stt_ms = int((time.perf_counter() - t_stt) * 1000)

    if not transcript_text.strip():
        total_ms = int((time.perf_counter() - turn_started) * 1000)
        return TurnResponse(
            session=record.snapshot(),
            student_text="(No speech recognized)",
            assistant_role="margaret" if record.mode == "in_character" else "support",
            assistant_text="Pardon me, love—I didn't hear any words there. Mind saying that again?",
            audio_clean=clean_stats,
            warning="Could not transcribe words from the recording. Try again or reduce room noise.",
            provider_meta=ProviderMeta(
                stt_provider=stt_used,
                latency_ms=total_ms,
                latency_breakdown=LatencyBreakdown(
                    audio_clean_ms=audio_clean_ms, stt_ms=stt_ms, total_ms=total_ms
                ),
            ),
            trainer_contact=_trainer_contact(settings),
            transcript=record.transcript,
        )

    return await _process_student_turn(
        record=record,
        student_text=transcript_text,
        settings=settings,
        stt_provider=stt_used,
        audio_clean=clean_stats,
        turn_started=turn_started,
        audio_clean_ms=audio_clean_ms,
        stt_ms=stt_ms,
    )


@app.post("/api/session/{session_id}/turn-text", response_model=TurnResponse)
async def turn_text(session_id: str, payload: TextTurnRequest) -> TurnResponse:
    record = _require_session(session_id)
    settings = get_settings()
    return await _process_student_turn(
        record=record,
        student_text=payload.text,
        settings=settings,
        stt_provider="text_input",
    )


@app.post("/api/session/{session_id}/resume", response_model=ResumeResponse)
async def resume_session(session_id: str) -> ResumeResponse:
    record = _require_session(session_id)
    settings = get_settings()
    record.mode = "in_character"
    record.add_entry("margaret", RESUME_LINE, comfort_after=record.comfort_level)
    tts = build_tts(settings)
    audio_b64, audio_mime, tts_provider, tts_voice = await tts.synthesize(
        RESUME_LINE, persona="margaret"
    )
    return ResumeResponse(
        session=record.snapshot(),
        assistant_role="margaret",
        assistant_text=RESUME_LINE,
        audio_base64=audio_b64,
        audio_mime=audio_mime,
        provider_meta=ProviderMeta(tts_provider=tts_provider, tts_voice=tts_voice),
    )


def _coerce_rating(value: object) -> FeedbackRating:
    text = str(value)
    if text in {"Strong", "Developing", "Needs Focus"}:
        return text  # type: ignore[return-value]
    return "Developing"


@app.post("/api/session/{session_id}/feedback", response_model=FeedbackReport)
async def end_and_feedback(session_id: str) -> FeedbackReport:
    record = _require_session(session_id)
    settings = get_settings()
    record.mode = "ended"
    student_turns = record.student_utterances()

    if not student_turns:
        return FeedbackReport(
            session_id=record.session_id,
            summary="No student turns were recorded yet. Start a short conversation with Margaret to receive tailored feedback.",
            communication=FeedbackDomain(
                rating="Developing", bullets=["Speak or type at least one turn before ending."]
            ),
            consent=FeedbackDomain(
                rating="Developing", bullets=["Try asking Margaret for permission before mentioning the shower."]
            ),
            dignity=FeedbackDomain(
                rating="Developing", bullets=["Introduce yourself calmly and acknowledge how she feels."]
            ),
            key_strength="You opened the simulation ready to practice.",
            next_practice_tip="Start with: 'Hello Margaret, my name is ___. Would it be alright if we chat for a minute?'",
            wellbeing_pause_noted=record.support_pause_count > 0,
            turns_evaluated=0,
            final_comfort_level=record.comfort_level,
        )

    llm = build_llm(settings)
    transcript_block = format_transcript_for_prompt(record.transcript)
    user_prompt = (
        f"Session final comfort level: {record.comfort_level}/10\n"
        f"Support pause triggered: {record.support_pause_count > 0}\n\n"
        f"Exact Transcript:\n{transcript_block}"
    )

    try:
        raw, _ = await llm.complete(
            system_prompt=FEEDBACK_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
            temperature=0.2,
            max_tokens=950,
            json_mode=True,
        )
        data = parse_json_object(raw)
    except Exception as exc:
        logger.warning("Feedback LLM failed (%s); returning deterministic fallback.", exc)
        data = {
            "summary": "Thank you for completing this practice session with Margaret.",
            "communication": {
                "rating": "Developing",
                "bullets": ["Review how gently you paced your sentences."],
                "evidence_quote": student_turns[0][:80],
            },
            "consent": {
                "rating": "Developing",
                "bullets": ["Check whether you asked permission and offered small choices."],
                "evidence_quote": None,
            },
            "dignity": {
                "rating": "Developing",
                "bullets": ["Focus on validating Margaret's worry about feeling cold or rushed."],
                "evidence_quote": None,
            },
            "key_strength": "You engaged directly with a challenging resident scenario.",
            "next_practice_tip": "Try offering a choice: 'Would you prefer a warm towel first or to wait until after tea?'",
        }

    def _build_domain(key: str) -> FeedbackDomain:
        block = data.get(key)
        d = block if isinstance(block, dict) else {}
        bullets = [str(b)[:140] for b in (d.get("bullets") or [])][:3]
        raw_quote = str(d.get("evidence_quote")) if d.get("evidence_quote") else None
        return FeedbackDomain(
            rating=_coerce_rating(d.get("rating")),
            bullets=bullets or ["Continue practicing calm, respectful phrasing."],
            evidence_quote=verify_evidence_quote(raw_quote, student_turns),
        )

    return FeedbackReport(
        session_id=record.session_id,
        summary=str(data.get("summary", "Session completed.")),
        communication=_build_domain("communication"),
        consent=_build_domain("consent"),
        dignity=_build_domain("dignity"),
        key_strength=str(data.get("key_strength", "You stayed engaged with the exercise.")),
        next_practice_tip=str(
            data.get(
                "next_practice_tip",
                "Pause, validate her worry, and offer one small comfortable choice.",
            )
        ),
        wellbeing_pause_noted=record.support_pause_count > 0,
        turns_evaluated=len(student_turns),
        final_comfort_level=record.comfort_level,
    )


@app.delete("/api/session/{session_id}", response_model=DeleteSessionResponse)
async def delete_session(session_id: str) -> DeleteSessionResponse:
    deleted = session_store.delete(session_id)
    return DeleteSessionResponse(session_id=session_id, deleted=deleted)
