# One-Page Design Note — Speaking with Margaret (Voice Care Prototype)

**Submission:** Gemini Education Internship Assignment | **Date:** 28 December 2026  
**Data Policy:** 100% fictional persona (*Margaret*, Willowbrook Care Home) and fictional trainer (*Dr. Sarah Collins*). Zero real student or resident data is used or persisted.

---

## 1. Design Choices

- **Two-Layer Architecture (FastAPI + Streamlit):** All AI, STT, TTS, noise reduction, and safety logic sit behind a typed FastAPI REST API (`app/`), while the Streamlit UI (`streamlit_app.py`) is a thin voice-first client communicating via exact `session_id` primary keys. This keeps API keys strictly server-side and allows swapping the UI (e.g., Next.js or LMS embed) without rewriting the simulation engine.
- **Pluggable Provider Factories (No Hardcoded Models):** `build_llm()`, `build_stt()`, and `build_tts()` load models from `.env` and switch by `APP_ENV` (`dev`: Groq `qwen/qwen3.8-27b` → Gemini `gemini-2.5-flash` fallback; `prod`: OpenAI `gpt-4o-mini` ready). Voice input uses **Deepgram `nova-3`** (fallback: **Groq Whisper `whisper-large-v3-turbo`**); voice output uses **Deepgram Aura-2** (fallback: **Sarvam `bulbul:v3`**).
- **Audibly Distinct Voices for Safety Boundary:** Margaret uses a warm, mature voice (`aura-2-athena-en`, fallback British `aura-2-pandora-en`), while out-of-character **Support Mode** immediately switches to a separate, calm, clear voice (`aura-2-thalia-en`) alongside a visual rose/amber banner. Students both *see* and *hear* that the role-play has paused.
- **Stateful Behavior & Memory (Not Single-Prompt Hope):** Each student turn passes through a structured JSON **Turn Analyzer** that extracts `tone_label`, `trust_delta` (-2 to +2), consent/dignity observations, and new memory facts (e.g., promises of tea or a warm towel). Python deterministically updates `comfort_level` (0–10, starting at 3/10), so rushed/forceful speech pushes Margaret into anxious refusal while patient, choice-giving speech softens her toward small cooperative steps.
- **Two-Layer Student Distress Guardrail:** Runs *before* Margaret ever responds. Layer 1 catches explicit crisis/panic cues deterministically (zero latency). Layer 2 uses a low-temperature LLM classifier to separate **genuine personal distress** (grief trigger, shaking, overwhelmed) from normal role-play firmness. When triggered, the simulation enters `support_pause` and directs the student to the fictional trainer (`Dr. Sarah Collins`, `trainer@gemini-edu-sim.example`, `Ext. 402`).
- **Lightweight Background Noise Reduction:** Before STT, a pure NumPy/SciPy DSP pipeline (`audio_clean.py`) applies an 85 Hz high-pass Butterworth filter (fan/AC rumble), adaptive STFT spectral gating (stationary room noise), edge silence trimming, and quiet-clip detection (so fan-only audio never triggers phantom replies). Toggleable in the sidebar.
- **Grounded End-of-Session Feedback:** Post-session feedback evaluates **Communication**, **Consent**, and **Dignity** using a concise structured rubric. Python verifies every `evidence_quote` verbatim against the student's actual transcript so the LLM cannot fabricate quotes.

---

## 2. Current Limitations

- **Turn-based vs. Full-Duplex Audio:** Recording uses turn-based push/click-to-stop (`st.audio_input`), so students cannot interrupt (*barge in*) mid-sentence. Measured warm turn latency (India → US APIs, keep-alive HTTP pool): **~4.9 s total** (`noise clean 21 ms` · `STT 397 ms` · `parallel safety+tone 588 ms` · `reply LLM 496 ms` · `Deepgram Aura-2 MP3 TTS ~3.4 s` — TTS download accounts for ~70% of wait; Sarvam `bulbul:v3` tested at `~2.0 s` if Indian-English voice is preferred).
- **Stationary Noise Only:** Spectral gating handles steady hum/fan noise well, but struggles with overlapping background *speech* (TV, crowded ward, café chatter).
- **Single-Language & Accent Bias:** Prompts, distress rules, and default voices target English. Mild cognitive-impairment phrasing is simulated via persona prompting, not clinically validated speech pathology.
- **In-Memory State:** Sessions live in RAM only—intentionally privacy-safe for a prototype, but lost on server restart and not suitable for multi-worker deployment without Redis.
- **Tone & Distress Nuance:** Sarcasm, flat vocal prosody (audio emotion vs. transcript words), and subtle distress remain imperfect—human trainer oversight is still essential.

---

## 3. Estimated Cost per 5-Minute Session

Assumptions: ~8 student turns, ~2.5 min student audio, ~2.5 min spoken replies (~1,600 TTS characters), ~11.3k LLM input tokens + ~2.4k output tokens total (using published list rates as of Dec 2026; excludes free tiers/credits):

| Component | Model / Provider | Rate | Est. Usage | Cost / Session |
|---|---|---|---|---|
| **STT** | Deepgram `nova-3` (pre-recorded) | \$0.0043 / min | 2.5 min | **\$0.0108** |
| **LLM** | Groq `qwen/qwen3.8-27b` | \$0.80 / M in, \$4.00 / M out | 11.3k in / 2.4k out | **\$0.0186** |
| **TTS** | Deepgram Aura-2 | \$0.030 / 1k chars | 1,600 chars | **\$0.0480** |
| **Noise Clean** | Local NumPy / SciPy DSP | Local CPU | ~20 ms / turn | **\$0.0000** |
| **Total (Primary)** | | | | **~\$0.077 / session** |

*Notes:* Running 100 student practice sessions costs **~\$7.70**. Switching STT fallback to Groq Whisper (`\$0.04/hr` → `\$0.0017/session`) reduces total cost to **~\$0.068/session**. In production (`APP_ENV=prod`), switching the LLM to **OpenAI `gpt-4o-mini`** (`\$0.15/M in`, `\$0.60/M out` → ~\$0.0032/session) or **Gemini `2.5-flash`** (`\$0.30/M in`, `\$2.50/M out` → ~\$0.0094/session) plus Deepgram Growth tier (`\$0.027/1k chars`) drops total cost to **~\$0.048–\$0.065/session**!

---

## 4. Next Steps (Pilot → Production)

1. **Full-Duplex Real-Time Voice:** Migrate turn-based REST to **LiveKit `AgentSession` (WebRTC)** with Silero VAD, streaming STT/TTS, barge-in support, and real-time **RNNoise / Krisp BVC** for overlapping background voices.
2. **Acoustic Prosody Signals:** Pass speaking pace (WPM), pauses, and volume spikes into the Turn Analyzer—since a *rushed* student isn't revealed by words alone.
3. **Clinical Review & Eval Suite:** Co-review Margaret's prompt, consent rubric, and distress triggers with aged-care educators; expand `pytest` with a golden evaluation dataset (20+ adversarial, distressed, and borderline utterances) measuring false negatives/positives.
4. **Auth, LMS & Trainer Alerts:** Add institution SSO, Redis-backed expiring sessions (zero audio retained unless consented), and opt-in real-time webhook alerts to an on-duty trainer when `support_pause` fires.
5. **Multilingual & Accessibility Expansion:** Wire Sarvam `bulbul:v3` / multilingual Deepgram packs for non-English trainees, adjustable speech pace, and keyboard-first/screen-reader WCAG 2.1 AA audit.
