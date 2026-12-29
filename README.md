# Speaking with Margaret — Aged-Care Voice Simulation Prototype

A simple, privacy-safe voice training web prototype where healthcare students practice speaking with **Margaret**, a fictional 82-year-old resident with mild memory loss who is reluctant to take a shower.

> **Privacy & Fictional Data Notice:** Margaret, Willowbrook Care Home, and Dr. Sarah Collins (`trainer@gemini-edu-sim.example`) are **100% fictional**. Sessions live strictly in RAM (no database, no audio saved to disk) and can be deleted anytime via **Clear Session & Delete Memory**. Use no real student or resident data.

## Live Demo

- **3-Minute Demo Video (YouTube Unlisted):** https://youtu.be/MtjjKirr690
- **Web App (Streamlit):** https://margaret-voice-prototypegit-jupguvexcn26qzp5tknmme.streamlit.app/
- **Backend API (Render):** https://margaret-voice-prototype.onrender.com/api/health *(Note: Free tier may take ~30–50s to wake after idle time.)*

---

## Features Mapped to Assignment Requirements

| Requirement | Implementation |
|---|---|
| **Voice input & voice reply** | Streamlit `st.audio_input()` → FastAPI DSP noise cleanup → **Deepgram `nova-3`** STT (fallback: Groq Whisper) → **`edge-tts`** dual-voice neural TTS (`st.audio` autoplay; fallback: **Deepgram Aura-2 → Sarvam `bulbul:v3`**). Optional text-input fallback included. |
| **In-character persona + memory** | Structured Margaret persona card + full turn history + per-session extracted memory facts (promises, preferences, worries). |
| **Rushed vs. patient adaptation** | Server-side Turn Analyzer computes `tone_label`, `trust_delta`, consent/dignity signals, and updates `comfort_level` (`0–10`, starting at `3/10`). |
| **Distress safety step-out** | 2-layer guardrail (deterministic crisis cues + LLM classifier) runs *before* Margaret speaks. On genuine student distress, pauses into `support_pause`, switches to a **distinct calm voice**, and directs the student to the fictional trainer. |
| **Short structured feedback** | End-of-session rubric covering **Communication**, **Consent**, and **Dignity** with Python-verified verbatim transcript quotes + `.txt` download. |
| **Background noise reduction** | Toggleable pure NumPy/SciPy DSP pipeline (`85 Hz` high-pass Butterworth filter + adaptive STFT spectral gating + silence trim + quiet-clip guard). |

---

## Architecture

```text
Streamlit UI (streamlit_app.py)
   │  REST (exact session_id PK, no API keys in UI)
   ▼
FastAPI Backend (app/main.py)
   ├── audio_clean.py     (85 Hz HPF + STFT spectral gating + silence trim)
   ├── stt.py             (build_stt: Deepgram nova-3 -> Groq Whisper)
   ├── safety.py          (Layer-1 regex + Layer-2 LLM distress check)
   ├── llm.py             (build_llm: Groq -> Gemini fallback; prod OpenAI ready)
   ├── session_store.py   (in-memory state, comfort 0-10, memory facts, quote check)
   └── tts.py             (build_tts: edge-tts dual voices -> Deepgram Aura-2 -> Sarvam bulbul:v3)
```

---

## Project Structure

```text
margaret-voice-prototype/
├── app/
│   ├── main.py              # FastAPI endpoints
│   ├── config.py            # .env loader (no hardcoded models/keys)
│   ├── schemas.py           # Strict Pydantic v2 models
│   ├── prompts.py           # Persona, analyzer, safety & feedback prompts
│   └── services/            # audio_clean, llm, stt, tts, safety, session_store
├── streamlit_app.py         # Voice-first Streamlit frontend
├── tests/test_core.py       # pytest unit & API tests
├── docs/
│   └── ONE_PAGE_NOTE.md     # Design choices, limitations, cost/session, next steps
├── .env.example             # Safe configuration template
├── .gitignore               # Ignores .env, caches, audio files
├── pytest.ini
└── requirements.txt
```

---

## Quick Start (Local)

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure `.env`
```bash
copy .env.example .env   # Windows (use `cp` on macOS/Linux)
```
Fill in your keys inside `.env` (never commit `.env`!):
- `GROQ_API_KEY` + `GEMINI_API_KEY` (LLM + fallback)
- `DEEPGRAM_API_KEY` (STT `nova-3` + dual-voice Aura-2 TTS)
- `SARVAM_API_KEY` (optional TTS fallback via `bulbul:v3`)

### 3. Run FastAPI Backend (Terminal 1)
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Health check: `http://127.0.0.1:8000/api/health`

### 4. Run Streamlit Frontend (Terminal 2)
```bash
streamlit run streamlit_app.py --server.port 8501
```
Open: `http://localhost:8501` (use **headphones** so speaker audio does not echo into the mic).

### 5. Run Tests
```bash
pytest -v
```

---

## Key API Endpoints

- `GET  /api/health` — configured provider status (never leaks secret values)
- `POST /api/session/start` — create session + Margaret opening voice clip
- `POST /api/session/{session_id}/turn-audio` — clean audio → STT → safety → reply → TTS
- `POST /api/session/{session_id}/turn-text` — same pipeline for typed fallback/tests
- `POST /api/session/{session_id}/resume` — explicitly resume after `support_pause`
- `POST /api/session/{session_id}/feedback` — Communication, Consent & Dignity report
- `DELETE /api/session/{session_id}` — immediately delete session from memory

---

## Submission Docs

- **One-Page Note:** [docs/ONE_PAGE_NOTE.md](docs/ONE_PAGE_NOTE.md)
