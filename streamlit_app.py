"""Streamlit voice-first frontend for the Margaret Simulation Prototype.

Follows the FastAPI Bridge pattern: communicates exclusively with the FastAPI
REST backend via BACKEND_URL and never imports API keys or calls LLMs directly.
"""

from __future__ import annotations

import base64
import hashlib
import html
import os
import time

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT_S = 35

st.set_page_config(
    page_title="Margaret — Voice Care Simulation",
    page_icon="🫖",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
:root {
  --bg-warm: #FAF7F2;
  --sidebar-bg: #EFE9DF;
  --surface: #FFFFFF;
  --sage: #245749;
  --sage-hover: #1B4338;
  --sage-soft: #E1EFE9;
  --slate-text: #1F2933;
  --muted: #4A5568;
  --border: #D6CEC2;
  --amber-bg: #FFF6E5;
  --amber-border: #C05621;
  --amber-text: #652B19;
  --rose-bg: #FEF2F2;
  --rose-border: #B91C1C;
  --rose-text: #7F1D1D;
}

.stApp {
  background-color: var(--bg-warm);
  color: var(--slate-text);
}

/* Keep top header bar matching page background */
header[data-testid="stHeader"] {
  background-color: var(--bg-warm);
  color: var(--slate-text);
}

/* Cohesive high-contrast sidebar */
section[data-testid="stSidebar"] {
  background-color: var(--sidebar-bg);
  border-right: 1px solid var(--border);
  color: var(--slate-text);
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] .stCaption {
  color: var(--slate-text);
}

/* High-contrast headings, body, captions, and metrics */
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
  color: #16212B;
}

.stApp p, .stApp li, .stApp label {
  color: var(--slate-text);
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
  color: var(--muted);
}

[data-testid="stMetric"] {
  background-color: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 12px 16px;
}

[data-testid="stMetricLabel"] p,
[data-testid="stMetricValue"] {
  color: var(--slate-text);
}

/* Expander surface & readable header */
[data-testid="stExpander"] {
  background-color: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
}

[data-testid="stExpander"] summary {
  color: var(--slate-text);
}

/* Privacy badge */
.privacy-pill {
  display: inline-block;
  background: var(--sage-soft);
  color: #184237;
  border: 1px solid #9EC5B7;
  border-radius: 999px;
  padding: 6px 14px;
  font-size: 0.82rem;
  font-weight: 700;
  letter-spacing: 0.02em;
  margin-bottom: 10px;
}

/* Scenario intro card */
.hero-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 24px 28px;
  box-shadow: 0 2px 10px rgba(31, 41, 51, 0.05);
  margin-bottom: 18px;
  color: var(--slate-text);
}

.hero-card h3,
.hero-card p,
.hero-card li,
.hero-card strong {
  color: var(--slate-text);
}

/* Conversation bubbles with strong WCAG contrast */
.msg-card {
  border-radius: 14px;
  padding: 15px 18px;
  margin: 10px 0;
  border: 1px solid var(--border);
  line-height: 1.6;
  font-size: 1rem;
  color: #16212B;
}

.msg-margaret {
  background: #FFFFFF;
  border-left: 6px solid var(--sage);
}

.msg-student {
  background: #E8F1FA;
  border-left: 6px solid #2B5E8C;
}

.msg-support {
  background: var(--rose-bg);
  border-left: 6px solid var(--rose-border);
  color: var(--rose-text);
}

.speaker-label {
  font-size: 0.78rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: #3E4C59;
  margin-bottom: 5px;
}

.msg-support .speaker-label {
  color: #991B1B;
}

/* Safety support banner */
.support-banner {
  background: var(--amber-bg);
  border: 2px solid var(--amber-border);
  border-radius: 14px;
  padding: 18px 22px;
  margin: 14px 0;
  color: var(--amber-text);
}

.support-banner h4,
.support-banner p,
.support-banner strong {
  color: var(--amber-text);
}

.support-banner code {
  background: #FDE8CC;
  color: #5A220E;
  padding: 2px 6px;
  border-radius: 5px;
}

/* Feedback cards */
.feedback-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 18px 20px;
  height: 100%;
  box-shadow: 0 2px 8px rgba(31, 41, 51, 0.05);
  color: var(--slate-text);
}

.feedback-card h4,
.feedback-card li {
  color: var(--slate-text);
}

.rating-badge {
  display: inline-block;
  padding: 3px 12px;
  border-radius: 999px;
  font-size: 0.8rem;
  font-weight: 700;
  margin-bottom: 10px;
}

.rating-strong { background: #D1FAE5; color: #065F46; border: 1px solid #6EE7B7; }
.rating-developing { background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }
.rating-needs { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }

.quote-box {
  background: #F2EDE4;
  border-left: 4px solid var(--sage);
  padding: 8px 12px;
  border-radius: 6px;
  font-style: italic;
  font-size: 0.9rem;
  margin-top: 8px;
  color: #1F2933;
}

/* Crisp primary & secondary buttons */
.stButton > button,
.stDownloadButton > button {
  min-height: 44px;
  border-radius: 10px;
  font-weight: 600;
  border: 1px solid #BEB4A5;
  background-color: #FFFFFF;
  color: #1F2933;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
  border-color: var(--sage);
  color: var(--sage);
  background-color: #F4F8F6;
}

.stButton > button[kind="primary"] {
  background-color: var(--sage);
  border-color: var(--sage);
  color: #FFFFFF;
}

.stButton > button[kind="primary"]:hover {
  background-color: var(--sage-hover);
  border-color: var(--sage-hover);
  color: #FFFFFF;
}

.stButton > button[kind="primary"] p,
.stButton > button[kind="primary"] span {
  color: #FFFFFF;
}

/* Tone pills */
.tone-pill {
  display: inline-block;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 0.76rem;
  font-weight: 700;
  margin-left: 8px;
}
.tone-patient { background: #D1FAE5; color: #065F46; border: 1px solid #6EE7B7; }
.tone-neutral { background: #E5E7EB; color: #1F2937; border: 1px solid #CBD5E1; }
.tone-rushed { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _init_state() -> None:
    defaults: dict[str, object] = {
        "session_data": None,
        "transcript": [],
        "latest_audio_b64": None,
        "latest_audio_mime": "audio/mpeg",
        "latest_audio_key": 0,
        "last_played_audio_key": 0,
        "latest_meta": {},
        "latency_history": [],
        "latest_clean_stats": None,
        "latest_warning": None,
        "trainer_contact": None,
        "feedback_report": None,
        "mic_nonce": 0,
        "last_audio_sha": None,
        "text_nonce": 0,
        "api_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _check_health() -> dict[str, object] | None:
    try:
        resp = requests.get(f"{BACKEND_URL}/api/health", timeout=4)
        if resp.ok:
            return resp.json()
    except requests.RequestException:
        return None
    return None


def _store_audio(audio_b64: str | None, audio_mime: str | None) -> None:
    st.session_state.latest_audio_b64 = audio_b64
    st.session_state.latest_audio_mime = audio_mime or "audio/mpeg"
    if audio_b64:
        st.session_state.latest_audio_key += 1


def _record_latency(
    input_type: str,
    meta: dict[str, object],
    clean_stats: dict[str, object] | None,
    session_data: dict[str, object] | None,
    client_ms: int,
) -> None:
    breakdown = meta.get("latency_breakdown")
    bd = breakdown if isinstance(breakdown, dict) else {}
    history = st.session_state.latency_history
    if not isinstance(history, list):
        history = []
    history.append(
        {
            "Turn": len(history) + 1,
            "Input": input_type,
            "Clean (ms)": int(bd.get("audio_clean_ms", 0) or 0),
            "STT (ms)": int(bd.get("stt_ms", 0) or 0),
            "Safety+Tone (ms)": int(bd.get("safety_analyze_ms", 0) or 0),
            "Reply LLM (ms)": int(bd.get("reply_llm_ms", 0) or 0),
            "TTS (ms)": int(bd.get("tts_ms", 0) or 0),
            "Backend Total (ms)": int(bd.get("total_ms", meta.get("latency_ms", 0)) or 0),
            "Roundtrip (ms)": client_ms,
            "Noise Cut (dB)": float(clean_stats.get("noise_floor_reduction_db", 0.0))
            if isinstance(clean_stats, dict)
            else 0.0,
            "Comfort": int(session_data.get("comfort_level", 0))
            if isinstance(session_data, dict)
            else 0,
            "Tone": str(session_data.get("last_tone") or "-"),
        }
    )
    st.session_state.latency_history = history


def _start_session() -> None:
    st.session_state.api_error = None
    st.session_state.feedback_report = None
    st.session_state.latest_warning = None
    st.session_state.latest_clean_stats = None
    st.session_state.last_audio_sha = None
    st.session_state.latency_history = []
    try:
        resp = requests.post(f"{BACKEND_URL}/api/session/start", timeout=REQUEST_TIMEOUT_S)
        resp.raise_for_status()
        data = resp.json()
        st.session_state.session_data = data["session"]
        st.session_state.trainer_contact = data["trainer_contact"]
        st.session_state.transcript = [
            {
                "turn_number": 1,
                "speaker": data["assistant_role"],
                "text": data["assistant_text"],
                "tone_label": None,
            }
        ]
        st.session_state.latest_meta = data.get("provider_meta", {})
        _store_audio(data.get("audio_base64"), data.get("audio_mime"))
        st.session_state.mic_nonce += 1
        st.session_state.text_nonce += 1
    except Exception as exc:
        st.session_state.api_error = f"Could not start session: {exc}"


def _send_audio_turn(audio_bytes: bytes, filename: str, noise_reduction: bool) -> None:
    session = st.session_state.session_data
    if not session:
        return
    st.session_state.api_error = None
    st.session_state.latest_warning = None
    try:
        t0 = time.perf_counter()
        resp = requests.post(
            f"{BACKEND_URL}/api/session/{session['session_id']}/turn-audio",
            files={"audio": (filename, audio_bytes, "audio/wav")},
            data={"noise_reduction": "true" if noise_reduction else "false"},
            timeout=REQUEST_TIMEOUT_S,
        )
        client_ms = int((time.perf_counter() - t0) * 1000)
        resp.raise_for_status()
        data = resp.json()
        st.session_state.session_data = data["session"]
        st.session_state.transcript = data.get("transcript", st.session_state.transcript)
        st.session_state.latest_clean_stats = data.get("audio_clean")
        st.session_state.latest_warning = data.get("warning")
        st.session_state.latest_meta = data.get("provider_meta", {})
        st.session_state.trainer_contact = data.get("trainer_contact", st.session_state.trainer_contact)
        _record_latency("audio", st.session_state.latest_meta, st.session_state.latest_clean_stats, st.session_state.session_data, client_ms)
        _store_audio(data.get("audio_base64"), data.get("audio_mime"))
        st.session_state.mic_nonce += 1
    except Exception as exc:
        st.session_state.api_error = f"Audio turn failed: {exc}"


def _send_text_turn(text: str) -> None:
    session = st.session_state.session_data
    if not session or not text.strip():
        return
    st.session_state.api_error = None
    st.session_state.latest_warning = None
    try:
        t0 = time.perf_counter()
        resp = requests.post(
            f"{BACKEND_URL}/api/session/{session['session_id']}/turn-text",
            json={"text": text.strip()},
            timeout=REQUEST_TIMEOUT_S,
        )
        client_ms = int((time.perf_counter() - t0) * 1000)
        resp.raise_for_status()
        data = resp.json()
        st.session_state.session_data = data["session"]
        st.session_state.transcript = data.get("transcript", st.session_state.transcript)
        st.session_state.latest_meta = data.get("provider_meta", {})
        st.session_state.trainer_contact = data.get("trainer_contact", st.session_state.trainer_contact)
        _record_latency("text", st.session_state.latest_meta, None, st.session_state.session_data, client_ms)
        _store_audio(data.get("audio_base64"), data.get("audio_mime"))
        st.session_state.text_nonce += 1
    except Exception as exc:
        st.session_state.api_error = f"Message failed: {exc}"


def _resume_simulation() -> None:
    session = st.session_state.session_data
    if not session:
        return
    st.session_state.api_error = None
    try:
        resp = requests.post(
            f"{BACKEND_URL}/api/session/{session['session_id']}/resume",
            timeout=REQUEST_TIMEOUT_S,
        )
        resp.raise_for_status()
        data = resp.json()
        st.session_state.session_data = data["session"]
        st.session_state.transcript.append(
            {
                "turn_number": len(st.session_state.transcript) + 1,
                "speaker": data["assistant_role"],
                "text": data["assistant_text"],
                "tone_label": None,
            }
        )
        st.session_state.latest_meta = data.get("provider_meta", {})
        _store_audio(data.get("audio_base64"), data.get("audio_mime"))
        st.session_state.mic_nonce += 1
    except Exception as exc:
        st.session_state.api_error = f"Could not resume: {exc}"


def _end_and_feedback() -> None:
    session = st.session_state.session_data
    if not session:
        return
    st.session_state.api_error = None
    try:
        resp = requests.post(
            f"{BACKEND_URL}/api/session/{session['session_id']}/feedback",
            timeout=REQUEST_TIMEOUT_S,
        )
        resp.raise_for_status()
        report = resp.json()
        st.session_state.feedback_report = report
        session["mode"] = "ended"
        st.session_state.session_data = session
    except Exception as exc:
        st.session_state.api_error = f"Could not generate feedback: {exc}"


def _clear_and_reset() -> None:
    session = st.session_state.session_data
    if session:
        try:
            requests.delete(f"{BACKEND_URL}/api/session/{session['session_id']}", timeout=6)
        except requests.RequestException:
            pass
    for key in [
        "session_data",
        "transcript",
        "latest_audio_b64",
        "latest_meta",
        "latency_history",
        "latest_clean_stats",
        "latest_warning",
        "feedback_report",
        "last_audio_sha",
        "api_error",
    ]:
        st.session_state[key] = [] if key in {"transcript", "latency_history"} else None
    st.session_state.mic_nonce += 1
    st.session_state.text_nonce += 1


def _tone_badge(tone: str | None) -> str:
    if tone == "patient_respectful":
        return '<span class="tone-pill tone-patient">Patient &amp; Respectful</span>'
    if tone == "rushed_forceful":
        return '<span class="tone-pill tone-rushed">Rushed / Forceful</span>'
    if tone == "neutral":
        return '<span class="tone-pill tone-neutral">Neutral</span>'
    return ""


def _rating_class(rating: str) -> str:
    if rating == "Strong":
        return "rating-strong"
    if rating == "Needs Focus":
        return "rating-needs"
    return "rating-developing"


def _feedback_to_text(report: dict[str, object]) -> str:
    lines = [
        "MARGARET VOICE SIMULATION — SESSION FEEDBACK",
        f"Session ID: {report['session_id']}",
        f"Turns evaluated: {report['turns_evaluated']} | Final comfort: {report['final_comfort_level']}/10",
        "",
        f"Summary: {report['summary']}",
        "",
    ]
    for title, key in [
        ("COMMUNICATION", "communication"),
        ("CONSENT", "consent"),
        ("DIGNITY", "dignity"),
    ]:
        block = report[key]  # type: ignore[index]
        lines.append(f"{title} ({block['rating']})")
        for b in block.get("bullets", []):
            lines.append(f"  - {b}")
        if block.get("evidence_quote"):
            lines.append(f'  Quote: "{block["evidence_quote"]}"')
        lines.append("")
    lines.append(f"Key Strength: {report['key_strength']}")
    lines.append(f"Next Practice Tip: {report['next_practice_tip']}")
    if report.get("wellbeing_pause_noted"):
        lines.append("")
        lines.append("Note: A wellbeing support pause was triggered during this session.")
    lines.append("")
    lines.append(str(report.get("privacy_notice", "")))
    return "\n".join(lines)


def _render_sidebar(health: dict[str, object] | None) -> tuple[bool, bool]:
    with st.sidebar:
        st.markdown("### 🎛️ Simulation Controls")
        noise_reduction = st.toggle(
            "Background Noise Reduction",
            value=True,
            help="Applies 85 Hz high-pass filter + adaptive spectral gating before STT.",
        )
        trainer_view = st.toggle(
            "Trainer View (Live Signals)",
            value=False,
            help="Shows Margaret's live comfort level, detected tone, and remembered facts.",
        )

        st.divider()
        st.markdown("### 🩺 Backend Status")
        if health:
            st.success("FastAPI Backend: Connected")
            defaults = health.get("defaults", {})
            if isinstance(defaults, dict):
                st.caption(
                    f"STT: `{defaults.get('stt_primary')}` · TTS: `{defaults.get('tts_primary')}`\n\n"
                    f"Margaret voice: `{defaults.get('margaret_voice')}`\n\n"
                    f"Support voice: `{defaults.get('support_voice')}`"
                )
        else:
            st.error("Backend offline. Run:\n`uvicorn app.main:app --port 8000`")

        stats = st.session_state.latest_clean_stats
        if isinstance(stats, dict) and stats.get("applied"):
            st.divider()
            st.markdown("### 🎙️ Last Audio Cleanup")
            st.caption(
                f"Noise floor cut: **{stats.get('noise_floor_reduction_db', 0)} dB**\n\n"
                f"Duration: `{stats.get('original_duration_s', 0)}s → {stats.get('cleaned_duration_s', 0)}s`"
            )

        session = st.session_state.session_data
        if trainer_view and isinstance(session, dict):
            st.divider()
            st.markdown("### 🔍 Trainer View")
            comfort = int(session.get("comfort_level", 3))
            st.progress(comfort / 10.0, text=f"Margaret Comfort: {comfort}/10")
            st.caption(f"Mood: **{session.get('mood_label', '')}**")
            if session.get("last_tone"):
                st.markdown(f"Last tone: {_tone_badge(session.get('last_tone'))}", unsafe_allow_html=True)
                st.caption(str(session.get("last_tone_reason", "")))
            facts = session.get("memory_facts") or []
            st.markdown("**Remembered Facts:**")
            if facts:
                for fact in facts[-6:]:
                    st.caption(f"• {fact}")
            else:
                st.caption("None yet.")
            hist = st.session_state.latency_history or []
            if hist:
                avg_total = int(sum(r["Backend Total (ms)"] for r in hist) / len(hist))
                last_row = hist[-1]
                st.markdown("**Latency Snapshot:**")
                st.caption(
                    f"Last turn: **{last_row['Backend Total (ms)']} ms** "
                    f"(clean `{last_row['Clean (ms)']}ms` · STT `{last_row['STT (ms)']}ms` · "
                    f"LLM `{last_row['Safety+Tone (ms)'] + last_row['Reply LLM (ms)']}ms` · "
                    f"TTS `{last_row['TTS (ms)']}ms`)\n\n"
                    f"Session avg: **{avg_total} ms** ({len(hist)} turns)"
                )

        st.divider()
        st.markdown("### 🔒 Privacy")
        st.caption("In-memory only. No database, no audio files saved, zero real resident or student data.")
        if st.session_state.session_data:
            if st.button("Clear Session & Delete Memory", use_container_width=True):
                _clear_and_reset()
                st.rerun()

    return noise_reduction, trainer_view


def _render_feedback(report: dict[str, object]) -> None:
    st.markdown("## 📝 Session Feedback Summary")
    st.info(str(report["summary"]))

    if report.get("wellbeing_pause_noted"):
        st.warning(
            "A **wellbeing support pause** occurred during this session. "
            "Taking care of yourself always comes first — consider debriefing with your trainer."
        )

    cols = st.columns(3)
    for col, title, key in zip(
        cols,
        ["Communication", "Consent", "Dignity"],
        ["communication", "consent", "dignity"],
    ):
        domain = report[key]  # type: ignore[index]
        rating = str(domain["rating"])
        bullets_html = "".join(
            f"<li>{html.escape(str(b))}</li>" for b in domain.get("bullets", [])
        )
        quote = domain.get("evidence_quote")
        quote_html = (
            f'<div class="quote-box">“{html.escape(str(quote))}”</div>' if quote else ""
        )
        with col:
            st.markdown(
                f"""
                <div class="feedback-card">
                  <h4 style="margin:0 0 8px 0;">{title}</h4>
                  <span class="rating-badge {_rating_class(rating)}">{rating}</span>
                  <ul style="padding-left:18px; margin-bottom:6px;">{bullets_html}</ul>
                  {quote_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br/>", unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.success(f"**Key Strength:** {report['key_strength']}")
    with c2:
        st.info(f"**Next Practice Tip:** {report['next_practice_tip']}")

    st.caption(
        f"Turns evaluated: {report['turns_evaluated']} · "
        f"Final comfort level: {report['final_comfort_level']}/10 · "
        f"{report.get('privacy_notice', '')}"
    )

    b1, b2 = st.columns([1, 1])
    with b1:
        st.download_button(
            "Download Feedback (.txt)",
            data=_feedback_to_text(report),
            file_name=f"margaret_feedback_{report['session_id']}.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with b2:
        if st.button("Start New Practice Session", type="primary", use_container_width=True):
            _clear_and_reset()
            st.rerun()


def main() -> None:
    _init_state()
    health = _check_health()
    noise_reduction, _ = _render_sidebar(health)

    st.markdown(
        '<span class="privacy-pill">DEMO PROTOTYPE · FICTIONAL DATA ONLY · NO REAL STUDENT OR RESIDENT INFO</span>',
        unsafe_allow_html=True,
    )
    st.title("🫖 Speaking with Margaret")
    st.caption(
        "Aged-care voice communication simulator — practice patience, consent, and dignity with "
        "**Margaret**, a fictional 82-year-old resident with mild memory loss."
    )

    if st.session_state.api_error:
        st.error(str(st.session_state.api_error))

    session = st.session_state.session_data
    feedback = st.session_state.feedback_report

    if feedback is not None:
        _render_feedback(feedback)
        return

    if session is None:
        st.markdown(
            """
            <div class="hero-card">
              <h3 style="margin-top:0;">Scenario Brief</h3>
              <p style="margin-bottom:8px;">
                <strong>Margaret</strong> (82, retired florist) lives at the fictional Willowbrook Care Home.
                She has mild memory loss and is <strong>reluctant to take a shower</strong> because she thinks
                she already washed, dislikes the cold tiles, and feels uneasy about privacy.
              </p>
              <ul style="margin-bottom:0;">
                <li>Speak naturally using your microphone (headphones recommended to avoid echo).</li>
                <li>Notice how Margaret reacts differently if rushed vs. given calm choices.</li>
                <li>If you ever feel genuinely distressed, the simulation pauses and connects you to a trainer.</li>
                <li>End anytime for short feedback on <strong>Communication</strong>, <strong>Consent</strong>, and <strong>Dignity</strong>.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        start_disabled = health is None
        if st.button("🎙️ Start Voice Session with Margaret", type="primary", disabled=start_disabled):
            with st.spinner("Waking up Margaret's voice..."):
                _start_session()
            st.rerun()
        return

    mode = str(session.get("mode", "in_character"))
    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Mode",
        "In Character" if mode == "in_character" else "Support Pause",
    )
    m2.metric("Student Turns", int(session.get("turn_count", 0)))
    m3.metric("Session ID", str(session.get("session_id", "")))

    if mode == "support_pause":
        trainer = st.session_state.trainer_contact or {}
        st.markdown(
            f"""
            <div class="support-banner">
              <h4 style="margin:0 0 6px 0;">⚠️ Role-Play Paused — Stepping Out of Character</h4>
              <p style="margin:0 0 6px 0;">
                Your wellbeing comes first. Take a slow breath and step away if you need to.
              </p>
              <p style="margin:0;">
                <strong>Trainer Contact (Fictional Demo):</strong>
                {trainer.get('name', 'Dr. Sarah Collins')} ({trainer.get('role', 'Clinical Trainer')}) ·
                <code>{trainer.get('email', 'trainer@gemini-edu-sim.example')}</code> ·
                {trainer.get('extension', 'Ext. 402')}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        p1, p2 = st.columns(2)
        with p1:
            if st.button("I'm Ready — Resume Simulation", use_container_width=True):
                with st.spinner("Resuming gently..."):
                    _resume_simulation()
                st.rerun()
        with p2:
            if st.button("End Session & View Feedback", type="primary", use_container_width=True):
                with st.spinner("Preparing short feedback..."):
                    _end_and_feedback()
                st.rerun()

    # Latest spoken audio playback (autoplay once per new reply, never on sidebar toggles)
    audio_b64 = st.session_state.latest_audio_b64
    if audio_b64:
        audio_bytes = base64.b64decode(audio_b64)
        should_autoplay = (
            st.session_state.last_played_audio_key != st.session_state.latest_audio_key
        )
        st.session_state.last_played_audio_key = st.session_state.latest_audio_key
        st.audio(
            audio_bytes,
            format=st.session_state.latest_audio_mime,
            autoplay=should_autoplay,
        )
        meta = st.session_state.latest_meta or {}
        if meta.get("tts_voice"):
            role_label = "Support Voice" if mode == "support_pause" else "Margaret Voice"
            st.caption(
                f"🔊 {role_label}: `{meta.get('tts_provider')}` / `{meta.get('tts_voice')}`"
                + (f" · STT: `{meta.get('stt_provider')}`" if meta.get("stt_provider") else "")
                + (f" · LLM: `{meta.get('llm_provider')}`" if meta.get("llm_provider") else "")
                + (f" · {meta.get('latency_ms')} ms" if meta.get("latency_ms") else "")
            )

    if st.session_state.latest_warning:
        st.warning(str(st.session_state.latest_warning))

    history = st.session_state.latency_history or []
    if history:
        latest = history[-1]
        with st.expander("⏱️ Latency & Testing Numbers (Stage-by-Stage Breakdown)", expanded=False):
            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric("Noise Clean", f"{latest['Clean (ms)']} ms")
            c2.metric("STT", f"{latest['STT (ms)']} ms")
            c3.metric("Safety+Tone", f"{latest['Safety+Tone (ms)']} ms")
            c4.metric("Reply LLM", f"{latest['Reply LLM (ms)']} ms")
            c5.metric("TTS", f"{latest['TTS (ms)']} ms")
            c6.metric("Total", f"{latest['Backend Total (ms)'] / 1000:.2f} s")

            totals = [r["Backend Total (ms)"] for r in history]
            avg_ms = int(sum(totals) / len(totals))
            st.caption(
                f"Client roundtrip (last): **{latest['Roundtrip (ms)']} ms** · "
                f"Avg backend: **{avg_ms} ms** · Min: **{min(totals)} ms** · Max: **{max(totals)} ms** · "
                f"Last noise cut: **{latest['Noise Cut (dB)']:.1f} dB**"
            )
            st.dataframe(history, use_container_width=True, hide_index=True)

    st.markdown("### Conversation")
    for entry in st.session_state.transcript:
        speaker = entry.get("speaker", "margaret")
        text = html.escape(str(entry.get("text", "")))
        if speaker == "student":
            badge = _tone_badge(entry.get("tone_label"))
            st.markdown(
                f'<div class="msg-card msg-student">'
                f'<div class="speaker-label">You (Student) {badge}</div>'
                f"{text}</div>",
                unsafe_allow_html=True,
            )
        elif speaker == "support":
            st.markdown(
                f'<div class="msg-card msg-support">'
                f'<div class="speaker-label">Simulation Support (Out of Character)</div>'
                f"{text}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="msg-card msg-margaret">'
                f'<div class="speaker-label">Margaret (82 · Resident)</div>'
                f"{text}</div>",
                unsafe_allow_html=True,
            )

    st.divider()
    st.markdown("### 🎤 Your Turn (Speak)")
    recorded = st.audio_input(
        "Click the microphone to speak, then click stop to send",
        key=f"mic_{st.session_state.mic_nonce}",
    )
    if recorded is not None:
        raw_audio = recorded.getvalue()
        digest = hashlib.sha256(raw_audio).hexdigest()
        if digest != st.session_state.last_audio_sha:
            st.session_state.last_audio_sha = digest
            with st.spinner("Cleaning noise, transcribing, and listening..."):
                _send_audio_turn(
                    audio_bytes=raw_audio,
                    filename=recorded.name or "recording.wav",
                    noise_reduction=noise_reduction,
                )
            st.rerun()

    with st.expander("Accessibility / Quiet Room Fallback: Type your turn instead"):
        with st.form(key=f"text_form_{st.session_state.text_nonce}", clear_on_submit=True):
            typed = st.text_input(
                "Type what you would say to Margaret",
                placeholder="e.g., Hello Margaret, my name is Sahil. Would it be okay if we chatted for a minute?",
            )
            submitted = st.form_submit_button("Send Message")
            if submitted and typed.strip():
                with st.spinner("Responding..."):
                    _send_text_turn(typed)
                st.rerun()

    st.markdown("<br/>", unsafe_allow_html=True)
    end_col, reset_col = st.columns([2, 1])
    with end_col:
        if st.button("End Session & Get Feedback", type="primary", use_container_width=True):
            with st.spinner("Reviewing Communication, Consent & Dignity..."):
                _end_and_feedback()
            st.rerun()
    with reset_col:
        if st.button("New Session", use_container_width=True):
            _clear_and_reset()
            st.rerun()


if __name__ == "__main__":
    main()
