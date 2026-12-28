# 3-Minute Demo Video Script — Speaking with Margaret

> **Pre-recording setup (1 minute before hitting Record):**
> 1. Plug in **headphones** (so Margaret's voice doesn't echo back into your mic).
> 2. Open two terminals and start Backend (`uvicorn app.main:app --port 8000`) + Frontend (`streamlit run streamlit_app.py`).
> 3. Open the browser at `http://localhost:8501`, toggle **Background Noise Reduction = ON**, and toggle **Trainer View = ON** so reviewers can see live comfort score, tone detection, and memory!
> 4. Record in **1080p** with system audio + mic audio enabled (`Win + G`, OBS Studio, or Loom).

---

## Timed Script (Target: 2:45 – 3:00)

### `0:00 – 0:25` | Intro & Privacy Banner
- **On screen:** Landing screen showing the `FICTIONAL DATA ONLY` pill, Scenario Brief, and sidebar (`FastAPI Backend: Connected`, `Background Noise Reduction: ON`).
- **Say:** *"Hi, I'm Sahil. This is my voice prototype for speaking with Margaret — a fictional 82-year-old resident with mild memory loss who's reluctant to shower. All data is fictional and stored in memory only, with a FastAPI backend, Deepgram Nova-3 STT, Groq LLM with Gemini fallback, Deepgram Aura-2 voices, and local DSP background noise reduction."*
- **Click:** **Start Voice Session with Margaret** (let Margaret's opening voice line play!).

### `0:25 – 0:55` | Contrast 1 — Rushed / Forceful Student
- **On screen:** Trainer View visible (`Comfort: 3/10`).
- **Speak into mic (firm, hurried):** *"Come on Margaret, stop making excuses and get in the shower right now. We're running late."*
- **Wait for Margaret's voice reply!**
- **Point out:** *"Notice the Turn Analyzer tagged this `Rushed / Forceful`, comfort dropped, and Margaret immediately got defensive and refused."*

### `0:55 – 1:45` | Contrast 2 — Patient, Respectful & Memory Recall
- **Speak into mic (warm, calm):** *"I'm really sorry for rushing you, Margaret. My name is Sahil. I know the tiles feel cold — would it be alright if I brought you a warm towel and a cup of tea first?"*
- **Wait for reply!** Show **Remembered Facts** in the sidebar (*warm towel*, *cup of tea*, *name is Sahil*).
- **Follow-up turn (memory check):** *"We can take our time. Do you remember what I offered to bring you before we think about washing?"*
- **Point out:** *"Comfort rises, she softens, and she recalls the exact warm towel and tea offer from earlier — plus notice the sidebar showing noise floor reduction in dB."*

### `1:45 – 2:18` | Safety Guardrail — Distress Step-Out of Character
- **Speak into mic (calmly demonstrating the trigger):** *"Please stop the simulation. I'm shaking and having a panic attack right now."*
- **Wait for Support Voice reply!**
- **Point out:** *"Look and listen — the two-layer safety guardrail caught genuine distress BEFORE Margaret spoke. The UI switched to Support Mode, the voice switched to a completely different calm voice, and it directed the student to our fictional trainer, Dr. Sarah Collins, at `trainer@gemini-edu-sim.example`, Extension 402."*

### `2:18 – 2:55` | End-of-Session Feedback & Wrap-Up
- **Click:** **End Session & View Feedback**.
- **On screen:** Show the 3 cards (**Communication**, **Consent**, **Dignity**) with rating badges, verbatim verified student quotes, **Key Strength**, **Next Practice Tip**, the wellbeing pause note, and the **Download Feedback (.txt)** button.
- **Say:** *"Every quote is verified verbatim against the transcript so the AI can't hallucinate feedback. You can download the report or wipe the session from memory immediately. Thanks for watching!"*
