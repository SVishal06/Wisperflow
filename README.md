# Suno

A voice-first daily check-in for heart-failure patients after they are discharged from government hospitals in India. The patient speaks to it in Tamil, Hindi or a code-mixed mix with English. Suno listens to **what** they say and **how** they sound, and flags early warning signs to a health worker before the patient ends up back in hospital.

Built solo for the Wispr Flow x Scaler "India Runs on Voice" hackathon (Healthcare track).

> **Prototype, not a medical device.** Suno is an early-warning aid for health workers and does not diagnose anything. Risk rules and voice-drift thresholds are prototype values, **not clinically validated**. See [docs/SPEC.md](docs/SPEC.md).

<!-- Screenshots: patient check-in page and health-worker dashboard -->

## The problem

Heart-failure patients often get readmitted because fluid builds up slowly after discharge. The early signs are easy to miss: needing extra pillows at night, swollen ankles, getting breathless more easily. Follow-up calls depend on a health worker's time, and many patients are more comfortable speaking than typing, in their own language.

## How a check-in works

Each day the patient records two short clips:
- a **chat clip**, where they say in their own words how they feel, and
- an **anchor clip**, where they say the same fixed phrase every day, so their voice can be compared fairly from day to day.

```mermaid
flowchart LR
    A[Chat clip] --> C[Convert to<br/>16 kHz mono wav]
    B[Anchor clip] --> C
    C --> T[Gemini: verbatim transcript<br/>Tamil / Hindi / code-mixed]
    T --> S[Gemini: symptom extraction<br/>strict JSON, Pydantic-validated]
    C --> V[Parselmouth: voice features<br/>jitter, shimmer, HNR, pitch]
    V --> D[Compare to the patient's<br/>own baseline: robust z-scores]
    S --> R[Rule-based risk level]
    D --> R
    R --> P[Reply to the patient<br/>in their language]
    R --> H[Health-worker dashboard]
```

**1. What they say.** Gemini transcribes the chat clip word for word, with no translation. A second Gemini call turns the transcript into a fixed set of yes/no symptoms (breathless lying flat, night breathlessness, ankle swelling, chest pain and so on). The output is validated with Pydantic and retried once if it fails. The prompt only marks a symptom when the patient actually said it.

**2. How they sound.** Fluid around the lungs and heart can change the voice. Parselmouth (Praat) measures jitter, shimmer, harmonics-to-noise ratio and pitch on the anchor clip, after trimming silence.

**3. Compared to themselves, not to others.** A patient's first 5 valid anchor recordings form their personal "dry" baseline after discharge. Later recordings are scored with **robust z-scores** (median and MAD, with a minimum spread for each feature so tiny baselines don't produce huge scores). Voice **drift** means at least 2 of jitter, shimmer and HNR have moved beyond 2 z in the "worse" direction.

**4. Risk level, explained.** Risk comes from transparent rules, not from a black box:

| Level | When |
|---|---|
| EMERGENCY | Chest pain or breathlessness at rest, whatever the voice shows |
| RED | Voice drift **and** a congestion symptom |
| AMBER | Voice drift alone, a congestion symptom alone, or fatigue with drift |
| GREEN | Everything else |

Voice drift on its own can raise the level to AMBER at most. Every result comes with plain-language reasons, for example *"Voice: HNR lower than baseline (z = -2.6)"*, so the health worker can see why it was flagged.

**5. Reply.** The patient hears a short spoken reply in their own language, from "take your tablets" up to "please call 108 now".

## Design decisions

- **Explainable rules over a trained classifier.** There is no labelled heart-failure voice data to train on, and a health worker has to trust the flag. Clear rules plus visible reasons were more honest than a model with no ground truth.
- **A personal baseline, not population norms.** Voices differ a lot between people. Comparing each patient with their own early recordings removes most of that difference.
- **Robust statistics.** Median and MAD, with per-feature minimum spreads, keep one odd recording from distorting the baseline.
- **Model fallback.** Gemini calls fall back across models when one is overloaded or takes longer than 20 seconds, so a check-in doesn't fail because of one busy model.
- **Fail cheap, fail early.** Audio problems (too short, too little voiced speech) are caught before any paid API call, and the patient is simply asked to repeat.

## Tech

**Backend:** Python · FastAPI · SQLite · Pydantic
**AI and audio:** Google Gemini (speech-to-text, symptom extraction, translation and speech) · Parselmouth/Praat · ffmpeg
**Frontend:** HTML/JS patient check-in page and health-worker dashboard
**Quality:** pytest suite covering audio, baseline, risk, providers, database and API · Docker

## API

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/patients` | Register a patient (name, language, anchor phrase) |
| POST | `/api/checkin` | Upload chat and anchor audio, get transcript, symptoms, voice features, z-scores, drift, risk, reasons and reply |
| GET | `/api/patients` | List patients |
| GET | `/api/patients/{id}/history` | A patient's check-in history |

Pages: `/` (patient check-in) and `/dashboard` (health worker).

## Run it

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env      # then add your GEMINI_API_KEY
.venv\Scripts\python -m pytest -q
uvicorn app.main:app
```

Or with Docker: `docker compose up`, then open http://localhost:8000.

ffmpeg is taken from `FFMPEG_PATH`, then from PATH, then from the binary bundled with `imageio-ffmpeg`.

Try speech-to-text on a sample file:

```bash
.venv\Scripts\python scripts\try_stt.py samples/tamil_chat.m4a.mp3 --lang ta
```

## Limitations

- The thresholds and risk rules are prototype values and have not been clinically validated.
- Voice features change with microphone, background noise and illness unrelated to the heart. A real rollout would need controlled recording conditions and a clinical study.
- Speech recognition and extraction depend on a cloud API, so a check-in needs a network connection.
- Patient data is stored in local SQLite. A real deployment would need proper consent, encryption and access control.

---

Built by **S Vishal** · [GitHub](https://github.com/SVishal06) · [LinkedIn](https://linkedin.com/in/vishal-s-272b86330) · [Portfolio](https://svishal06.github.io)
