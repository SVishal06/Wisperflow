# Suno

A voice-first daily check-in for heart-failure patients discharged from government
hospitals in India, built for the Wispr Flow x Scaler "India Runs on Voice" hackathon
(Healthcare track).

**Speech-to-text powered by Google Gemini.**

> Prototype, not a medical device. Suno is an early-warning aid for health workers and
> does not diagnose anything.
>
> Risk and voice-drift thresholds are **prototype thresholds, not clinically validated**.
> See [docs/SPEC.md](docs/SPEC.md).

_Full README (architecture, setup, demo walkthrough, limitations) is written in build step 12._

## Quick setup (so far)

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env      # then fill in GEMINI_API_KEY
.venv\Scripts\python -m pytest -q
```

Run with Docker: `docker compose up`, then open http://localhost:8000

ffmpeg: used from `FFMPEG_PATH`, else from PATH, else the binary bundled with `imageio-ffmpeg`.

## External services

| Service | Used for | Key |
|---|---|---|
| Google Gemini | Speech-to-text (verbatim Tamil, Hindi, code-mixed; no translation), symptom extraction (JSON), spoken reply (TTS). Models: `gemini-3.5-flash`, falling back to flash-lite / 2.5-flash / 2.5-pro on overload or 20 s timeout (override with `GEMINI_MODELS`) | `GEMINI_API_KEY` |

Each upload is kept as the original, converted once to 16 kHz mono wav, and that wav
goes to both Gemini (transcript) and parselmouth (voice features).

Try speech-to-text on a saved file:

```bash
.venv\Scripts\python scripts\try_stt.py samples/tamil_chat.m4a.mp3 --lang ta
```
