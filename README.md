# Suno

A voice-first daily check-in for heart-failure patients discharged from government
hospitals in India, built for the Wispr Flow x Scaler "India Runs on Voice" hackathon
(Healthcare track).

**Speech-to-text powered by Wispr Flow.**

> Prototype, not a medical device. Suno is an early-warning aid for health workers and
> does not diagnose anything.

_Full README (architecture, setup, demo walkthrough, limitations) is written in build step 12._

## Quick setup (so far)

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env      # then fill in WISPR_API_KEY (and SARVAM_API_KEY for fallback/TTS)
.venv\Scripts\python -m pytest -q
```

ffmpeg: used from `FFMPEG_PATH`, else from PATH, else the binary bundled with `imageio-ffmpeg`.

## Speech-to-text providers

| `STT_PROVIDER` | Role | Notes |
|---|---|---|
| `wispr` (default) | Primary | Wispr Flow REST API, base64 16 kHz PCM16 wav |
| `sarvam` | Fallback | Sarvam AI `saaras:v4`; used automatically if Wispr fails and `SARVAM_API_KEY` is set |

The same uploaded recording is kept as the original, converted once to 16 kHz mono wav,
and that wav goes to both the STT provider and parselmouth for voice features.

Try it on a saved file:

```bash
.venv\Scripts\python scripts\try_stt.py samples\tamil_chat.m4a --lang ta
```
