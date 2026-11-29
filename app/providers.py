"""External API wrappers behind small, swappable interfaces.

STT (this file, step 4):
  - Wispr Flow REST API (primary)  https://api-docs.wisprflow.ai/rest_api_transcribe.md
  - Sarvam AI REST API (fallback)  https://docs.sarvam.ai/api-reference-docs/speech-to-text/transcribe
  Selected with STT_PROVIDER=wispr|sarvam in .env.

LLM and TTS wrappers are added in steps 5 and 7.
"""
from __future__ import annotations

import base64
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import httpx
from dotenv import load_dotenv

load_dotenv()

HTTP_TIMEOUT = httpx.Timeout(60.0, connect=10.0)


class ProviderError(Exception):
    """An external API call failed. Message is for logs, not for patients."""


@dataclass
class Transcript:
    text: str
    language: str | None  # language the provider detected, if it reports one
    provider: str
    raw: dict = field(default_factory=dict, repr=False)


class STTProvider(Protocol):
    name: str

    def transcribe(self, wav_path: str | Path, language: str,
                   hints: list[str] | None = None) -> Transcript:
        """language: ISO 639-1 code of the patient's language, e.g. 'ta' or 'hi'."""
        ...


def _require_key(var: str) -> str:
    key = os.getenv(var, "").strip()
    if not key:
        raise ProviderError(f"{var} is not set. Add it to .env (see .env.example).")
    return key


# --------------------------------------------------------------------------- Wispr Flow
class WisprSTT:
    """POST base64 16 kHz PCM16 wav as JSON; response has `text` and `detected_language`."""

    name = "wispr"
    URL = "https://platform-api.wisprflow.ai/api/v1/dash/api"
    MAX_BYTES = 25 * 1024 * 1024  # documented limit: 25 MB / 6 minutes

    def __init__(self, api_key: str | None = None, client: httpx.Client | None = None):
        self.api_key = api_key or _require_key("WISPR_API_KEY")
        self.client = client or httpx.Client(timeout=HTTP_TIMEOUT)

    def transcribe(self, wav_path, language, hints=None) -> Transcript:
        audio = Path(wav_path).read_bytes()
        if len(audio) > self.MAX_BYTES:
            raise ProviderError("audio exceeds Wispr Flow 25 MB limit")
        # Patients speak their language mixed with English ("BP tablet", "doctor"),
        # so allow both rather than forcing a single language.
        languages = [language] if language == "en" else [language, "en"]
        body = {
            "audio": base64.b64encode(audio).decode("ascii"),
            "language": languages,
            "context": {
                "app": {"type": "other"},
                "dictionary_context": hints or [],
            },
        }
        try:
            resp = self.client.post(
                self.URL, json=body, headers={"Authorization": f"Bearer {self.api_key}"}
            )
        except httpx.HTTPError as exc:
            raise ProviderError(f"Wispr Flow request failed: {exc}") from exc
        if resp.status_code != 200:
            raise ProviderError(f"Wispr Flow HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        return Transcript(
            text=(data.get("text") or "").strip(),
            language=data.get("detected_language"),
            provider=self.name,
            raw=data,
        )


# --------------------------------------------------------------------------- Sarvam AI
class SarvamSTT:
    """POST multipart file; header api-subscription-key; response has `transcript`."""

    name = "sarvam"
    URL = "https://api.sarvam.ai/speech-to-text"
    LANG_CODES = {"ta": "ta-IN", "hi": "hi-IN", "en": "en-IN"}

    def __init__(self, api_key: str | None = None, client: httpx.Client | None = None,
                 model: str = "saaras:v4"):
        self.api_key = api_key or _require_key("SARVAM_API_KEY")
        self.client = client or httpx.Client(timeout=HTTP_TIMEOUT)
        self.model = model

    def transcribe(self, wav_path, language, hints=None) -> Transcript:
        wav_path = Path(wav_path)
        form = {
            "model": self.model,
            "mode": "transcribe",
            "language_code": self.LANG_CODES.get(language, "unknown"),
        }
        try:
            with wav_path.open("rb") as f:
                resp = self.client.post(
                    self.URL,
                    data=form,
                    files={"file": (wav_path.name, f, "audio/wav")},
                    headers={"api-subscription-key": self.api_key},
                )
        except httpx.HTTPError as exc:
            raise ProviderError(f"Sarvam request failed: {exc}") from exc
        if resp.status_code != 200:
            raise ProviderError(f"Sarvam HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        return Transcript(
            text=(data.get("transcript") or "").strip(),
            language=data.get("language_code"),
            provider=self.name,
            raw=data,
        )


STT_PROVIDERS = {"wispr": WisprSTT, "sarvam": SarvamSTT}


def get_stt(name: str | None = None) -> STTProvider:
    name = (name or os.getenv("STT_PROVIDER", "wispr")).strip().lower()
    if name not in STT_PROVIDERS:
        raise ProviderError(f"Unknown STT_PROVIDER '{name}'. Use one of {list(STT_PROVIDERS)}.")
    return STT_PROVIDERS[name]()


def transcribe_with_fallback(wav_path, language, hints=None) -> Transcript:
    """Try the configured provider; if it fails and a Sarvam key exists, fall back to Sarvam."""
    primary = get_stt()
    try:
        return primary.transcribe(wav_path, language, hints)
    except ProviderError:
        if primary.name == "sarvam" or not os.getenv("SARVAM_API_KEY", "").strip():
            raise
        return SarvamSTT().transcribe(wav_path, language, hints)
