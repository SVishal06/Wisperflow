"""External API wrappers.

STT: Wispr Flow REST API only. Docs: https://api-docs.wisprflow.ai/rest_api_transcribe.md
LLM (symptom extraction) and TTS (spoken reply) use Google Gemini; added in steps 5 and 7.
"""
from __future__ import annotations

import base64
import os
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

HTTP_TIMEOUT = httpx.Timeout(60.0, connect=10.0)


class ProviderError(Exception):
    """An external API call failed. Message is for logs, not for patients."""


@dataclass
class Transcript:
    text: str
    language: str | None  # language Wispr Flow detected
    raw: dict = field(default_factory=dict, repr=False)


def _require_key(var: str) -> str:
    key = os.getenv(var, "").strip()
    if not key:
        raise ProviderError(f"{var} is not set. Add it to .env (see .env.example).")
    return key


class WisprSTT:
    """POST base64 16 kHz PCM16 wav as JSON; response has `text` and `detected_language`."""

    URL = "https://platform-api.wisprflow.ai/api/v1/dash/api"
    MAX_BYTES = 25 * 1024 * 1024  # documented limit: 25 MB / 6 minutes

    def __init__(self, api_key: str | None = None, client: httpx.Client | None = None):
        self.api_key = api_key or _require_key("WISPR_API_KEY")
        self.client = client or httpx.Client(timeout=HTTP_TIMEOUT)

    def transcribe(self, wav_path: str | Path, language: str,
                   hints: list[str] | None = None) -> Transcript:
        """language: ISO 639-1 code of the patient's language, e.g. 'ta' or 'hi'."""
        audio = Path(wav_path).read_bytes()
        if len(audio) > self.MAX_BYTES:
            raise ProviderError("audio exceeds Wispr Flow 25 MB limit")
        # Patients mix English words into Tamil/Hindi ("BP tablet"), so allow both
        # rather than forcing a single language.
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
            raw=data,
        )


def transcribe(wav_path: str | Path, language: str, hints: list[str] | None = None) -> Transcript:
    return WisprSTT().transcribe(wav_path, language, hints)
