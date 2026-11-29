"""External API wrappers.

STT: Google Gemini (audio in, verbatim transcript out). REST docs:
https://ai.google.dev/api/generate-content and https://ai.google.dev/gemini-api/docs/audio
LLM (symptom extraction) and TTS (spoken reply) also use Gemini; added in steps 5 and 7.

The STT interface is `transcribe(wav_path, language, hints) -> Transcript`; callers
should use that and not depend on the concrete provider class.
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
    language: str | None  # language detected by the provider; None if it does not report one
    raw: dict = field(default_factory=dict, repr=False)


def _require_key(var: str) -> str:
    key = os.getenv(var, "").strip()
    if not key:
        raise ProviderError(f"{var} is not set. Add it to .env (see .env.example).")
    return key


LANGUAGE_NAMES = {"ta": "Tamil", "hi": "Hindi", "en": "English"}

STT_PROMPT = """\
Transcribe this audio recording verbatim.

- The speaker is a patient speaking mainly {language}, often mixing in English words \
(for example "BP tablet", "sugar", "breathing problem").
- Write exactly what is said, in the language it is said in. Do NOT translate anything.
- Write {language} in its native script. Write English words in English (Latin script), \
as spoken.
- Keep filler words, repetitions and false starts. Do not correct grammar, summarise, \
or add anything that was not said.
- Output only the transcript as plain text: no title, no quotes, no speaker labels, \
no timestamps, no notes, no markdown.
- If there is no intelligible speech, output nothing.{hints}"""


class GeminiSTT:
    """POST the wav inline (base64) to generateContent with a verbatim-transcription prompt."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
    DEFAULT_MODEL = "gemini-3.5-flash"
    MAX_BYTES = 20 * 1024 * 1024  # documented limit for inline data (whole request)

    def __init__(self, api_key: str | None = None, model: str | None = None,
                 client: httpx.Client | None = None):
        self.api_key = api_key or _require_key("GEMINI_API_KEY")
        self.model = model or os.getenv("GEMINI_STT_MODEL", "").strip() or self.DEFAULT_MODEL
        self.client = client or httpx.Client(timeout=HTTP_TIMEOUT)

    def transcribe(self, wav_path: str | Path, language: str,
                   hints: list[str] | None = None) -> Transcript:
        """language: ISO 639-1 code of the patient's language, e.g. 'ta' or 'hi'."""
        audio = Path(wav_path).read_bytes()
        # base64 grows data by 4/3; the limit applies to the encoded request.
        if len(audio) * 4 // 3 > self.MAX_BYTES:
            raise ProviderError("audio exceeds Gemini 20 MB inline request limit")
        hint_text = ""
        if hints:
            hint_text = ("\n- Words that may appear (spell them like this if you hear them): "
                         + ", ".join(hints))
        prompt = STT_PROMPT.format(language=LANGUAGE_NAMES.get(language, language),
                                   hints=hint_text)
        body = {
            "contents": [{
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "audio/wav",
                                     "data": base64.b64encode(audio).decode("ascii")}},
                ],
            }],
            "generationConfig": {"temperature": 0, "responseMimeType": "text/plain"},
        }
        url = f"{self.BASE_URL}/{self.model}:generateContent"
        try:
            resp = self.client.post(url, json=body, headers={"x-goog-api-key": self.api_key})
        except httpx.HTTPError as exc:
            raise ProviderError(f"Gemini request failed: {exc}") from exc
        if resp.status_code != 200:
            raise ProviderError(f"Gemini HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates")
            raise ProviderError(f"Gemini returned no transcript: {reason}")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        # Skip any "thought" parts some models return; keep only the answer text.
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return Transcript(text=text.strip(), language=None, raw=data)


def transcribe(wav_path: str | Path, language: str, hints: list[str] | None = None) -> Transcript:
    return GeminiSTT().transcribe(wav_path, language, hints)
