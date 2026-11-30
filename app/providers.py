"""External API wrappers. Everything uses Google Gemini over REST:
https://ai.google.dev/api/generate-content and https://ai.google.dev/gemini-api/docs/audio

- STT: `transcribe(wav_path, language, hints) -> Transcript` (verbatim, no translation)
- Symptom extraction (docs/SPEC.md step 5): `extract_symptoms(transcript, language) -> Symptoms`
- Reply translation: `translate_reply(text_en, language) -> str`

Callers use these functions and not the concrete client classes.
"""
from __future__ import annotations

import base64
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, ValidationError

load_dotenv()
log = logging.getLogger(__name__)

# Per attempt: an overloaded model is skipped quickly instead of stalling the check-in.
HTTP_TIMEOUT = httpx.Timeout(20.0, connect=10.0)
# Fallback chain, tried in order (override with GEMINI_MODELS=comma,list in .env).
DEFAULT_MODELS = ("gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash",
                  "gemini-2.5-pro")
# Overloaded / temporarily unavailable: try the next model. Other errors (bad key,
# bad request) would fail the same way on every model, so they are raised at once.
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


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


def language_name(code: str) -> str:
    return LANGUAGE_NAMES.get(code, code)


def configured_models() -> list[str]:
    env = [m.strip() for m in os.getenv("GEMINI_MODELS", "").split(",") if m.strip()]
    return env or list(DEFAULT_MODELS)


class GeminiClient:
    """Minimal generateContent client: send parts, get the answer text back.

    Tries each model in `models` in turn; moves on after a timeout, network error
    or retryable HTTP status (see RETRYABLE_STATUS).
    """

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, api_key: str | None = None, model: str | None = None,
                 client: httpx.Client | None = None, models: list[str] | None = None):
        self.api_key = api_key or _require_key("GEMINI_API_KEY")
        self.models = [model] if model else list(models or configured_models())
        self.client = client or httpx.Client(timeout=HTTP_TIMEOUT)
        self.used_model: str | None = None  # model that produced the last answer

    def generate(self, parts: list[dict], generation_config: dict) -> tuple[str, dict]:
        body = {"contents": [{"role": "user", "parts": parts}],
                "generationConfig": generation_config}
        failures = []
        for model in self.models:
            url = f"{self.BASE_URL}/{model}:generateContent"
            try:
                resp = self.client.post(url, json=body,
                                        headers={"x-goog-api-key": self.api_key})
            except httpx.HTTPError as exc:
                failures.append(f"{model}: {exc or type(exc).__name__}")
                log.warning("Gemini %s failed (%s), trying next model", model, exc)
                continue
            if resp.status_code in RETRYABLE_STATUS:
                failures.append(f"{model}: HTTP {resp.status_code}")
                log.warning("Gemini %s HTTP %s, trying next model", model, resp.status_code)
                continue
            if resp.status_code != 200:
                raise ProviderError(f"Gemini {model} HTTP {resp.status_code}: {resp.text[:300]}")
            self.used_model = model
            return self._answer(resp.json())
        raise ProviderError("Gemini request failed on every model: " + "; ".join(failures))

    @staticmethod
    def _answer(data: dict) -> tuple[str, dict]:
        candidates = data.get("candidates") or []
        if not candidates:
            reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates")
            raise ProviderError(f"Gemini returned no output: {reason}")
        out_parts = (candidates[0].get("content") or {}).get("parts") or []
        # Skip any "thought" parts some models return; keep only the answer text.
        text = "".join(p.get("text", "") for p in out_parts if not p.get("thought"))
        return text.strip(), data


# ---------------------------------------------------------------------------
# Speech-to-text
# ---------------------------------------------------------------------------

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


class GeminiSTT(GeminiClient):
    """POST the wav inline (base64) to generateContent with a verbatim-transcription prompt."""

    MAX_BYTES = 20 * 1024 * 1024  # documented limit for inline data (whole request)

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
        prompt = STT_PROMPT.format(language=language_name(language), hints=hint_text)
        parts = [
            {"text": prompt},
            {"inline_data": {"mime_type": "audio/wav",
                             "data": base64.b64encode(audio).decode("ascii")}},
        ]
        text, data = self.generate(parts, {"temperature": 0, "responseMimeType": "text/plain"})
        return Transcript(text=text, language=None, raw=data)


def transcribe(wav_path: str | Path, language: str, hints: list[str] | None = None) -> Transcript:
    return GeminiSTT().transcribe(wav_path, language, hints)


# ---------------------------------------------------------------------------
# Symptom extraction (docs/SPEC.md step 5)
# ---------------------------------------------------------------------------

class Symptoms(BaseModel):
    """Strict: every field required, exact types, no extra keys."""
    model_config = ConfigDict(strict=True, extra="forbid")

    breathless_lying_flat: bool
    night_breathlessness: bool
    ankle_swelling: bool
    breathless_on_exertion: bool
    breathless_at_rest: bool
    chest_pain: bool
    low_urine: bool
    fatigue: bool
    summary_en: str
    summary_native: str


SYMPTOM_FIELDS = {
    "breathless_lying_flat": "breathless when lying flat, or needs extra pillows to sleep",
    "night_breathlessness": "wakes up at night short of breath",
    "ankle_swelling": "swelling of the ankles, feet or legs",
    "breathless_on_exertion": "breathless when walking, climbing stairs or working",
    "breathless_at_rest": "breathless while sitting or resting",
    "chest_pain": "chest pain, pressure or tightness",
    "low_urine": "passing less urine than usual",
    "fatigue": "unusually tired or weak",
}

SYMPTOM_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        **{name: {"type": "BOOLEAN"} for name in SYMPTOM_FIELDS},
        "summary_en": {"type": "STRING"},
        "summary_native": {"type": "STRING"},
    },
    "required": [*SYMPTOM_FIELDS, "summary_en", "summary_native"],
    "propertyOrdering": [*SYMPTOM_FIELDS, "summary_en", "summary_native"],
}

SYMPTOM_PROMPT = """\
You read the transcript of a heart-failure patient's daily voice check-in. The patient \
speaks {language}, possibly mixed with English.

For each symptom below, set it to true ONLY if the patient actually said they have it \
today or recently. Never infer, guess or assume. If the patient did not mention it, \
said they do not have it, or it is unclear, set it to false.

Symptoms:
{fields}

Also write:
- summary_en: one or two short sentences in English of what the patient said.
- summary_native: the same summary in {language}, in its native script.

Return only a JSON object with exactly these keys: {keys}.

Transcript:
\"\"\"{transcript}\"\"\""""


class GeminiSymptoms(GeminiClient):
    def extract(self, transcript: str, language: str) -> Symptoms:
        name = language_name(language)
        prompt = SYMPTOM_PROMPT.format(
            language=name,
            fields="\n".join(f"- {k}: {v}" for k, v in SYMPTOM_FIELDS.items()),
            keys=", ".join(Symptoms.model_fields),
            transcript=transcript,
        )
        config = {"temperature": 0, "responseMimeType": "application/json",
                  "responseSchema": SYMPTOM_SCHEMA}
        last_error = ""
        for _attempt in range(2):  # one retry on parse/validation failure
            text, _ = self.generate([{"text": prompt}], config)
            try:
                return Symptoms.model_validate_json(text)
            except (ValidationError, json.JSONDecodeError, ValueError) as exc:
                last_error = str(exc).splitlines()[0]
        raise ProviderError(f"symptom JSON invalid after retry: {last_error}")


def extract_symptoms(transcript: str, language: str) -> Symptoms:
    return GeminiSymptoms().extract(transcript, language)


# ---------------------------------------------------------------------------
# Reply translation
# ---------------------------------------------------------------------------

TRANSLATE_PROMPT = """\
Translate this short message for a patient into {language}.
- Use simple, everyday spoken {language} in its native script, polite and warm.
- Keep the meaning exactly; do not add or remove anything. Keep numbers as digits \
(for example the phone number 108).
- Output only the translation as plain text.

Message: {text}"""


class GeminiTranslate(GeminiClient):
    def translate(self, text: str, language: str) -> str:
        prompt = TRANSLATE_PROMPT.format(language=language_name(language), text=text)
        out, _ = self.generate([{"text": prompt}],
                               {"temperature": 0, "responseMimeType": "text/plain"})
        if not out:
            raise ProviderError("Gemini returned an empty translation")
        return out


def translate_reply(text_en: str, language: str) -> str:
    """English patients get the English text back without an API call."""
    if language == "en":
        return text_en
    return GeminiTranslate().translate(text_en, language)
