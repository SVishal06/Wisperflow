"""Offline tests: check the exact request shape each STT provider sends (per their docs)."""
import base64
import json

import httpx
import pytest

from app import providers
from app.providers import ProviderError, SarvamSTT, WisprSTT


@pytest.fixture
def wav(tmp_path):
    p = tmp_path / "a.wav"
    p.write_bytes(b"RIFF....WAVEfmt fake-pcm")
    return p


def client_returning(status, payload, seen):
    def handler(request):
        seen["request"] = request
        return httpx.Response(status, json=payload)
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_wispr_request_and_response(wav):
    seen = {}
    c = client_returning(200, {"id": "x", "text": " vanakkam ", "detected_language": "ta"}, seen)
    t = WisprSTT(api_key="k", client=c).transcribe(wav, "ta", hints=["Lasix"])

    req = seen["request"]
    assert str(req.url) == "https://platform-api.wisprflow.ai/api/v1/dash/api"
    assert req.headers["authorization"] == "Bearer k"
    body = json.loads(req.content)
    assert base64.b64decode(body["audio"]) == wav.read_bytes()
    assert body["language"] == ["ta", "en"]
    assert body["context"]["dictionary_context"] == ["Lasix"]
    assert (t.text, t.language, t.provider) == ("vanakkam", "ta", "wispr")


def test_wispr_http_error(wav):
    c = client_returning(401, {"detail": "Authorization header is missing"}, {})
    with pytest.raises(ProviderError, match="401"):
        WisprSTT(api_key="k", client=c).transcribe(wav, "ta")


def test_sarvam_request_and_response(wav):
    seen = {}
    c = client_returning(200, {"request_id": "r", "transcript": "नमस्ते", "language_code": "hi-IN"}, seen)
    t = SarvamSTT(api_key="k", client=c).transcribe(wav, "hi")

    req = seen["request"]
    assert str(req.url) == "https://api.sarvam.ai/speech-to-text"
    assert req.headers["api-subscription-key"] == "k"
    assert req.headers["content-type"].startswith("multipart/form-data")
    content = req.read()
    assert b'name="language_code"\r\n\r\nhi-IN' in content
    assert b'name="model"\r\n\r\nsaaras:v4' in content
    assert (t.text, t.language, t.provider) == ("नमस्ते", "hi-IN", "sarvam")


def test_get_stt_selects_by_env(monkeypatch):
    monkeypatch.setenv("WISPR_API_KEY", "w")
    monkeypatch.setenv("SARVAM_API_KEY", "s")
    monkeypatch.setenv("STT_PROVIDER", "sarvam")
    assert providers.get_stt().name == "sarvam"
    monkeypatch.setenv("STT_PROVIDER", "wispr")
    assert providers.get_stt().name == "wispr"
    monkeypatch.setenv("STT_PROVIDER", "bogus")
    with pytest.raises(ProviderError):
        providers.get_stt()


def test_missing_key_is_clear(monkeypatch):
    monkeypatch.delenv("WISPR_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="WISPR_API_KEY"):
        WisprSTT()


def test_fallback_to_sarvam(monkeypatch, wav):
    monkeypatch.setenv("STT_PROVIDER", "wispr")
    monkeypatch.setenv("WISPR_API_KEY", "w")
    monkeypatch.setenv("SARVAM_API_KEY", "s")

    def wispr_fails(self, *a, **k):
        raise ProviderError("down")

    def sarvam_ok(self, *a, **k):
        return providers.Transcript("ok", "ta-IN", "sarvam")

    monkeypatch.setattr(WisprSTT, "transcribe", wispr_fails)
    monkeypatch.setattr(SarvamSTT, "transcribe", sarvam_ok)
    assert providers.transcribe_with_fallback(wav, "ta").provider == "sarvam"
