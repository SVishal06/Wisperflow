"""Offline tests: check the exact request shape sent to Wispr Flow (per its docs)."""
import base64
import json

import httpx
import pytest

from app.providers import ProviderError, WisprSTT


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
    assert (t.text, t.language) == ("vanakkam", "ta")


def test_wispr_http_error(wav):
    c = client_returning(401, {"detail": "Authorization header is missing"}, {})
    with pytest.raises(ProviderError, match="401"):
        WisprSTT(api_key="k", client=c).transcribe(wav, "ta")


def test_missing_key_is_clear(monkeypatch):
    monkeypatch.delenv("WISPR_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="WISPR_API_KEY"):
        WisprSTT()
