"""Offline tests: check the exact request shape sent to Gemini for STT."""
import base64
import json

import httpx
import pytest

from app.providers import GeminiSTT, ProviderError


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


def ok(*parts):
    return {"candidates": [{"content": {"parts": list(parts), "role": "model"}}]}


def test_gemini_request_and_response(wav):
    seen = {}
    c = client_returning(200, ok({"text": " வணக்கம், BP tablet போட்டேன் \n"}), seen)
    t = GeminiSTT(api_key="k", model="m1", client=c).transcribe(wav, "ta", hints=["Lasix"])

    req = seen["request"]
    assert str(req.url) == ("https://generativelanguage.googleapis.com/v1beta/models/"
                            "m1:generateContent")
    assert req.headers["x-goog-api-key"] == "k"
    body = json.loads(req.content)
    prompt, audio = body["contents"][0]["parts"]
    assert audio["inline_data"]["mime_type"] == "audio/wav"
    assert base64.b64decode(audio["inline_data"]["data"]) == wav.read_bytes()
    assert "verbatim" in prompt["text"] and "Do NOT translate" in prompt["text"]
    assert "Tamil" in prompt["text"] and "Lasix" in prompt["text"]
    assert body["generationConfig"]["temperature"] == 0
    assert (t.text, t.language) == ("வணக்கம், BP tablet போட்டேன்", None)


def test_hindi_prompt_and_thought_parts_skipped(wav):
    seen = {}
    c = client_returning(200, ok({"text": "thinking...", "thought": True},
                                 {"text": "मुझे साँस लेने में problem है"}), seen)
    t = GeminiSTT(api_key="k", client=c).transcribe(wav, "hi")
    prompt = json.loads(seen["request"].content)["contents"][0]["parts"][0]["text"]
    assert "Hindi" in prompt and "may appear" not in prompt
    assert t.text == "मुझे साँस लेने में problem है"


def test_model_from_env(monkeypatch):
    monkeypatch.setenv("GEMINI_STT_MODEL", "gemini-x")
    assert GeminiSTT(api_key="k").model == "gemini-x"


def test_gemini_http_error(wav):
    c = client_returning(400, {"error": {"message": "API key not valid"}}, {})
    with pytest.raises(ProviderError, match="400"):
        GeminiSTT(api_key="k", client=c).transcribe(wav, "ta")


def test_blocked_response(wav):
    c = client_returning(200, {"promptFeedback": {"blockReason": "OTHER"}}, {})
    with pytest.raises(ProviderError, match="OTHER"):
        GeminiSTT(api_key="k", client=c).transcribe(wav, "ta")


def test_missing_key_is_clear(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="GEMINI_API_KEY"):
        GeminiSTT()
