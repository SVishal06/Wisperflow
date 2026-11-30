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


def test_models_from_env(monkeypatch):
    monkeypatch.setenv("GEMINI_MODELS", " gemini-x, gemini-y ,")
    assert GeminiSTT(api_key="k").models == ["gemini-x", "gemini-y"]


def test_default_chain_starts_with_flash(monkeypatch):
    monkeypatch.delenv("GEMINI_MODELS", raising=False)
    assert GeminiSTT(api_key="k").models[0] == "gemini-3.5-flash"


def chain_client(responses, tried):
    """responses: model -> status code, or an exception to raise."""
    def handler(request):
        model = request.url.path.rsplit("/", 1)[1].split(":")[0]
        tried.append(model)
        r = responses[model]
        if isinstance(r, Exception):
            raise r
        return httpx.Response(r, json=ok({"text": f"from {model}"}) if r == 200 else {})
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_falls_back_on_503_and_timeout(wav):
    tried = []
    c = chain_client({"a": 503, "b": httpx.ReadTimeout("slow"), "c": 200, "d": 200}, tried)
    stt = GeminiSTT(api_key="k", models=["a", "b", "c", "d"], client=c)
    assert stt.transcribe(wav, "ta").text == "from c"
    assert tried == ["a", "b", "c"] and stt.used_model == "c"


def test_all_models_fail(wav):
    c = chain_client({"a": 503, "b": 429}, [])
    with pytest.raises(ProviderError, match="every model.*a: HTTP 503.*b: HTTP 429"):
        GeminiSTT(api_key="k", models=["a", "b"], client=c).transcribe(wav, "ta")


def test_non_retryable_error_stops_chain(wav):
    tried = []
    c = chain_client({"a": 400, "b": 200}, tried)
    with pytest.raises(ProviderError, match="400"):
        GeminiSTT(api_key="k", models=["a", "b"], client=c).transcribe(wav, "ta")
    assert tried == ["a"]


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


# --- symptom extraction (step 5) and reply translation, Gemini mocked ----------

from app.providers import GeminiSymptoms, GeminiTranslate, Symptoms, translate_reply  # noqa: E402

GOOD = {
    "breathless_lying_flat": True, "night_breathlessness": False, "ankle_swelling": True,
    "breathless_on_exertion": False, "breathless_at_rest": False, "chest_pain": False,
    "low_urine": False, "fatigue": False,
    "summary_en": "Needs two pillows; ankles swollen.",
    "summary_native": "இரண்டு தலையணை வேண்டும்; கணுக்கால் வீக்கம்.",
}


def client_sequence(payloads, seen):
    """Return each JSON payload in turn; record every request."""
    it = iter(payloads)

    def handler(request):
        seen.setdefault("requests", []).append(request)
        return httpx.Response(200, json=next(it))
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_symptoms_request_and_parse():
    seen = {}
    c = client_sequence([ok({"text": json.dumps(GOOD, ensure_ascii=False)})], seen)
    s = GeminiSymptoms(api_key="k", client=c).extract("இரண்டு தலையணை வேணும்", "ta")
    assert isinstance(s, Symptoms) and s.breathless_lying_flat and s.ankle_swelling
    assert not s.chest_pain
    body = json.loads(seen["requests"][0].content)
    prompt = body["contents"][0]["parts"][0]["text"]
    assert "Never infer" in prompt and "இரண்டு தலையணை வேணும்" in prompt and "Tamil" in prompt
    cfg = body["generationConfig"]
    assert cfg["responseMimeType"] == "application/json"
    assert set(cfg["responseSchema"]["required"]) == set(GOOD)
    assert str(seen["requests"][0].url).endswith("/gemini-3.5-flash:generateContent")


@pytest.mark.parametrize("bad", [
    "not json at all",
    json.dumps({**GOOD, "chest_pain": "no"}),                       # wrong type (strict)
    json.dumps({k: v for k, v in GOOD.items() if k != "fatigue"}),  # missing field
    json.dumps({**GOOD, "fever": True}),                            # extra field
])
def test_symptoms_retry_once_then_succeed(bad):
    seen = {}
    c = client_sequence([ok({"text": bad}), ok({"text": json.dumps(GOOD)})], seen)
    s = GeminiSymptoms(api_key="k", client=c).extract("x", "ta")
    assert s.ankle_swelling and len(seen["requests"]) == 2


def test_symptoms_fail_after_one_retry():
    seen = {}
    c = client_sequence([ok({"text": "{"}), ok({"text": "[]"}), ok({"text": "{}"})], seen)
    with pytest.raises(ProviderError, match="after retry"):
        GeminiSymptoms(api_key="k", client=c).extract("x", "hi")
    assert len(seen["requests"]) == 2


def test_translate_reply():
    seen = {}
    c = client_sequence([ok({"text": " நன்றி. மாத்திரைகளை எடுத்துக்கொள்ளுங்கள். \n"})], seen)
    out = GeminiTranslate(api_key="k", client=c).translate("Thank you. Take your tablets.", "ta")
    assert out == "நன்றி. மாத்திரைகளை எடுத்துக்கொள்ளுங்கள்."
    prompt = json.loads(seen["requests"][0].content)["contents"][0]["parts"][0]["text"]
    assert "Tamil" in prompt and "Thank you. Take your tablets." in prompt and "108" in prompt


def test_translate_empty_is_error():
    c = client_sequence([ok({"text": "  "})], {})
    with pytest.raises(ProviderError, match="empty"):
        GeminiTranslate(api_key="k", client=c).translate("Hi", "hi")


def test_translate_english_makes_no_call(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)  # would raise if a client were built
    assert translate_reply("Thank you.", "en") == "Thank you."
