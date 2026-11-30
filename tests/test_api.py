"""API end-to-end with real audio processing and Gemini mocked."""
import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.providers import ProviderError, Symptoms, Transcript
from tests.test_audio import make_clip

NONE = dict(breathless_lying_flat=False, night_breathlessness=False, ankle_swelling=False,
            breathless_on_exertion=False, breathless_at_rest=False, chest_pain=False,
            low_urine=False, fatigue=False, summary_en="Feeling fine.", summary_native="நலம்.")


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("SUNO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    state = {"symptoms": dict(NONE), "calls": []}

    def fake_transcribe(wav, lang):
        state["calls"].append(("stt", lang))
        return Transcript(text="நான் நன்றாக இருக்கிறேன்", language=None)

    def fake_symptoms(text, lang):
        state["calls"].append(("symptoms", lang))
        return Symptoms(**state["symptoms"])

    def fake_translate(text, lang):
        state["calls"].append(("translate", lang))
        return f"[{lang}] {text}"

    monkeypatch.setattr(main, "transcribe", fake_transcribe)
    monkeypatch.setattr(main, "extract_symptoms", fake_symptoms)
    monkeypatch.setattr(main, "translate_reply", fake_translate)
    clip = make_clip(tmp_path / "voice.webm", 3)
    return TestClient(main.app), state, clip, tmp_path


def post_checkin(client, pid, chat, anchor):
    with chat.open("rb") as c, anchor.open("rb") as a:
        return client.post("/api/checkin", data={"patient_id": pid},
                           files={"chat_audio": (chat.name, c), "anchor_audio": (anchor.name, a)})


def make_patient(client, lang="ta"):
    r = client.post("/api/patients", json={"name": "Lakshmi", "language": lang,
                                          "anchor_text": "இன்று நான் நன்றாக இருக்கிறேன்"})
    assert r.status_code == 201
    return r.json()["id"]


def test_create_and_list_patients(env):
    client, *_ = env
    pid = make_patient(client)
    assert [p["id"] for p in client.get("/api/patients").json()] == [pid]


def test_rejects_unknown_language(env):
    client, *_ = env
    r = client.post("/api/patients", json={"name": "A", "language": "fr", "anchor_text": "x"})
    assert r.status_code == 422


def test_checkin_full_response_and_baseline_progress(env):
    client, state, clip, _ = env
    pid = make_patient(client)
    for k in range(1, 6):
        body = post_checkin(client, pid, clip, clip).json()
        assert body["baseline"] == {"status": "building", "progress": f"{k}/5"}
        assert body["z_scores"] == {} and body["risk"] == "GREEN"
        assert f"Voice baseline building ({k}/5), voice not compared yet" in body["reasons"]

    state["symptoms"]["ankle_swelling"] = True
    body = post_checkin(client, pid, clip, clip).json()
    assert body["baseline"] == {"status": "ready", "progress": "5/5"}
    assert set(body["z_scores"]) == {"jitter", "shimmer", "hnr", "f0_mean", "f0_sd"}
    assert body["drift"] is False and body["risk"] == "AMBER"
    assert "Symptom reported: ankle / leg swelling" in body["reasons"]
    assert body["transcript"] == "நான் நன்றாக இருக்கிறேன்"
    assert body["symptoms"]["ankle_swelling"] is True
    assert set(body["features"]) == {"f0_mean", "f0_sd", "jitter", "shimmer", "hnr", "duration_s"}
    assert body["reply_text_en"] == "Thank you. Your health worker will check on you soon."
    assert body["reply_text_native"] == "[ta] " + body["reply_text_en"]
    assert ("stt", "ta") in state["calls"] and ("translate", "ta") in state["calls"]

    hist = client.get(f"/api/patients/{pid}/history").json()
    assert len(hist) == 6 and hist[0]["checkin_id"] == body["checkin_id"]  # newest first


def test_unknown_patient_404(env):
    client, _, clip, _ = env
    assert post_checkin(client, 42, clip, clip).status_code == 404
    assert client.get("/api/patients/42/history").status_code == 404


def test_silent_anchor_rejected_before_any_ai_call(env):
    client, state, clip, tmp = env
    pid = make_patient(client)
    quiet = make_clip(tmp / "quiet.webm", 3, source="silence")
    r = post_checkin(client, pid, clip, quiet)
    assert r.status_code == 422 and "try again" in r.json()["detail"]["user_message"]
    assert state["calls"] == [] and client.get(f"/api/patients/{pid}/history").json() == []


def test_provider_failure_is_502_and_nothing_stored(env, monkeypatch):
    client, _, clip, _ = env
    pid = make_patient(client)

    def boom(*a):
        raise ProviderError("Gemini HTTP 503")
    monkeypatch.setattr(main, "extract_symptoms", boom)
    r = post_checkin(client, pid, clip, clip)
    assert r.status_code == 502
    assert client.get(f"/api/patients/{pid}/history").json() == []


def test_checkin_without_key_says_key_not_set(env, monkeypatch):
    client = env[0]
    monkeypatch.delenv("GEMINI_API_KEY")
    pid = client.post("/api/patients", json={"name": "A", "language": "ta",
                                             "anchor_text": "x"}).json()["id"]
    r = client.post("/api/checkin", data={"patient_id": pid},
                    files={"chat_audio": ("c.wav", b"x"), "anchor_audio": ("a.wav", b"x")})
    assert r.status_code == 503
    assert "GEMINI_API_KEY is not set" in r.json()["detail"]
