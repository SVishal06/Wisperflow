from app import db


def test_patients_and_checkins_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("SUNO_DATA_DIR", str(tmp_path))
    p = db.create_patient("Lakshmi", "ta", "இன்று நான் நன்றாக இருக்கிறேன்")
    assert db.get_patient(p["id"])["anchor_text"] == "இன்று நான் நன்றாக இருக்கிறேன்"
    assert db.get_patient(999) is None
    assert [x["name"] for x in db.list_patients()] == ["Lakshmi"]

    common = dict(transcript="t", symptoms={"fatigue": True}, baseline_status="building",
                  baseline_progress=1, z_scores={}, drift=False, drift_features={},
                  risk="GREEN", reasons=["r"], reply_text_en="en", reply_text_native="ta",
                  chat_audio="c", anchor_audio="a")
    for j in (0.01, 0.02):
        row = db.add_checkin(p["id"], features={"jitter": j}, **common)
    assert row["symptoms"] == {"fatigue": True} and row["drift"] is False

    assert db.anchor_features(p["id"]) == [{"jitter": 0.01}, {"jitter": 0.02}]  # oldest first
    assert [h["features"]["jitter"] for h in db.checkin_history(p["id"])] == [0.02, 0.01]
    assert (tmp_path / "suno.db").exists()
