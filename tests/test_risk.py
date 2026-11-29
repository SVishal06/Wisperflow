"""Risk rules with synthetic inputs (docs/SPEC.md step 6)."""
import pytest

from app.baseline import VoiceResult
from app.risk import AMBER, EMERGENCY, GREEN, RED, REPLY_TEXT, assess

NO_DRIFT = VoiceResult(status="ready", progress=5, z={"jitter": 0.3, "shimmer": -0.1, "hnr": 0.2})
DRIFT = VoiceResult(status="ready", progress=5,
                    z={"jitter": 2.3, "shimmer": 1.0, "hnr": -2.6},
                    drift=True, drift_features={"jitter": 2.3, "hnr": -2.6})
BUILDING = VoiceResult(status="building", progress=3)


def sym(*names):
    return {n: True for n in names}


def test_green_nothing_reported():
    r = assess({}, NO_DRIFT)
    assert r.level == GREEN
    assert r.reply_text == "Thank you. Take your tablets and have a good day."
    assert r.reasons == ["Voice: no drift from baseline"]


@pytest.mark.parametrize("s, label", [("chest_pain", "chest pain"),
                                      ("breathless_at_rest", "breathless at rest")])
@pytest.mark.parametrize("voice", [NO_DRIFT, DRIFT, BUILDING])
def test_emergency_regardless_of_voice(s, label, voice):
    r = assess(sym(s, "ankle_swelling"), voice)
    assert r.level == EMERGENCY
    assert f"Emergency symptom reported: {label}" in r.reasons
    assert r.reply_text == "Please call 108 now or ask someone to take you to hospital."


@pytest.mark.parametrize("s", ["breathless_lying_flat", "night_breathlessness",
                               "ankle_swelling", "breathless_on_exertion", "low_urine"])
def test_red_drift_plus_congestion(s):
    r = assess(sym(s), DRIFT)
    assert r.level == RED
    assert r.reply_text == REPLY_TEXT[RED]


@pytest.mark.parametrize("s", ["breathless_lying_flat", "low_urine"])
def test_amber_congestion_alone(s):
    assert assess(sym(s), NO_DRIFT).level == AMBER


def test_drift_alone_is_amber_at_most():
    r = assess({}, DRIFT)
    assert r.level == AMBER
    assert r.reply_text == "Thank you. Your health worker will check on you soon."
    assert r.reasons == ["Voice: jitter higher than baseline (z = +2.3)",
                         "Voice: HNR lower than baseline (z = -2.6)"]


def test_fatigue_with_drift_is_amber():
    r = assess(sym("fatigue"), DRIFT)
    assert r.level == AMBER
    assert "Symptom reported: tiredness / fatigue" in r.reasons


def test_fatigue_alone_is_green_and_noted():
    r = assess(sym("fatigue"), NO_DRIFT)
    assert r.level == GREEN
    assert "Symptom reported: tiredness / fatigue" in r.reasons
    assert any("Fatigue alone" in x for x in r.reasons)


def test_reason_wording_for_congestion():
    r = assess(sym("breathless_lying_flat"), DRIFT)
    assert "Symptom reported: needs extra pillows / breathless lying flat" in r.reasons


def test_false_and_missing_symptoms_ignored():
    assert assess({"chest_pain": False, "ankle_swelling": False}, NO_DRIFT).level == GREEN


# --- baseline still building: voice skipped ---------------------------------

BUILDING_REASON = "Voice baseline building (3/5), voice not compared yet"


def test_building_nothing_is_green():
    r = assess({}, BUILDING)
    assert r.level == GREEN and r.reasons == [BUILDING_REASON]


def test_building_congestion_is_amber_not_red():
    r = assess(sym("ankle_swelling"), BUILDING)
    assert r.level == AMBER and BUILDING_REASON in r.reasons


def test_building_ignores_drift_flag():
    stale = VoiceResult(status="building", progress=2, drift=True,
                        drift_features={"jitter": 5.0, "hnr": -5.0})
    r = assess(sym("ankle_swelling"), stale)
    assert r.level == AMBER
    assert not any(x.startswith("Voice: jitter") for x in r.reasons)


def test_building_emergency_still_applies():
    assert assess(sym("chest_pain"), BUILDING).level == EMERGENCY


def test_every_level_has_reply_text():
    assert set(REPLY_TEXT) == {GREEN, AMBER, RED, EMERGENCY}
