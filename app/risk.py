"""Risk level from reported symptoms + voice drift (docs/SPEC.md step 6).

Prototype thresholds, not clinically validated.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from app.baseline import BASELINE_N, VoiceResult

EMERGENCY, RED, AMBER, GREEN = "EMERGENCY", "RED", "AMBER", "GREEN"

EMERGENCY_SYMPTOMS = ("breathless_at_rest", "chest_pain")
CONGESTION_SYMPTOMS = ("breathless_lying_flat", "night_breathlessness", "ankle_swelling",
                       "breathless_on_exertion", "low_urine")
MILD_SYMPTOMS = ("fatigue",)

SYMPTOM_LABELS = {
    "breathless_at_rest": "breathless at rest",
    "chest_pain": "chest pain",
    "breathless_lying_flat": "needs extra pillows / breathless lying flat",
    "night_breathlessness": "wakes up at night breathless",
    "ankle_swelling": "ankle / leg swelling",
    "breathless_on_exertion": "breathless on walking / exertion",
    "low_urine": "passing less urine",
    "fatigue": "tiredness / fatigue",
}

FEATURE_LABELS = {"jitter": "jitter", "shimmer": "shimmer", "hnr": "HNR"}

REPLY_TEXT = {
    GREEN: "Thank you. Take your tablets and have a good day.",
    AMBER: "Thank you. Your health worker will check on you soon.",
    RED: "Thank you. Your health worker will call you today. Please rest.",
    EMERGENCY: "Please call 108 now or ask someone to take you to hospital.",
}


@dataclass
class RiskResult:
    level: str
    reasons: list[str]
    reply_text: str


def _voice_reasons(voice: VoiceResult) -> list[str]:
    if voice.status == "building":
        return [f"Voice baseline building ({voice.progress}/{BASELINE_N}), "
                "voice not compared yet"]
    if not voice.drift:
        return ["Voice: no drift from baseline"]
    return [
        f"Voice: {FEATURE_LABELS[name]} {'lower' if z < 0 else 'higher'} than baseline "
        f"(z = {z:+.1f})"
        for name, z in voice.drift_features.items()
    ]


def assess(symptoms: Mapping[str, bool], voice: VoiceResult) -> RiskResult:
    """symptoms: the symptom JSON (missing keys count as not reported)."""
    reported = lambda group: [s for s in group if symptoms.get(s) is True]  # noqa: E731
    emergency = reported(EMERGENCY_SYMPTOMS)
    congestion = reported(CONGESTION_SYMPTOMS)
    mild = reported(MILD_SYMPTOMS)
    # While the baseline is building the voice part is skipped entirely.
    drift = voice.status == "ready" and voice.drift

    reasons = [f"Emergency symptom reported: {SYMPTOM_LABELS[s]}" for s in emergency]
    reasons += [f"Symptom reported: {SYMPTOM_LABELS[s]}" for s in congestion + mild]
    reasons += _voice_reasons(voice)

    if emergency:
        level = EMERGENCY
    elif drift and congestion:
        level = RED
    elif drift or congestion:
        level = AMBER  # drift alone (with or without fatigue) or congestion alone
    else:
        level = GREEN
        if mild:
            reasons.append("Fatigue alone without voice drift: no escalation")
    return RiskResult(level=level, reasons=reasons, reply_text=REPLY_TEXT[level])
