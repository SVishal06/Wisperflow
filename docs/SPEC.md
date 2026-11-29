# Suno spec

> Prototype thresholds, not clinically validated. Suno is a hackathon prototype,
> not a medical device. Values below were approved by the team for the prototype.

## Step 2: voice features (app/audio.py), anchor-phrase clip only
- Input: 16 kHz mono wav (already produced by the conversion step).
- Trim leading and trailing silence (frames whose intensity is more than 25 dB below the clip's maximum intensity), then compute everything on the trimmed clip.
- Pitch: snd.to_pitch(pitch_floor=75, pitch_ceiling=500). Use voiced frames only (f0 > 0). Features f0_mean and f0_sd in Hz.
- PointProcess: call(snd, "To PointProcess (periodic, cc)", 75, 500)
- jitter: call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
- shimmer: call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
- HNR: harm = call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0); hnr = call(harm, "Get mean", 0, 0) in dB
- duration_s: trimmed duration.
- If fewer than 1 second is voiced, or any feature is NaN, return an error asking the patient to repeat the phrase.

## Step 3: baseline (app/baseline.py)
- Baseline = the patient's FIRST N=5 valid anchor recordings (seeded or real). Fixed, not rolling: it represents the "dry" state after discharge.
- While fewer than 5 exist: status "building", progress k/5, no z-scores.
- Robust z = (x - median) / (1.4826 * max(MAD, floor)).
- MAD floors per feature: jitter 0.001, shimmer 0.005, hnr 0.5, f0_mean 2.0, f0_sd 2.0.
- Features that count toward drift, with their "worse" direction: jitter UP (z > +2), shimmer UP (z > +2), hnr DOWN (z < -2).
- f0_mean, f0_sd and duration_s are computed and shown on the dashboard but do NOT count toward drift.
- drift = True when 2 or more of the 3 drift features are in the worse direction beyond |z| > 2.

## Step 6: risk (app/risk.py)
Symptom groups (from the symptom JSON):
- emergency_symptoms: breathless_at_rest, chest_pain
- congestion_symptoms: breathless_lying_flat, night_breathlessness, ankle_swelling, breathless_on_exertion, low_urine
- mild_symptoms: fatigue

Rules, checked in this order:
1. EMERGENCY: any emergency symptom (regardless of voice).
2. RED: drift AND at least one congestion symptom.
3. AMBER: drift alone, OR any congestion symptom alone, OR fatigue together with drift.
4. GREEN: otherwise (fatigue alone without drift = GREEN, noted in reasons).

Voice drift alone can raise the level to AMBER at most.

While the baseline is building: skip the voice part. EMERGENCY still applies; a congestion symptom gives AMBER; otherwise GREEN. Add the reason "Voice baseline building (k/5), voice not compared yet".

Reasons: a list of short English strings, for example:
- "Voice: HNR lower than baseline (z = -2.6)"
- "Voice: jitter higher than baseline (z = +2.3)"
- "Symptom reported: needs extra pillows / breathless lying flat"
- "Emergency symptom reported: chest pain"

Patient reply text by level (the LLM translates it into the patient's language later):
- GREEN: "Thank you. Take your tablets and have a good day."
- AMBER: "Thank you. Your health worker will check on you soon."
- RED: "Thank you. Your health worker will call you today. Please rest."
- EMERGENCY: "Please call 108 now or ask someone to take you to hospital."

## Step 5: symptom extraction (for later)
Gemini (default model gemini-3.5-flash), strict JSON validated with Pydantic, one retry on parse failure.
Fields (bool): breathless_lying_flat, night_breathlessness, ankle_swelling, breathless_on_exertion, breathless_at_rest, chest_pain, low_urine, fatigue. Strings: summary_en, summary_native.
Prompt rule: only mark a symptom true if the patient actually said it; never infer.

## Step 8: API (for later)
FastAPI app object named `app` in app/main.py. POST /api/patients (name, language, anchor_text), POST /api/checkin (patient_id, chat_audio, anchor_audio), GET /api/patients, GET /api/patients/{id}/history. Serve static/ at /. The check-in response includes transcript, symptoms, features, z-scores, drift, risk, reasons, reply_text. SQLite tables: patients, checkins.

## Decisions
Approved by the team after steps 2, 3 and 6 were built.
- Baseline progress counting: a recording made while the baseline is building counts toward it. With k-1 prior anchor recordings the current one is baseline recording k (shown "k/5"). With 4 prior, the 5th shows "5/5"; the 6th recording is the first one compared against the baseline.
- duration_s: computed and shown, but gets no z-score (the spec gives it no MAD floor). z-scores are computed for jitter, shimmer, hnr, f0_mean and f0_sd.
- Drift threshold is strict: a feature counts only when z > +2 (jitter, shimmer) or z < -2 (HNR). Exactly ±2 does not count.
- Extra reason lines: "Voice: no drift from baseline" when the baseline is ready and there is no drift; "Fatigue alone without voice drift: no escalation" when fatigue is the only symptom and the level is GREEN.
- Reply translation: Gemini translates reply_text into the patient's language. The check-in response returns both reply_text_en and reply_text_native (for English patients they are the same, no Gemini call).
