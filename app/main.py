"""Suno API (docs/SPEC.md step 8). Run: uvicorn app.main:app

Check-in pipeline: save uploads -> convert both to 16 kHz wav -> voice features from
the anchor clip -> transcript of the chat clip -> symptoms -> baseline z / drift ->
risk -> reply text (English + patient's language) -> store -> respond.
"""
from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import db
from app.audio import AudioRejected, extract_features, prepare_upload
from app.baseline import BASELINE_N, evaluate
from app.providers import (LANGUAGE_NAMES, ProviderError, extract_symptoms,
                           transcribe, translate_reply)
from app.risk import assess

STATIC_DIR = Path(__file__).resolve().parents[1] / "static"

app = FastAPI(title="Suno", description="Prototype, not a medical device.")


class PatientIn(BaseModel):
    name: str = Field(min_length=1)
    language: str = Field(pattern="^(" + "|".join(LANGUAGE_NAMES) + ")$")
    anchor_text: str = Field(min_length=1)


def checkin_out(row: dict) -> dict:
    return {
        "checkin_id": row["id"],
        "patient_id": row["patient_id"],
        "created_at": row["created_at"],
        "transcript": row["transcript"],
        "symptoms": row["symptoms"],
        "features": row["features"],
        "baseline": {"status": row["baseline_status"],
                     "progress": f"{row['baseline_progress']}/{BASELINE_N}"},
        "z_scores": row["z_scores"],
        "drift": row["drift"],
        "drift_features": row["drift_features"],
        "risk": row["risk"],
        "reasons": row["reasons"],
        "reply_text_en": row["reply_text_en"],
        "reply_text_native": row["reply_text_native"],
    }


def _patient_or_404(patient_id: int) -> dict:
    patient = db.get_patient(patient_id)
    if patient is None:
        raise HTTPException(404, f"patient {patient_id} not found")
    return patient


def _save_upload(upload: UploadFile, folder: Path, stem: str) -> Path:
    suffix = Path(upload.filename or "").suffix.lower() or ".bin"
    path = folder / f"{stem}{suffix}"
    with path.open("wb") as out:
        shutil.copyfileobj(upload.file, out)
    return path


@app.post("/api/patients", status_code=201)
def create_patient(p: PatientIn):
    return db.create_patient(p.name.strip(), p.language, p.anchor_text.strip())


@app.get("/api/patients")
def list_patients():
    return db.list_patients()


@app.get("/api/patients/{patient_id}/history")
def history(patient_id: int):
    _patient_or_404(patient_id)
    return [checkin_out(r) for r in db.checkin_history(patient_id)]


@app.post("/api/checkin")
def checkin(patient_id: int = Form(...), chat_audio: UploadFile = File(...),
            anchor_audio: UploadFile = File(...)):
    patient = _patient_or_404(patient_id)
    lang = patient["language"]
    if not os.getenv("GEMINI_API_KEY", "").strip():
        raise HTTPException(503, "GEMINI_API_KEY is not set. Add it to .env "
                                 "(see .env.example) and restart the server.")

    folder = db.data_dir() / "uploads" / uuid.uuid4().hex
    folder.mkdir(parents=True)
    chat_src = _save_upload(chat_audio, folder, "chat")
    anchor_src = _save_upload(anchor_audio, folder, "anchor")

    # Audio problems first (cheap, and the patient can simply retry).
    try:
        chat_wav, _ = prepare_upload(chat_src, folder / "chat.16k.wav")
        anchor_wav, _ = prepare_upload(anchor_src, folder / "anchor.16k.wav")
        features = extract_features(anchor_wav)
    except AudioRejected as e:
        raise HTTPException(422, {"error": e.reason, "user_message": e.user_message})

    voice = evaluate(db.anchor_features(patient_id), features.as_dict())

    try:
        transcript = transcribe(chat_wav, lang).text
        symptoms = extract_symptoms(transcript, lang).model_dump()
        risk = assess(symptoms, voice)
        reply_native = translate_reply(risk.reply_text, lang)
    except ProviderError as e:
        raise HTTPException(502, f"upstream AI service failed: {e}")

    row = db.add_checkin(
        patient_id,
        transcript=transcript,
        symptoms=symptoms,
        features=features.as_dict(),
        baseline_status=voice.status,
        baseline_progress=voice.progress,
        z_scores=voice.z,
        drift=voice.drift,
        drift_features=voice.drift_features,
        risk=risk.level,
        reasons=risk.reasons,
        reply_text_en=risk.reply_text,
        reply_text_native=reply_native,
        chat_audio=str(chat_src),
        anchor_audio=str(anchor_src),
    )
    return checkin_out(row)


@app.get("/", include_in_schema=False)
def patient_page():
    return FileResponse(STATIC_DIR / "patient.html")


@app.get("/dashboard", include_in_schema=False)
def dashboard_page():
    return FileResponse(STATIC_DIR / "dashboard.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR, check_dir=False), name="static")
