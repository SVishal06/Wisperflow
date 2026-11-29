"""Seed a patient's voice baseline from saved anchor-phrase recordings.

Every audio file directly in --dir (default samples/baseline/) is processed in
filename order and stored as a past check-in, one per day, ending yesterday.
Seeded rows have no chat: transcript "", symptoms {}, risk "SEEDED".
The first 5 valid recordings become the patient's fixed baseline (docs/SPEC.md).

Usage (creates the patient):
  .venv\\Scripts\\python scripts\\seed_baseline.py --name Selvi --language ta
Seed an existing patient instead:
  .venv\\Scripts\\python scripts\\seed_baseline.py --patient-id 3
"""
from __future__ import annotations

import argparse
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")  # Tamil/Hindi output on Windows consoles

from app import db  # noqa: E402
from app.audio import AudioRejected, extract_features, prepare_upload  # noqa: E402
from app.baseline import evaluate  # noqa: E402

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".webm", ".ogg", ".opus", ".aac", ".flac"}
# Thirukkural, couplet 1
DEFAULT_ANCHOR_TEXT = "அகர முதல எழுத்தெல்லாம் ஆதி பகவன் முதற்றே உலகு"


def audio_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in AUDIO_EXTS
                  and not p.name.endswith(".16k.wav"))


def seed(patient_id: int, files: list[Path], now: datetime | None = None) -> list[dict]:
    """Store each valid file as a past check-in; returns the stored rows."""
    now = now or datetime.now(timezone.utc)
    folder = db.data_dir() / "uploads" / f"seed-{uuid.uuid4().hex}"
    folder.mkdir(parents=True)
    rows = []
    for i, src in enumerate(files):
        when = now - timedelta(days=len(files) - i)  # oldest first, last one yesterday
        try:
            wav, _ = prepare_upload(src, folder / f"{i:02d}-{src.stem}.16k.wav")
            features = extract_features(wav)
        except AudioRejected as e:
            print(f"  skip {src.name}: {e.reason}")
            continue
        voice = evaluate(db.anchor_features(patient_id), features.as_dict())
        row = db.add_checkin(
            patient_id,
            created_at=when.isoformat(timespec="seconds"),
            transcript="",
            symptoms={},
            features=features.as_dict(),
            baseline_status=voice.status,
            baseline_progress=voice.progress,
            z_scores=voice.z,
            drift=voice.drift,
            drift_features=voice.drift_features,
            risk="SEEDED",
            reasons=["Seeded baseline recording (anchor phrase only, no chat)"],
            reply_text_en="",
            reply_text_native="",
            chat_audio="",
            anchor_audio=str(src),
        )
        rows.append(row)
        f = row["features"]
        print(f"  {row['created_at']}  {src.name}: baseline {voice.progress_label} "
              f"jitter={f['jitter']:.4f} shimmer={f['shimmer']:.4f} hnr={f['hnr']:.2f}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--patient-id", type=int, help="seed an existing patient")
    ap.add_argument("--name", help="create a new patient with this name")
    ap.add_argument("--language", default="ta", choices=["ta", "hi", "en"])
    ap.add_argument("--anchor-text", default=DEFAULT_ANCHOR_TEXT)
    ap.add_argument("--dir", default="samples/baseline", type=Path)
    args = ap.parse_args()

    files = audio_files(args.dir) if args.dir.is_dir() else []
    if not files:
        sys.exit(f"No audio files in {args.dir}. Add the patient's anchor-phrase recordings.")

    if args.patient_id is not None:
        patient = db.get_patient(args.patient_id)
        if patient is None:
            sys.exit(f"patient {args.patient_id} not found")
    elif args.name:
        patient = db.create_patient(args.name, args.language, args.anchor_text)
    else:
        sys.exit("give --patient-id or --name")

    print(f"Seeding patient {patient['id']} ({patient['name']}) from {len(files)} file(s):")
    rows = seed(patient["id"], files)
    total = len(db.anchor_features(patient["id"]))
    print(f"Stored {len(rows)} recording(s); patient now has {total} anchor recording(s) "
          f"({'baseline ready' if total >= 5 else f'baseline building {total}/5'}).")


if __name__ == "__main__":
    main()
