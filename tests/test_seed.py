"""Seed script with synthetic audio (no Gemini calls are made by seeding)."""
import importlib.util
from datetime import datetime, timezone
from pathlib import Path

from app import db
from app.baseline import evaluate
from tests.test_audio import make_clip

spec = importlib.util.spec_from_file_location(
    "seed_baseline", Path(__file__).resolve().parents[1] / "scripts" / "seed_baseline.py")
seed_baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seed_baseline)


def test_seed_five_files_spread_over_previous_days(tmp_path, monkeypatch):
    monkeypatch.setenv("SUNO_DATA_DIR", str(tmp_path / "data"))
    folder = tmp_path / "baseline"
    folder.mkdir()
    for i in range(5):
        make_clip(folder / f"take{i}.webm", 3)
    make_clip(folder / "take9_silent.webm", 3, source="silence")  # rejected, skipped
    (folder / "notes.txt").write_text("not audio")                 # ignored

    p = db.create_patient("Selvi", "ta", seed_baseline.DEFAULT_ANCHOR_TEXT)
    files = seed_baseline.audio_files(folder)
    assert [f.name for f in files] == [f"take{i}.webm" for i in range(5)] + ["take9_silent.webm"]

    now = datetime(2026, 11, 29, 9, 0, tzinfo=timezone.utc)
    rows = seed_baseline.seed(p["id"], files, now=now)

    assert len(rows) == 5
    assert [r["baseline_progress"] for r in rows] == [1, 2, 3, 4, 5]
    assert all(r["baseline_status"] == "building" and r["risk"] == "SEEDED" for r in rows)
    days = [datetime.fromisoformat(r["created_at"]) for r in rows]
    assert days == sorted(days) and len({d.date() for d in days}) == 5
    assert all(d < now for d in days)

    # The next real check-in is compared against the seeded baseline.
    assert evaluate(db.anchor_features(p["id"]), rows[0]["features"]).status == "ready"
