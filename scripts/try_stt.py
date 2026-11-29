"""Quick live STT check on a saved recording.

Usage:
  .venv\\Scripts\\python scripts\\try_stt.py samples\\tamil_chat.m4a --lang ta
  .venv\\Scripts\\python scripts\\try_stt.py samples\\tamil_chat.m4a --lang ta --provider sarvam

The original file is left untouched; the 16 kHz mono wav (the same file
parselmouth analyses) is written next to it as <name>.16k.wav.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")  # Tamil/Hindi output on Windows consoles

from app.audio import AudioRejected, prepare_upload  # noqa: E402
from app.providers import ProviderError, get_stt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--lang", default="ta", help="ISO 639-1 code: ta, hi, en")
    ap.add_argument("--provider", default=None, help="wispr | sarvam (default: STT_PROVIDER)")
    args = ap.parse_args()

    src = Path(args.audio)
    wav = src.with_suffix(".16k.wav")
    try:
        wav, info = prepare_upload(src, wav)
    except AudioRejected as e:
        sys.exit(f"Rejected: {e.reason}  (patient sees: {e.user_message})")
    print(f"original : {src}  (kept)")
    print(f"converted: {wav}  {info.duration_s}s, sound in {info.sound_fraction:.0%} of frames")

    try:
        stt = get_stt(args.provider)
        t0 = time.perf_counter()
        result = stt.transcribe(wav, args.lang)
    except ProviderError as e:
        sys.exit(f"STT error: {e}")
    print(f"provider : {result.provider}  ({time.perf_counter() - t0:.1f}s)")
    print(f"language : {result.language}")
    print(f"transcript: {result.text}")


if __name__ == "__main__":
    main()
