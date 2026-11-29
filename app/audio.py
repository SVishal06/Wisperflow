"""Audio handling: convert uploads to 16 kHz mono wav and check they are usable.

Step 2 (parselmouth voice features) will be added to this module.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
MIN_DURATION_S = 2.0
# A 25 ms frame counts as "sound" if its RMS is above this level (dB re full scale).
FRAME_SOUND_DBFS = -45.0
# Reject if less than this fraction of frames contain sound.
MIN_SOUND_FRACTION = 0.15

RETRY_MESSAGE = "Sorry, I couldn't hear that clearly. Please try again."


class AudioRejected(Exception):
    """The clip can't be used. `user_message` is safe to show to the patient."""

    def __init__(self, reason: str, user_message: str = RETRY_MESSAGE):
        super().__init__(reason)
        self.reason = reason
        self.user_message = user_message


@dataclass
class AudioCheck:
    duration_s: float
    sound_fraction: float
    peak_dbfs: float


def find_ffmpeg() -> str:
    """FFMPEG_PATH env var, then ffmpeg on PATH, then the imageio-ffmpeg binary."""
    explicit = os.getenv("FFMPEG_PATH", "").strip()
    if explicit:
        return explicit
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "ffmpeg not found. Install it, set FFMPEG_PATH, or pip install imageio-ffmpeg."
        ) from exc


def convert_to_wav(in_path: str | Path, out_path: str | Path) -> Path:
    """Convert any audio (webm/ogg/m4a/mp3/wav) to 16 kHz mono 16-bit wav."""
    out_path = Path(out_path)
    cmd = [
        find_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(in_path), "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-sample_fmt", "s16", str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if result.returncode != 0 or not out_path.exists():
        raise AudioRejected(f"ffmpeg failed: {result.stderr.strip()[:300]}")
    return out_path


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a 16-bit wav as float32 samples in [-1, 1] (mono)."""
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        n_channels = w.getnchannels()
        raw = w.readframes(w.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)
    return samples, sr


def check_audio(wav_path: str | Path) -> AudioCheck:
    """Raise AudioRejected if the clip is too short or mostly silent."""
    samples, sr = read_wav(wav_path)
    duration = len(samples) / sr if sr else 0.0
    if duration < MIN_DURATION_S:
        raise AudioRejected(
            f"clip too short ({duration:.2f}s < {MIN_DURATION_S}s)",
            "That was too short. Please try again and speak a little longer.",
        )

    frame = int(0.025 * sr)
    n_frames = len(samples) // frame
    frames = samples[: n_frames * frame].reshape(n_frames, frame)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    rms_db = 20 * np.log10(np.maximum(rms, 1e-10))
    sound_fraction = float(np.mean(rms_db > FRAME_SOUND_DBFS))
    peak_dbfs = float(20 * np.log10(max(float(np.max(np.abs(samples))), 1e-10)))

    if sound_fraction < MIN_SOUND_FRACTION:
        raise AudioRejected(
            f"mostly silent (sound in {sound_fraction:.0%} of frames)",
            "I couldn't hear you. Please hold the phone closer and try again.",
        )
    return AudioCheck(round(duration, 2), round(sound_fraction, 3), round(peak_dbfs, 1))


def prepare_upload(in_path: str | Path, out_path: str | Path) -> tuple[Path, AudioCheck]:
    """Convert an upload to wav and validate it. Raises AudioRejected."""
    wav = convert_to_wav(in_path, out_path)
    return wav, check_audio(wav)
