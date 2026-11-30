"""Audio handling: convert uploads to 16 kHz mono wav, check they are usable, and
extract voice features from the anchor-phrase clip (parselmouth / Praat).

Praat parameters follow docs/SPEC.md step 2 exactly.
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
# Quiet phone mics: one fixed gain per clip brings the peak up to TARGET_PEAK_DBFS,
# capped at MAX_GAIN_DB so near-silent noise isn't blown up into "sound". A single
# linear gain leaves jitter, shimmer and HNR unchanged (unlike dynamic loudnorm).
TARGET_PEAK_DBFS = -3.0
MAX_GAIN_DB = 30.0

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


def normalize_gain(wav_path: str | Path) -> float:
    """Apply one fixed gain in place (see TARGET_PEAK_DBFS). Returns the gain in dB."""
    samples, sr = read_wav(wav_path)
    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    if peak <= 0:
        return 0.0
    gain_db = min(TARGET_PEAK_DBFS - 20 * np.log10(peak), MAX_GAIN_DB)
    if gain_db <= 0:
        return 0.0
    scaled = np.clip(samples * 10 ** (gain_db / 20), -1.0, 32767 / 32768)
    with wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((scaled * 32768).astype(np.int16).tobytes())
    return float(gain_db)


def prepare_upload(in_path: str | Path, out_path: str | Path) -> tuple[Path, AudioCheck]:
    """Convert an upload to wav, normalize its gain, and validate it. Raises AudioRejected."""
    wav = convert_to_wav(in_path, out_path)
    normalize_gain(wav)
    return wav, check_audio(wav)


# ---------------------------------------------------------------------------
# Voice features (docs/SPEC.md step 2). Run on the anchor-phrase clip only.
# ---------------------------------------------------------------------------

PITCH_FLOOR = 75.0
PITCH_CEILING = 500.0
TRIM_DB_BELOW_MAX = 25.0
MIN_VOICED_S = 1.0
FEATURE_NAMES = ("f0_mean", "f0_sd", "jitter", "shimmer", "hnr", "duration_s")

REPEAT_MESSAGE = "Sorry, I couldn't hear your voice clearly. Please say the phrase again."


@dataclass
class VoiceFeatures:
    f0_mean: float     # Hz, voiced frames only
    f0_sd: float       # Hz, voiced frames only
    jitter: float      # local jitter, fraction (0.01 = 1%)
    shimmer: float     # local shimmer, fraction
    hnr: float         # mean harmonics-to-noise ratio, dB
    duration_s: float  # duration after trimming leading/trailing silence
    voiced_s: float    # seconds of voiced pitch frames (used for the 1 s check)

    def as_dict(self) -> dict[str, float]:
        return {name: getattr(self, name) for name in FEATURE_NAMES}


def _trim_silence(snd):
    """Cut leading/trailing frames whose intensity is > 25 dB below the clip maximum."""
    intensity = snd.to_intensity(minimum_pitch=PITCH_FLOOR)
    values = intensity.values[0]
    times = intensity.xs()
    loud = np.nonzero(values >= values.max() - TRIM_DB_BELOW_MAX)[0]
    if len(loud) == 0:
        return snd
    start, end = float(times[loud[0]]), float(times[loud[-1]])
    if end - start <= 0:
        return snd
    return snd.extract_part(from_time=start, to_time=end, preserve_times=False)


def extract_features(wav_path: str | Path) -> VoiceFeatures:
    """Compute voice features from a 16 kHz mono wav. Raises AudioRejected if unusable."""
    import parselmouth
    from parselmouth.praat import call

    snd = _trim_silence(parselmouth.Sound(str(wav_path)))

    pitch = snd.to_pitch(pitch_floor=PITCH_FLOOR, pitch_ceiling=PITCH_CEILING)
    f0 = pitch.selected_array["frequency"]
    voiced = f0[f0 > 0]
    voiced_s = len(voiced) * pitch.dt
    if voiced_s < MIN_VOICED_S:
        raise AudioRejected(f"only {voiced_s:.2f}s voiced (< {MIN_VOICED_S}s)", REPEAT_MESSAGE)

    pp = call(snd, "To PointProcess (periodic, cc)", PITCH_FLOOR, PITCH_CEILING)
    jitter = call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    shimmer = call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    harm = call(snd, "To Harmonicity (cc)", 0.01, PITCH_FLOOR, 0.1, 1.0)
    hnr = call(harm, "Get mean", 0, 0)

    feats = VoiceFeatures(
        f0_mean=float(np.mean(voiced)),
        f0_sd=float(np.std(voiced)),
        jitter=float(jitter),
        shimmer=float(shimmer),
        hnr=float(hnr),
        duration_s=float(snd.get_total_duration()),
        voiced_s=round(float(voiced_s), 3),
    )
    bad = [k for k, v in feats.as_dict().items() if not np.isfinite(v)]
    if bad:
        raise AudioRejected(f"feature(s) undefined: {', '.join(bad)}", REPEAT_MESSAGE)
    return feats
