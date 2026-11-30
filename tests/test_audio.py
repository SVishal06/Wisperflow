import subprocess
import wave

import pytest

from app.audio import AudioRejected, find_ffmpeg, prepare_upload


def make_clip(path, seconds, source="tone"):
    """Generate a test clip with ffmpeg. 'tone' = voice-like 150 Hz buzz,
    'quiet_tone' = the same buzz with a peak near -30 dBFS, 'silence' = near-silent."""
    if source == "tone":
        lavfi = f"sine=frequency=150:duration={seconds},volume=0.5"
    elif source == "quiet_tone":
        lavfi = f"sine=frequency=150:duration={seconds},volume=0.25"
    else:
        lavfi = f"anoisesrc=amplitude=0.0005:duration={seconds}"
    codec = {".webm": ["-c:a", "libopus"], ".ogg": ["-c:a", "libopus"], ".m4a": ["-c:a", "aac"]}
    cmd = [find_ffmpeg(), "-y", "-loglevel", "error", "-f", "lavfi", "-i", lavfi,
           "-ar", "48000", "-ac", "2", *codec.get(path.suffix, []), str(path)]
    subprocess.run(cmd, check=True)
    return path


@pytest.mark.parametrize("ext", [".webm", ".ogg", ".m4a"])
def test_converts_to_16k_mono_wav(tmp_path, ext):
    src = make_clip(tmp_path / f"in{ext}", 3)
    wav, info = prepare_upload(src, tmp_path / "out.wav")
    with wave.open(str(wav)) as w:
        assert w.getframerate() == 16000
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
    assert 2.8 <= info.duration_s <= 3.2
    assert info.sound_fraction > 0.9


def test_rejects_short_clip(tmp_path):
    src = make_clip(tmp_path / "short.webm", 1)
    with pytest.raises(AudioRejected) as e:
        prepare_upload(src, tmp_path / "out.wav")
    assert "too short" in e.value.reason
    assert "try" in e.value.user_message.lower()


def test_rejects_silent_clip(tmp_path):
    src = make_clip(tmp_path / "quiet.webm", 3, source="silence")
    with pytest.raises(AudioRejected) as e:
        prepare_upload(src, tmp_path / "out.wav")
    assert "silent" in e.value.reason


def test_quiet_voice_is_boosted_and_accepted(tmp_path):
    # Quiet phone mic (peak ~-30 dBFS, like the real samples): boosted to ~-3 dBFS.
    src = make_clip(tmp_path / "quiet_voice.wav", 3, source="quiet_tone")
    _, info = prepare_upload(src, tmp_path / "out.wav")
    assert info.sound_fraction > 0.9
    assert info.peak_dbfs > -6


def test_rejects_garbage_file(tmp_path):
    src = tmp_path / "bad.webm"
    src.write_bytes(b"not audio at all")
    with pytest.raises(AudioRejected):
        prepare_upload(src, tmp_path / "out.wav")
