"""Per-patient voice baseline and drift detection (docs/SPEC.md step 3).

Prototype thresholds, not clinically validated.

The baseline is the patient's FIRST N valid anchor recordings, fixed (not rolling):
it stands for the "dry" state after discharge. Later recordings are compared to it
with robust z-scores.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

BASELINE_N = 5
MAD_SCALE = 1.4826
Z_THRESHOLD = 2.0

# MAD floors stop a very consistent baseline from turning tiny changes into huge z-scores.
MAD_FLOORS = {"jitter": 0.001, "shimmer": 0.005, "hnr": 0.5, "f0_mean": 2.0, "f0_sd": 2.0}

# Features that count toward drift, and which sign of z is "worse".
DRIFT_DIRECTIONS = {"jitter": +1, "shimmer": +1, "hnr": -1}
MIN_DRIFT_FEATURES = 2

Features = Mapping[str, float]


@dataclass
class Baseline:
    median: dict[str, float]
    mad: dict[str, float]  # raw MAD (before the floor is applied)


@dataclass
class VoiceResult:
    status: str                    # "building" or "ready"
    progress: int                  # baseline recordings collected so far (k of BASELINE_N)
    z: dict[str, float] = field(default_factory=dict)        # empty while building
    drift: bool = False
    drift_features: dict[str, float] = field(default_factory=dict)  # feature -> z, worse side

    @property
    def progress_label(self) -> str:
        return f"{self.progress}/{BASELINE_N}"


def build_baseline(recordings: Sequence[Features]) -> Baseline:
    """Median and MAD per feature over the first BASELINE_N recordings."""
    if len(recordings) < BASELINE_N:
        raise ValueError(f"need {BASELINE_N} recordings, got {len(recordings)}")
    first = recordings[:BASELINE_N]
    median, mad = {}, {}
    for name in MAD_FLOORS:
        x = np.array([float(r[name]) for r in first])
        med = float(np.median(x))
        median[name] = med
        mad[name] = float(np.median(np.abs(x - med)))
    return Baseline(median=median, mad=mad)


def robust_z(value: float, median: float, mad: float, floor: float) -> float:
    return (value - median) / (MAD_SCALE * max(mad, floor))


def zscores(baseline: Baseline, current: Features) -> dict[str, float]:
    return {
        name: robust_z(float(current[name]), baseline.median[name], baseline.mad[name], floor)
        for name, floor in MAD_FLOORS.items()
    }


def evaluate(prior: Sequence[Features], current: Features) -> VoiceResult:
    """Compare `current` with the baseline built from `prior` valid anchor recordings
    (oldest first, not including `current`).

    While fewer than BASELINE_N prior recordings exist, `current` itself becomes a
    baseline recording: status "building", progress = its position (1..N), no z-scores.
    """
    if len(prior) < BASELINE_N:
        return VoiceResult(status="building", progress=len(prior) + 1)

    z = zscores(build_baseline(prior), current)
    worse = {
        name: z[name] for name, sign in DRIFT_DIRECTIONS.items()
        if sign * z[name] > Z_THRESHOLD
    }
    return VoiceResult(
        status="ready",
        progress=BASELINE_N,
        z=z,
        drift=len(worse) >= MIN_DRIFT_FEATURES,
        drift_features=worse,
    )
