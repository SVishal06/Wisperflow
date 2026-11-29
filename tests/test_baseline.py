"""Baseline / robust z / drift with synthetic numbers (docs/SPEC.md step 3)."""
import pytest

from app.baseline import BASELINE_N, build_baseline, evaluate, robust_z

# 5 baseline recordings. Each drift feature has median in the middle and raw MAD equal
# to its floor, so 1.4826 * MAD is the z denominator:
#   jitter  median 0.012, MAD 0.001 -> denom 0.0014826
#   shimmer median 0.050, MAD 0.005 -> denom 0.007413
#   hnr     median 21.0,  MAD 0.5   -> denom 0.7413
BASE = [
    {"jitter": 0.010, "shimmer": 0.040, "hnr": 20.0, "f0_mean": 190, "f0_sd": 18, "duration_s": 3.0},
    {"jitter": 0.011, "shimmer": 0.045, "hnr": 20.5, "f0_mean": 195, "f0_sd": 19, "duration_s": 3.1},
    {"jitter": 0.012, "shimmer": 0.050, "hnr": 21.0, "f0_mean": 200, "f0_sd": 20, "duration_s": 3.2},
    {"jitter": 0.013, "shimmer": 0.055, "hnr": 21.5, "f0_mean": 205, "f0_sd": 21, "duration_s": 3.3},
    {"jitter": 0.014, "shimmer": 0.060, "hnr": 22.0, "f0_mean": 210, "f0_sd": 22, "duration_s": 3.4},
]
NORMAL = dict(BASE[2])


def with_(**changes):
    return {**NORMAL, **changes}


@pytest.mark.parametrize("n_prior, progress", [(0, 1), (1, 2), (4, 5)])
def test_building_state_until_five_prior(n_prior, progress):
    r = evaluate(BASE[:n_prior], NORMAL)
    assert r.status == "building"
    assert r.progress == progress and r.progress_label == f"{progress}/5"
    assert r.z == {} and r.drift is False


def test_ready_after_five():
    r = evaluate(BASE, NORMAL)
    assert r.status == "ready" and r.progress == BASELINE_N
    assert all(abs(z) < 1e-9 for z in r.z.values())
    assert r.drift is False


def test_baseline_is_first_five_and_fixed():
    later = [with_(jitter=0.5, hnr=1.0)] * 10  # later recordings must not move the baseline
    assert build_baseline(BASE + later).median == build_baseline(BASE).median


def test_robust_z_values():
    r = evaluate(BASE, with_(jitter=0.016, shimmer=0.070, hnr=19.0))
    assert r.z["jitter"] == pytest.approx(0.004 / (1.4826 * 0.001))   # +2.70
    assert r.z["shimmer"] == pytest.approx(0.020 / (1.4826 * 0.005))  # +2.70
    assert r.z["hnr"] == pytest.approx(-2.0 / (1.4826 * 0.5))         # -2.70
    assert r.z["f0_mean"] == pytest.approx(0.0)


def test_mad_floor_applies_when_baseline_is_constant():
    flat = [dict(NORMAL)] * 5  # raw MAD = 0 for every feature
    r = evaluate(flat, with_(jitter=0.013, hnr=20.0, f0_mean=204))
    assert r.z["jitter"] == pytest.approx(0.001 / (1.4826 * 0.001))
    assert r.z["hnr"] == pytest.approx(-1.0 / (1.4826 * 0.5))
    assert r.z["f0_mean"] == pytest.approx(4.0 / (1.4826 * 2.0))


def test_floor_not_used_when_mad_is_larger():
    assert robust_z(13.0, 10.0, mad=1.0, floor=0.5) == pytest.approx(3.0 / 1.4826)


def test_drift_needs_two_features_on_worse_side():
    r = evaluate(BASE, with_(jitter=0.016, hnr=19.0))
    assert r.drift is True
    assert set(r.drift_features) == {"jitter", "hnr"}


def test_one_feature_is_not_drift():
    r = evaluate(BASE, with_(jitter=0.016))
    assert r.drift is False and set(r.drift_features) == {"jitter"}


def test_better_direction_does_not_count():
    # jitter/shimmer DOWN and HNR UP are improvements, even with |z| > 2
    r = evaluate(BASE, with_(jitter=0.008, shimmer=0.030, hnr=23.0))
    assert r.z["jitter"] < -2 and r.z["shimmer"] < -2 and r.z["hnr"] > 2
    assert r.drift is False and r.drift_features == {}


def test_f0_and_duration_never_count():
    r = evaluate(BASE, with_(f0_mean=300, f0_sd=60, duration_s=9.0, jitter=0.016))
    assert r.z["f0_mean"] > 2 and r.z["f0_sd"] > 2
    assert r.drift is False


def test_threshold_is_strictly_greater_than_two():
    exactly_two = 0.012 + 2 * 1.4826 * 0.001
    r = evaluate(BASE, with_(jitter=exactly_two, shimmer=0.050 + 2 * 1.4826 * 0.005))
    assert r.drift is False


def test_all_three_worse():
    r = evaluate(BASE, with_(jitter=0.02, shimmer=0.08, hnr=18.0))
    assert r.drift is True and len(r.drift_features) == 3
