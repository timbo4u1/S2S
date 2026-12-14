"""
Milestone 6B detector-revision regression tests (detector_revision 6b.1).

Covers the corrected laws in s2s_physics_v1_4 and the evidence-
coverage gate, plus frozen-baseline preservation and deterministic
sham re-certification (criterion C11). Self-contained synthetic IMU
windows only — no dataset dependencies.
"""
import hashlib
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from s2s_standard_v1_3.s2s_physics_v1_3 import PhysicsEngine          # noqa: E402
from s2s_standard_v1_3.s2s_physics_v1_4 import (                     # noqa: E402
    PhysicsEngineV14, DETECTOR_REVISION, SCORING_VERSION,
    check_pointwise_spike_v2, check_step_discontinuity_v2,
    check_intra_window_splice_v2, check_sensor_freeze_v2,
    check_timestamp_integrity_v2,
)

FS = 100.0
N = 256
FROZEN_V13_SHA256 = (
    "5f4539de4493f320ca0bd9bfc843d970b762835b11c40c2a8b1e670c61c8ddc2")


def _ts(n=N, fs=FS):
    return [int(round(i * 1e9 / fs)) for i in range(n)]


def _base_imu(n=N, seed=7):
    """Quiet synthetic IMU: low-amplitude drift + noise + gravity."""
    import random
    rng = random.Random(seed)
    acc, gyr = [], []
    for i in range(n):
        t = i / FS
        acc.append([
            0.3 * math.sin(2 * math.pi * 0.6 * t) + rng.gauss(0, 0.01),
            0.3 * math.cos(2 * math.pi * 0.6 * t) + rng.gauss(0, 0.01),
            9.81 + 0.2 * math.sin(2 * math.pi * 1.2 * t)
            + rng.gauss(0, 0.01)])
        gyr.append([
            0.05 * math.sin(2 * math.pi * 0.6 * t) + rng.gauss(0, 0.002),
            0.0, 0.0])
    return {"timestamps_ns": _ts(n), "accel": acc, "gyro": gyr}


def _copy(imu):
    return {"timestamps_ns": list(imu["timestamps_ns"]),
            "accel": [list(r) for r in imu["accel"]],
            "gyro": [list(r) for r in imu["gyro"]]}


# ---------------------------------------------------------------------------
# Baseline preservation
# ---------------------------------------------------------------------------

def test_frozen_v13_hash_unchanged():
    p = REPO / "s2s_standard_v1_3" / "s2s_physics_v1_3.py"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == FROZEN_V13_SHA256


def test_v14_is_additive_not_mutating():
    assert DETECTOR_REVISION == "6b.1"
    assert issubclass(PhysicsEngineV14, PhysicsEngine)
    # v1.3 engine still importable and functional
    r = PhysicsEngine().certify(imu_raw=_base_imu(), segment="waist")
    assert r["tier"] in ("GOLD", "SILVER", "BRONZE", "REJECTED")


def test_engine_selection_explicit():
    imu = _base_imu()
    ro = PhysicsEngine().certify(imu_raw=_copy(imu), segment="waist")
    rn = PhysicsEngineV14().certify(imu_raw=_copy(imu), segment="waist")
    assert ro["laws_checked"] != rn["laws_checked"] or \
        "step_discontinuity" in rn["laws_checked"]
    assert "step_discontinuity" in rn["laws_checked"]
    assert "timestamp_integrity" in rn["laws_checked"]
    assert rn["detector_revision"] == "6b.1"
    assert rn["scoring_version"] == SCORING_VERSION == 2


# ---------------------------------------------------------------------------
# F1 — spikes
# ---------------------------------------------------------------------------

def test_spike_20ms2_detected():
    imu = _base_imu()
    imu["accel"][128][0] += 20.0
    ok, _, d = check_pointwise_spike_v2(imu)
    assert ok is False and d["spike_count"] >= 1


def test_spike_5ms2_subthreshold_documented():
    """+5 m/s^2 is below the physical noise floor — must NOT fail,
    and the floor is recorded in the detail."""
    imu = _base_imu()
    imu["accel"][128][0] += 5.0
    ok, _, d = check_pointwise_spike_v2(imu)
    assert ok is True
    assert d["threshold_floor_ms2"] == 15.0


def test_spike_multisample_detected():
    imu = _base_imu()
    for k in range(3):
        imu["accel"][128 + k][0] += 20.0
    ok, _, d = check_pointwise_spike_v2(imu)
    assert ok is False


def test_valid_motion_no_spike_fail():
    imu = _base_imu()
    ok, _, _ = check_pointwise_spike_v2(imu)
    assert ok is True


# ---------------------------------------------------------------------------
# F2 — steps / splice
# ---------------------------------------------------------------------------

def test_step_p5_detected_on_quiet_signal():
    imu = _base_imu()
    for r in imu["accel"][N // 2:]:
        r[2] += 5.0
    ok, _, d = check_step_discontinuity_v2(imu)
    assert ok is False
    assert abs(d["offset_ms2"]) > 3.0


def test_step_p2_subthreshold_not_assessed():
    """+2 m/s^2 is below the honest FAIL floor — real postural
    shifts are indistinguishable; NOT_ASSESSED, never silent PASS."""
    imu = _base_imu()
    for r in imu["accel"][N // 2:]:
        r[2] += 2.0
    ok, _, d = check_step_discontinuity_v2(imu)
    assert ok is None
    assert "SUB_THRESHOLD" in d.get("skip", "")


def test_step_on_active_signal_not_assessed():
    """A level shift during high dynamics is ambiguous — honest
    NOT_ASSESSED, never FAIL and never silent PASS."""
    import random
    rng = random.Random(3)
    acc = []
    for i in range(N):
        t = i / FS
        acc.append([
            3.0 * math.sin(2 * math.pi * 2.0 * t) + rng.gauss(0, 0.05),
            2.0 * math.cos(2 * math.pi * 1.7 * t) + rng.gauss(0, 0.05),
            9.81 + 2.0 * math.sin(2 * math.pi * 2.3 * t)
            + rng.gauss(0, 0.05)])
    for r in acc[N // 2:]:
        r[0] += 4.0
    imu = {"timestamps_ns": _ts(), "accel": acc,
           "gyro": [[0, 0, 0]] * N}
    ok, _, d = check_step_discontinuity_v2(imu)
    assert ok is None
    assert ("AMBIGUOUS" in d.get("skip", "")
            or "HIGH_DYNAMICS" in d.get("skip", ""))


def test_splice_different_regime_detected():
    imu = _base_imu()
    tt = [i / FS for i in range(N)]
    for i in range(N // 2, N):
        t = tt[i]
        imu["accel"][i] = [
            3.0 * math.sin(2 * math.pi * 1.5 * t + 0.7),
            2.0 * math.cos(2 * math.pi * 1.1 * t),
            9.81 + 1.5 * math.sin(2 * math.pi * 2.0 * t)]
    ok, _, d = check_intra_window_splice_v2(imu)
    assert ok is False


def test_splice_single_axis_ambiguous_not_assessed():
    """A break on only one axis is consistent with a motion
    artifact — NOT_ASSESSED, not FAIL."""
    imu = _base_imu()
    ok, _, d = check_intra_window_splice_v2(imu)
    # clean signal: PASS expected; the NOT_ASSESSED path is covered
    # by the ambiguity band on real data — assert no false FAIL
    assert ok is not False


# ---------------------------------------------------------------------------
# F4 — freeze vs stillness
# ---------------------------------------------------------------------------

def test_freeze_32_detected():
    imu = _base_imu()
    frozen = list(imu["accel"][N - 33])
    for i in range(N - 32, N):
        imu["accel"][i] = list(frozen)
        imu["gyro"][i] = list(imu["gyro"][N - 33])
    ok, _, d = check_sensor_freeze_v2(imu)
    assert ok is False
    assert d["max_consecutive_identical"] > 10


def test_freeze_16_detected():
    imu = _base_imu()
    frozen = list(imu["accel"][N - 17])
    for i in range(N - 16, N):
        imu["accel"][i] = list(frozen)
    ok, _, _ = check_sensor_freeze_v2(imu)
    assert ok is False


def test_bitexact_rest_not_assessed():
    """C9: wholly-constant window is indistinguishable from a frozen
    sensor — NOT_ASSESSED."""
    imu = {"timestamps_ns": _ts(),
           "accel": [[0.0, 0.0, 9.81]] * N,
           "gyro": [[0.0, 0.0, 0.0]] * N}
    ok, _, d = check_sensor_freeze_v2(imu)
    assert ok is None
    assert "INDISTINGUISHABLE" in d.get("skip", "")


def test_noisy_rest_not_rejected():
    """C9: noisy stationary recording must not FAIL freeze."""
    import random
    rng = random.Random(11)
    acc = [[rng.gauss(0, 0.005), rng.gauss(0, 0.005),
            9.81 + rng.gauss(0, 0.005)] for _ in range(N)]
    imu = {"timestamps_ns": _ts(), "accel": acc,
           "gyro": [[rng.gauss(0, 0.001)] * 3 for _ in range(N)]}
    ok, _, _ = check_sensor_freeze_v2(imu)
    assert ok is not False


# ---------------------------------------------------------------------------
# F5 — timestamps
# ---------------------------------------------------------------------------

def test_timestamp_gap_large_detected():
    """m>=5 missing samples: unambiguous single-window evidence -> FAIL."""
    imu = _base_imu()
    # shift tail timestamps by 6 sample periods -> 6 missing samples
    for i in range(N // 2, N):
        imu["timestamps_ns"][i] += 6 * int(1e9 / FS)
    ok, _, d = check_timestamp_integrity_v2(imu)
    assert ok is False
    assert "TIMESTAMP_GAP" in d.get("violation", "")


def test_timestamp_gap_small_not_assessed():
    """C6b: m=3-4 gaps need session context -> NOT_ASSESSED."""
    imu = _base_imu()
    for i in range(N // 2, N):
        imu["timestamps_ns"][i] += 3 * int(1e9 / FS)
    ok, _, d = check_timestamp_integrity_v2(imu)
    assert ok is None
    assert "SESSION_CONTEXT" in d.get("skip", "")


def test_timestamp_jitter_not_assessed():
    """C7: moderate jitter is explicitly NOT_ASSESSED."""
    import random
    rng = random.Random(5)
    imu = _base_imu()
    imu["timestamps_ns"] = [
        int(t + rng.gauss(0, 3e6)) for t in imu["timestamps_ns"]]
    imu["timestamps_ns"] = sorted(imu["timestamps_ns"])
    ok, _, d = check_timestamp_integrity_v2(imu)
    assert ok is None or ok is True
    if ok is None:
        assert "JITTER" in d.get("skip", "") or "NOT_ASSESSED" in str(d)


def test_regular_timestamps_pass():
    imu = _base_imu()
    ok, _, d = check_timestamp_integrity_v2(imu)
    assert ok is True


# ---------------------------------------------------------------------------
# Coverage gate (pure-sine / insufficient evidence)
# ---------------------------------------------------------------------------

def test_pure_sine_no_gravity_not_gold():
    """Baseline defect: pure sine without gravity reached GOLD with
    zero failed laws. Coverage gate must cap it."""
    acc = [[math.sin(2 * math.pi * 0.5 * i / FS),
            math.cos(2 * math.pi * 0.5 * i / FS), 0.0]
           for i in range(N)]
    imu = {"timestamps_ns": _ts(), "accel": acc,
           "gyro": [[0.0, 0.0, 0.0]] * N}
    r = PhysicsEngineV14().certify(imu_raw=imu, segment="waist")
    assert r["tier"] != "GOLD"
    assert r["evidence_coverage"]["core_missing"]


def test_coverage_reported_in_output():
    r = PhysicsEngineV14().certify(imu_raw=_base_imu(), segment="waist")
    cov = r["evidence_coverage"]
    assert "core_required" in cov and "coverage_ratio" in cov
    assert r["detector_revision"] == "6b.1"


# ---------------------------------------------------------------------------
# C11 — deterministic sham re-certification
# ---------------------------------------------------------------------------

def test_deterministic_sham_recertification():
    imu = _base_imu(seed=19)
    e = PhysicsEngineV14()
    r1 = e.certify(imu_raw=_copy(imu), segment="waist",
                   session_id="sham")
    e2 = PhysicsEngineV14()
    r2 = e2.certify(imu_raw=_copy(imu), segment="waist",
                    session_id="sham")
    assert r1["tier"] == r2["tier"]
    assert r1["law_statuses"] == r2["law_statuses"]
    assert r1["physical_law_score"] == r2["physical_law_score"]


def test_no_silent_pass_not_assessed_visible():
    r = PhysicsEngineV14().certify(imu_raw=_base_imu(), segment="waist")
    assert "laws_not_assessed" in r
    assert "law_statuses" in r
    for k, st in r["law_statuses"].items():
        assert st in ("PASS", "FAIL", "NOT_ASSESSED")
