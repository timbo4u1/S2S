"""
Versioned regression tests for detector revision 6B.5
(s2s_physics_v1_4_3 / PhysicsEngineV143, detector_revision "6b.4",
adapter column_detect_v1_4_3).

Covers the 6B.5 remediation surface only:
  - intra_window_splice v4: trajectory-continuity gate, ambiguity
    NOT_ASSESSED, genuine-splice preservation
  - inheritance: pointwise_jerk (v3) and all other laws identical
    to frozen 6b.3/6b.2
  - adapter v1.4.3: engine selection + coexistence
  - evaluation-harness aggregation: fail-closed subject/session
    counters (the 6B.4 overwritten-counter bug class)
"""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "detector_validity_6b5"))

from s2s_standard_v1_3.s2s_physics_v1_4_1 import (
    PhysicsEngineV141, check_intra_window_splice_v3)
from s2s_standard_v1_3.s2s_physics_v1_4_2 import (
    PhysicsEngineV142, check_pointwise_spike_v3,
    DETECTOR_REVISION as REV142)
from s2s_standard_v1_3.s2s_physics_v1_4_3 import (
    PhysicsEngineV143, check_intra_window_splice_v4,
    check_pointwise_spike_v3 as check_pw_v143,
    DETECTOR_REVISION)
from subject_agg import SubjectAggregator, AggregationError

FS = 100.0
N = 256


def _imu_at(accel, gyro=None, fs=FS, t0_ns=0):
    n = len(accel)
    dt = int(round(1e9 / fs))
    return {
        "timestamps_ns": [t0_ns + i * dt for i in range(n)],
        "accel": np.asarray(accel, float).tolist(),
        "gyro": (np.asarray(gyro, float).tolist() if gyro is not None
                 else [[0.0, 0.0, 0.0]] * n),
    }


def _motion(n=N, fs=FS, seed=0, amp=1.0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    acc = np.stack([
        amp * np.sin(2 * np.pi * 0.7 * t) + rng.normal(0, 0.05, n),
        amp * np.cos(2 * np.pi * 0.5 * t) + rng.normal(0, 0.05, n),
        9.81 + 0.3 * np.sin(2 * np.pi * 1.1 * t)
        + rng.normal(0, 0.05, n)], axis=1)
    gyr = np.stack([
        0.4 * np.sin(2 * np.pi * 0.7 * t),
        np.zeros(n), np.zeros(n)], axis=1)
    return acc, gyr


def _splice_window(seed=3):
    """Window whose second half is an independent motion segment —
    a genuine recording splice."""
    rng = np.random.default_rng(seed)
    acc, _ = _motion()
    t = np.arange(N) / FS
    acc[N // 2:] = np.stack([
        np.sin(2 * np.pi * 1.9 * t[N // 2:] + 1.0)
        + rng.normal(0, 0.05, N - N // 2),
        np.cos(2 * np.pi * 2.3 * t[N // 2:])
        + rng.normal(0, 0.05, N - N // 2),
        9.81 + 0.5 * np.sin(2 * np.pi * 0.4 * t[N // 2:])
        + rng.normal(0, 0.05, N - N // 2)], axis=1)
    return acc


def _cert(engine_cls, imu):
    return engine_cls().certify(
        imu_raw=imu, segment="waist", device_id="t",
        session_id="s", source_type="HIL_BIOLOGICAL")


# ---------------------------------------------------------------------------
# Revision / versioning
# ---------------------------------------------------------------------------

def test_detector_revision_6b4():
    assert DETECTOR_REVISION == "6b.4"
    assert REV142 == "6b.3"


def test_v143_engine_class_distinct():
    assert PhysicsEngineV143 is not PhysicsEngineV142
    assert PhysicsEngineV143.__name__ != PhysicsEngineV142.__name__


# ---------------------------------------------------------------------------
# Splice v4 — transition vs discontinuity
# ---------------------------------------------------------------------------

def test_splice_v4_genuine_splice_fails():
    acc = _splice_window()
    ok, conf, d = check_intra_window_splice_v4(_imu_at(acc))
    assert ok is False
    assert d["violation"].startswith("STATISTICAL_SPLICE")


def test_splice_v4_smooth_motion_passes_or_na():
    acc, gyr = _motion()
    ok, conf, d = check_intra_window_splice_v4(_imu_at(acc, gyr))
    assert ok is not False  # PASS or NOT_ASSESSED, never FAIL


def test_splice_v4_insufficient_data_na():
    acc, _ = _motion(n=64)
    ok, conf, d = check_intra_window_splice_v4(_imu_at(acc))
    assert ok is None
    assert d.get("skip") == "INSUFFICIENT_DATA"


def test_splice_v4_vs_v3_parity_on_clean():
    """On unremarkable motion v4 must not introduce NEW failures
    relative to v3 (regression guard)."""
    for seed in range(5):
        acc, gyr = _motion(seed=seed)
        imu = _imu_at(acc, gyr)
        o3 = check_intra_window_splice_v3(imu)[0]
        o4 = check_intra_window_splice_v4(imu)[0]
        assert o4 is not False or o3 is False


def test_splice_v4_deterministic():
    acc = _splice_window()
    imu = _imu_at(acc)
    a = check_intra_window_splice_v4(imu)
    b = check_intra_window_splice_v4(imu)
    assert a[0] == b[0] and a[2].get("score") == b[2].get("score")


def test_splice_v4_full_engine_detects_splice():
    acc = _splice_window()
    _, gyr = _motion()
    r = _cert(PhysicsEngineV143, _imu_at(acc, gyr))
    assert r["law_statuses"].get("intra_window_splice") == "FAIL"


# ---------------------------------------------------------------------------
# pointwise_jerk parity with frozen 6b.3 (byte-for-byte behavior)
# ---------------------------------------------------------------------------

def test_pointwise_jerk_v143_is_v3_function():
    """6B.5 must not alter pointwise_jerk — same function object."""
    assert check_pw_v143 is check_pointwise_spike_v3


def test_pointwise_jerk_behavior_parity():
    for seed in range(4):
        acc, gyr = _motion(seed=seed)
        acc[100, 0] += 30.0  # isolated severe spike
        imu = _imu_at(acc, gyr)
        o_a = check_pointwise_spike_v3(imu)
        o_b = check_pw_v143(imu)
        assert o_a[0] == o_b[0] == False  # noqa: E712


# ---------------------------------------------------------------------------
# Adapter v1.4.3
# ---------------------------------------------------------------------------

def test_adapter_v143_selects_v143(tmp_path):
    from s2s_standard_v1_3.adapters.column_detect_v1_4_3 import (
        certify_file)
    acc, gyr = _motion()
    p = tmp_path / "sig.csv"
    p.write_text(
        "time,acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z\n"
        + "\n".join(
            f"{i*0.01},{a[0]},{a[1]},{a[2]},{g[0]},{g[1]},{g[2]}"
            for i, (a, g) in enumerate(zip(acc, gyr))))
    r = certify_file(str(p), segment="waist",
                     accel_columns=[1, 2, 3], gyro_columns=[4, 5, 6],
                     accel_unit="m/s^2", gyro_unit="rad/s",
                     engine_version="v1.4.3")
    assert r.get("engine_version") == "v1.4.3"


def test_adapter_v143_rejects_unknown_version(tmp_path):
    from s2s_standard_v1_3.adapters.column_detect_v1_4_3 import (
        certify_file)
    p = tmp_path / "sig.csv"
    p.write_text("acc_x,acc_y,acc_z\n1,2,3\n")
    r = certify_file(str(p), engine_version="v9.9")
    assert "error" in r


def test_adapter_v142_still_selectable(tmp_path):
    from s2s_standard_v1_3.adapters.column_detect_v1_4_3 import (
        certify_file)
    acc, gyr = _motion()
    p = tmp_path / "sig.csv"
    p.write_text(
        "time,acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z\n"
        + "\n".join(
            f"{i*0.01},{a[0]},{a[1]},{a[2]},{g[0]},{g[1]},{g[2]}"
            for i, (a, g) in enumerate(zip(acc, gyr))))
    r = certify_file(str(p), segment="waist",
                     accel_columns=[1, 2, 3], gyro_columns=[4, 5, 6],
                     accel_unit="m/s^2", gyro_unit="rad/s",
                     engine_version="v1.4.2")
    assert r.get("engine_version") == "v1.4.2"


# ---------------------------------------------------------------------------
# Evaluation-harness aggregation (6B.4 bug class)
# ---------------------------------------------------------------------------

def test_agg_accumulates_across_sessions():
    agg = SubjectAggregator()
    agg.add_window("S1", "sessA", True)
    agg.add_window("S1", "sessA", False)
    agg.add_window("S1", "sessB", True)
    agg.add_window("S1", "sessB", True)
    agg.add_window("S2", "sessA", False)
    out = agg.finalize()
    assert out["S1"]["windows"] == 4
    assert out["S1"]["deteriorated"] == 3
    assert out["S1"]["frr"] == pytest.approx(0.75)
    assert out["S2"]["frr"] == pytest.approx(0.0)


def test_agg_duplicate_session_fails_closed():
    agg = SubjectAggregator()
    agg.add_session("S1", "sessA", detected=1, total=4)
    with pytest.raises(AggregationError):
        agg.add_session("S1", "sessA", detected=2, total=4)


def test_agg_session_order_invariant():
    def build(order):
        agg = SubjectAggregator()
        for sess, det, tot in order:
            agg.add_session("S1", sess, det, tot)
        return agg.finalize()["S1"]
    a = [("s1", 1, 10), ("s2", 2, 10), ("s3", 0, 10)]
    b = [("s3", 0, 10), ("s1", 1, 10), ("s2", 2, 10)]
    assert build(a) == build(b)


def test_agg_subject_order_invariant():
    agg1, agg2 = SubjectAggregator(), SubjectAggregator()
    agg1.add_session("A", "s", 1, 2)
    agg1.add_session("B", "s", 3, 4)
    agg2.add_session("B", "s", 3, 4)
    agg2.add_session("A", "s", 1, 2)
    assert agg1.finalize() == agg2.finalize()


def test_agg_missing_expected_session_fails():
    agg = SubjectAggregator()
    agg.expect_session("S1", "sessA", min_windows=5)
    agg.add_window("S1", "sessA", False)
    with pytest.raises(AggregationError):
        agg.finalize()


def test_agg_inconsistent_counters_fail():
    agg = SubjectAggregator()
    with pytest.raises(AggregationError):
        agg.add_session("S1", "s", detected=5, total=3)
    with pytest.raises(AggregationError):
        agg.add_window("S1", "s", "yes")


def test_agg_finalize_idempotent():
    agg = SubjectAggregator()
    agg.add_window("S1", "s", True)
    r1 = agg.finalize()
    r2 = agg.finalize()
    assert r1 is r2
    with pytest.raises(AggregationError):
        agg.add_window("S1", "s", False)


def test_agg_repeated_execution_identical():
    def run():
        agg = SubjectAggregator()
        for i in range(3):
            agg.add_window("S1", f"sess{i}", i % 2 == 0)
            agg.add_window("S2", f"sess{i}", False)
        return agg.finalize()
    assert run() == run()
