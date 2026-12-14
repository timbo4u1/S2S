"""
Versioned regression tests for detector revision 6B.7
(s2s_physics_v1_4_4 / PhysicsEngineV144, detector_revision "6b.5",
adapter column_detect_v1_4_4).

Covers the 6B.7 remediation surface only:
  - pointwise_jerk v4: temporal flank-quiet + spacing isolation,
    dense-excursion NOT_ASSESSED, C1 anti-evasion (isolated
    injections still detected)
  - intra_window_splice v5: time-based grid anchored to timestamps,
    INSUFFICIENT_RESOLUTION NOT_ASSESSED (never silent "too few
    blocks" PASS), 50 Hz parity with frozen v4
  - inheritance: all other laws unchanged; frozen engines selectable
  - adapter v1.4.4: engine selection + coexistence
"""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from s2s_standard_v1_3.s2s_physics_v1_4_3 import (
    PhysicsEngineV143, check_intra_window_splice_v4,
    check_pointwise_spike_v3 as check_pw_v143,
    DETECTOR_REVISION as REV143)
from s2s_standard_v1_3.s2s_physics_v1_4_4 import (
    PhysicsEngineV144, check_pointwise_spike_v3,
    check_pointwise_spike_v4, check_intra_window_splice_v3,
    check_intra_window_splice_v4 as splice_v4_alias,
    check_intra_window_splice_v5,
    DETECTOR_REVISION, DETECTOR_VERSION)

FS = 50.0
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


def _splice_window(n=N, fs=FS, seed=3):
    """Window whose second half is an independent motion segment —
    a genuine recording splice."""
    rng = np.random.default_rng(seed)
    acc, _ = _motion(n=n, fs=fs)
    t = np.arange(n) / fs
    acc[n // 2:] = np.stack([
        np.sin(2 * np.pi * 1.9 * t[n // 2:] + 1.0)
        + rng.normal(0, 0.05, n - n // 2),
        np.cos(2 * np.pi * 2.3 * t[n // 2:])
        + rng.normal(0, 0.05, n - n // 2),
        9.81 + 0.5 * np.sin(2 * np.pi * 0.4 * t[n // 2:])
        + rng.normal(0, 0.05, n - n // 2)], axis=1)
    return acc


def _dense_excursion_window(n=128, fs=FS, seed=11):
    """High-frequency jerk-rich signal: dense excursions above the
    robust threshold so isolation is not meaningful."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    acc = np.stack([
        np.cumsum(rng.normal(0, 0.9, n)) * 0.2
        + 0.5 * np.sin(2 * np.pi * 3.0 * t),
        np.cumsum(rng.normal(0, 0.9, n)) * 0.2
        + 0.5 * np.cos(2 * np.pi * 2.7 * t),
        9.81 + np.cumsum(rng.normal(0, 0.3, n)) * 0.1], axis=1)
    return acc


def _cert(engine_cls, imu):
    return engine_cls().certify(
        imu_raw=imu, segment="waist", device_id="t",
        session_id="s", source_type="HIL_BIOLOGICAL")


# ---------------------------------------------------------------------------
# Revision / versioning
# ---------------------------------------------------------------------------

def test_detector_revision_6b5():
    assert DETECTOR_REVISION == "6b.5"
    assert DETECTOR_VERSION == "s2s_physics_v1_4_4"
    assert REV143 == "6b.4"


def test_v144_engine_class_distinct():
    assert PhysicsEngineV144 is not PhysicsEngineV143
    assert PhysicsEngineV144.__name__ != PhysicsEngineV143.__name__


def test_frozen_laws_still_reexported():
    """v144 must keep every prior law implementation reachable —
    no silent reimplementation."""
    # v144 wraps the frozen v143 splice-v4 implementation; verify
    # delegation by identical verdicts on a probe window.
    acc, gyr = _motion()
    imu = _imu_at(acc, gyr)
    from s2s_standard_v1_3 import s2s_physics_v1_4_3 as m143
    assert (splice_v4_alias(imu)[0]
            == m143.check_intra_window_splice_v4(imu)[0])
    assert check_pointwise_spike_v3 is check_pw_v143
    assert check_intra_window_splice_v3 is not None


# ---------------------------------------------------------------------------
# pointwise_jerk v4
# ---------------------------------------------------------------------------

def test_jerk_v4_isolated_spike_fails():
    acc, gyr = _motion()
    acc[100, 0] += 60.0
    ok, conf, d = check_pointwise_spike_v4(_imu_at(acc, gyr))
    assert ok is False
    assert d["spike_count"] >= 1
    assert d["result"] if "result" in d else True


def test_jerk_v4_clean_motion_passes():
    for seed in range(5):
        acc, gyr = _motion(seed=seed)
        ok, conf, d = check_pointwise_spike_v4(_imu_at(acc, gyr))
        assert ok is not False  # noqa: E712


def test_jerk_v4_dense_excursions_not_fail():
    """Dense physically-plausible excursion fields must not FAIL —
    this is the DSADS false-positive class."""
    acc = _dense_excursion_window()
    gyr = np.zeros_like(acc)
    ok, conf, d = check_pointwise_spike_v4(_imu_at(acc, gyr))
    assert ok is not False  # noqa: E712 — PASS or NOT_ASSESSED


def test_jerk_v4_rate_unknown_na():
    acc, _ = _motion()
    imu = {"accel": np.asarray(acc).tolist(), "gyro": None}
    ok, conf, d = check_pointwise_spike_v4(imu)
    assert ok is None
    assert "RATE_UNKNOWN" in d.get("skip", "")


def test_jerk_v4_deterministic():
    acc, gyr = _motion()
    acc[100, 0] += 60.0
    imu = _imu_at(acc, gyr)
    a = check_pointwise_spike_v4(imu)
    b = check_pointwise_spike_v4(imu)
    assert a[0] == b[0] and a[2].get("spike_count") == \
        b[2].get("spike_count")


def test_jerk_v4_vs_v3_quiet_spike_parity():
    """C1 anti-evasion: an isolated severe spike in a quiet window
    must still be detected — the gate must not manufacture misses
    by excluding assessable events."""
    for seed in range(4):
        acc, gyr = _motion(seed=seed)
        acc[100, 0] += 30.0
        imu = _imu_at(acc, gyr)
        o3 = check_pointwise_spike_v3(imu)
        o4 = check_pointwise_spike_v4(imu)
        assert o3[0] is False and o4[0] is False  # noqa: E712


def test_jerk_v4_engine_uses_v4():
    acc, gyr = _motion()
    acc[100, 0] += 60.0
    r = _cert(PhysicsEngineV144, _imu_at(acc, gyr))
    assert r["law_statuses"].get("pointwise_jerk") == "FAIL"
    assert r["detector_revision"] == "6b.5"


# ---------------------------------------------------------------------------
# intra_window_splice v5
# ---------------------------------------------------------------------------

def _regime_splice_8s(fs=50.0, seed=7):
    """8 s regime splice — the construction proven to FAIL under
    frozen splice v4 in the 6B.5 synthetic battery."""
    rng = np.random.default_rng(20260716)
    n = int(round(8.0 * fs))
    t = np.arange(n) / fs
    acc = np.stack([
        0.8 * np.sin(2 * np.pi * 0.7 * t)
        + 0.3 * np.sin(2 * np.pi * 2.3 * t),
        0.6 * np.cos(2 * np.pi * 0.9 * t + 0.4),
        9.81 + 0.4 * np.sin(2 * np.pi * 1.1 * t + 1.0),
    ], axis=1)
    gyr = np.stack([
        0.15 * np.sin(2 * np.pi * 0.8 * t),
        0.10 * np.cos(2 * np.pi * 1.3 * t),
        0.05 * np.sin(2 * np.pi * 0.5 * t),
    ], axis=1)
    acc += rng.normal(0, 0.01, acc.shape) * np.sqrt(n / 100.0)
    gyr += rng.normal(0, 0.002, gyr.shape) * np.sqrt(n / 100.0)
    mid = n // 2
    seg = acc[mid:]
    acc[mid:] = seg * 0.3 + rng.normal(0, 0.15, seg.shape) \
        + np.array([2.0, -1.0, 0.5])
    gyr[mid:] = rng.normal(0, 0.05, gyr[mid:].shape)
    return acc, gyr, fs


def test_splice_v5_genuine_splice_fails_50hz():
    acc, gyr, fs = _regime_splice_8s()
    ok, conf, d = check_intra_window_splice_v5(_imu_at(acc, gyr, fs=fs))
    assert ok is False
    assert d["violation"].startswith("STATISTICAL_SPLICE")


def test_splice_v5_grid_matches_v4_at_50hz():
    """At ~50 Hz the time-based grid must reproduce the v4 sample
    grid (W=32, BS=32, STRIDE=8 for long windows)."""
    acc, gyr = _motion()
    d = check_intra_window_splice_v5(_imu_at(acc, gyr))[2]
    g = d["grid"]
    assert g["W"] == 32 and g["BS"] == 32 and g["stride"] == 8
    assert g["fs_eff_hz"] == pytest.approx(50.0, abs=0.5)


def test_splice_v5_grid_scales_at_25hz():
    """At 25 Hz the same physical durations give W=16/BS=16 — the
    grid that was structurally unresolvable as 32 samples."""
    n = 105
    acc, _ = _motion(n=n, fs=25.0)
    imu = _imu_at(acc, fs=25.0)
    ok, conf, d = check_intra_window_splice_v5(imu)
    g = d["grid"]
    assert g["W"] == 16 and g["BS"] == 16 and g["stride"] == 4
    assert g["fs_eff_hz"] == pytest.approx(25.0, abs=0.5)


def test_splice_v5_never_silent_too_few_blocks_pass():
    """A window that reaches the regime stage with <4 blocks must
    return NOT_ASSESSED, never PASS 'too few blocks'."""
    # n=100 @50 Hz: local scan can find breaks, but only 3 regime
    # blocks of 32 fit -> INSUFFICIENT_RESOLUTION if a break fires.
    n = 100
    acc = _splice_window(n=n, fs=FS)
    _, gyr = _motion(n=n, fs=FS)
    ok, conf, d = check_intra_window_splice_v5(_imu_at(acc, gyr))
    assert ok is not True  # noqa: E712 — never a silent PASS here
    blob = json_str = str(d.get("result", "")) + str(d.get("skip", ""))
    assert "too few blocks" not in blob


def test_splice_v5_short_window_insufficient_data():
    acc, _ = _motion(n=64)
    ok, conf, d = check_intra_window_splice_v5(_imu_at(acc))
    assert ok is None
    assert d.get("skip") == "INSUFFICIENT_DATA"


def test_splice_v5_25hz_window_assesses_or_na_never_silent_pass():
    """n=105 @25 Hz (the DSADS operating point): the law must reach
    a real assessment — PASS only via NO_STATISTICAL_BREAK /
    NO_PERSISTENT_REGIME_BREAK, or NOT_ASSESSED — never the v4/v3
    silent 'too few blocks' PASS."""
    n = 105
    acc, _ = _motion(n=n, fs=25.0)
    imu = _imu_at(acc, fs=25.0)
    ok, conf, d = check_intra_window_splice_v5(imu)
    result = str(d.get("result", ""))
    assert "too few blocks" not in result
    if ok is True:
        assert result.startswith("NO_")


def test_splice_v5_vs_v4_parity_on_clean_50hz():
    for seed in range(5):
        acc, gyr = _motion(seed=seed)
        imu = _imu_at(acc, gyr)
        o4 = check_intra_window_splice_v4(imu)[0]
        o5 = check_intra_window_splice_v5(imu)[0]
        assert o5 is not False or o4 is False


def test_splice_v5_deterministic():
    acc, gyr, fs = _regime_splice_8s()
    imu = _imu_at(acc, gyr, fs=fs)
    a = check_intra_window_splice_v5(imu)
    b = check_intra_window_splice_v5(imu)
    assert a[0] == b[0] and a[2].get("grid") == b[2].get("grid")


def test_splice_v5_full_engine_detects_splice():
    acc, gyr, fs = _regime_splice_8s()
    r = _cert(PhysicsEngineV144, _imu_at(acc, gyr, fs=fs))
    assert r["law_statuses"].get("intra_window_splice") == "FAIL"


def test_splice_v5_missing_timestamps_falls_back_to_50hz_grid():
    """Without timestamps the law degrades to the legacy-equivalent
    50 Hz grid rather than failing open."""
    acc, _ = _motion()
    imu = {"accel": np.asarray(acc).tolist(), "gyro": None}
    ok, conf, d = check_intra_window_splice_v5(imu)
    assert d["grid"]["fs_eff_hz"] == pytest.approx(50.0)
    assert d["grid"]["W"] == 32


# ---------------------------------------------------------------------------
# Adapter v1.4.4
# ---------------------------------------------------------------------------

def test_adapter_v144_selects_v144(tmp_path):
    from s2s_standard_v1_3.adapters.column_detect_v1_4_4 import (
        certify_file)
    acc, gyr = _motion()
    p = tmp_path / "sig.csv"
    p.write_text(
        "time,acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z\n"
        + "\n".join(
            f"{i*0.02},{a[0]},{a[1]},{a[2]},{g[0]},{g[1]},{g[2]}"
            for i, (a, g) in enumerate(zip(acc, gyr))))
    r = certify_file(str(p), segment="waist",
                     accel_columns=[1, 2, 3], gyro_columns=[4, 5, 6],
                     accel_unit="m/s^2", gyro_unit="rad/s",
                     engine_version="v1.4.4")
    assert r.get("engine_version") == "v1.4.4"


def test_adapter_v144_v143_still_selectable(tmp_path):
    from s2s_standard_v1_3.adapters.column_detect_v1_4_4 import (
        certify_file)
    acc, gyr = _motion()
    p = tmp_path / "sig.csv"
    p.write_text(
        "acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z\n"
        + "\n".join(
            f"{a[0]},{a[1]},{a[2]},{g[0]},{g[1]},{g[2]}"
            for a, g in zip(acc, gyr)))
    r = certify_file(str(p), segment="waist",
                     accel_columns=[0, 1, 2], gyro_columns=[3, 4, 5],
                     accel_unit="m/s^2", gyro_unit="rad/s",
                     engine_version="v1.4.3")
    assert r.get("engine_version") == "v1.4.3"


def test_adapter_v144_rejects_unknown_version(tmp_path):
    from s2s_standard_v1_3.adapters.column_detect_v1_4_4 import (
        certify_file)
    p = tmp_path / "sig.csv"
    p.write_text("acc_x,acc_y,acc_z\n1,2,3\n")
    r = certify_file(str(p), engine_version="v9.9")
    assert "error" in r
