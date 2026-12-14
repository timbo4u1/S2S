"""
Versioned regression tests for detector revision 6B.4
(s2s_physics_v1_4_2 / PhysicsEngineV142, adapter
column_detect_v1_4_2, module detector_revision "6b.3").

Covers the 6B.4 remediation surface only:
  - spike v3: time-capped run duration, isolation requirement,
    RATE_UNKNOWN NOT_ASSESSED, rate-invariance of the physical bound
  - engine lifecycle: fresh-instance-per-window semantics,
    permutation/state-contamination regression (6B.3 finding)
  - inheritance: all other laws identical to frozen 6b.2
  - adapter v1.4.2: engine selection + coexistence
"""
import numpy as np
import pytest

from s2s_standard_v1_3.s2s_physics_v1_4_1 import (
    PhysicsEngineV141, check_intra_window_splice_v3,
    check_timestamp_integrity_v3)
from s2s_standard_v1_3.s2s_physics_v1_4_2 import (
    PhysicsEngineV142, check_pointwise_spike_v3,
    DETECTOR_REVISION)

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


def _cert(engine_cls, imu):
    return engine_cls().certify(
        imu_raw=imu, segment="waist", device_id="t",
        session_id="s", source_type="HIL_BIOLOGICAL")


# ---------------------------------------------------------------------------
# Spike v3 — rate-aware impulse detection
# ---------------------------------------------------------------------------

def test_spike_v3_detects_isolated_spike_100hz():
    acc, gyr = _motion()
    acc[128, 0] += 30.0
    ok, conf, d = check_pointwise_spike_v3(_imu_at(acc, gyr))
    assert ok is False
    assert d["spike_count"] >= 1
    assert d["implied_hz"] == pytest.approx(100.0, abs=1.0)


def test_spike_v3_detects_spike_at_20hz():
    """Same physical single-sample impulse must be caught at low fs —
    the time cap allows 1 sample at 20 Hz, isolation still applies."""
    n = int(8 * 20)
    acc, gyr = _motion(n=n, fs=20.0, seed=1)
    acc[n // 2, 0] += 30.0
    ok, conf, d = check_pointwise_spike_v3(_imu_at(acc, gyr, fs=20.0))
    assert ok is False


def test_spike_v3_rejects_nonisolated_excursion():
    """An excursion embedded in local structure (elevated flanking
    residuals) is real motion, not a corrupting sample — the 6B.3
    WISDM false-positive mechanism."""
    acc, gyr = _motion()
    # build a 3-sample bump with elevated shoulders
    for i in range(126, 131):
        acc[i, 0] += 20.0 * np.exp(-abs(i - 128) / 1.5)
    ok, conf, d = check_pointwise_spike_v3(_imu_at(acc, gyr))
    assert ok is not False  # PASS or NA, never FAIL


def test_spike_v3_time_cap_scales_with_rate():
    """A 3-sample excursion is a spike at 100 Hz (30 ms < 50 ms) but
    NOT at 20 Hz (150 ms > 50 ms) — the same sample count maps to
    different physical durations."""
    # 100 Hz: 3-sample isolated bump -> within 50 ms cap -> FAIL
    acc, gyr = _motion()
    acc[128:131, 0] += 25.0
    ok100, _, d100 = check_pointwise_spike_v3(_imu_at(acc, gyr, fs=100.0))
    # 20 Hz: identical 3-sample bump -> 150 ms -> exceeds cap -> PASS
    n = int(8 * 20)
    acc2, gyr2 = _motion(n=n, fs=20.0, seed=2)
    i = n // 2
    acc2[i:i + 3, 0] += 25.0
    ok20, _, d20 = check_pointwise_spike_v3(_imu_at(acc2, gyr2, fs=20.0))
    assert d100["max_spike_run_samples"] == 4  # legacy cap binds
    assert d20["max_spike_run_samples"] == 1   # 50 ms / 50 ms = 1
    assert ok100 is False
    assert ok20 is not False


def test_spike_v3_no_timestamps_not_assessed():
    """Without timestamps_ns the sampling rate is unknown — the law
    must return NOT_ASSESSED, never a rate-blind FAIL (milestone §2)."""
    acc, gyr = _motion()
    acc[128, 0] += 40.0
    imu = {"accel": acc.tolist(), "gyro": gyr.tolist()}
    ok, conf, d = check_pointwise_spike_v3(imu)
    assert ok is None
    assert "RATE_UNKNOWN" in d.get("skip", "")


def test_spike_v3_degenerate_timestamps_not_assessed():
    acc, gyr = _motion()
    acc[128, 0] += 40.0
    imu = _imu_at(acc, gyr)
    imu["timestamps_ns"] = [0] * N  # all identical -> no positive diffs
    ok, conf, d = check_pointwise_spike_v3(imu)
    assert ok is None


def test_spike_v3_valid_motion_not_failed():
    acc, gyr = _motion(seed=4, amp=2.0)
    ok, conf, d = check_pointwise_spike_v3(_imu_at(acc, gyr))
    assert ok is not False


def test_spike_v3_short_window_insufficient():
    acc, gyr = _motion(n=10)
    ok, conf, d = check_pointwise_spike_v3(_imu_at(acc, gyr))
    assert ok is None
    assert d.get("skip") == "INSUFFICIENT_DATA"


def test_spike_v3_engine_revision():
    acc, gyr = _motion()
    r = _cert(PhysicsEngineV142, _imu_at(acc, gyr))
    assert r["detector_revision"] == "6b.3"
    assert r["detector_version"] == "s2s_physics_v1_4_2"
    assert r["scoring_version"] == 2
    assert DETECTOR_REVISION == "6b.3"


def test_spike_v3_inherits_all_other_laws_from_6b2():
    """Only pointwise_jerk may differ from frozen 6b.2 on identical
    input — every other law status must match exactly."""
    acc, gyr = _motion(seed=7)
    imu = _imu_at(acc, gyr)
    r_old = _cert(PhysicsEngineV141, imu)
    r_new = _cert(PhysicsEngineV142, imu)
    for law in r_old["law_statuses"]:
        if law == "pointwise_jerk":
            continue
        assert r_old["law_statuses"][law] == \
            r_new["law_statuses"][law], law


def test_spike_v3_splice_and_timestamp_laws_reexported():
    """The 6b.2 law functions remain importable from the new module —
    no silent reimplementation."""
    import s2s_standard_v1_3.s2s_physics_v1_4_2 as m42
    import s2s_standard_v1_3.s2s_physics_v1_4_1 as m141
    assert m42.check_intra_window_splice_v3 is \
        m141.check_intra_window_splice_v3
    assert m42.check_timestamp_integrity_v3 is \
        m141.check_timestamp_integrity_v3


# ---------------------------------------------------------------------------
# Engine lifecycle / state contamination (6B.3 finding, milestone §8)
# ---------------------------------------------------------------------------

def _two_windows():
    acc1, gyr1 = _motion(seed=20)
    acc2, gyr2 = _motion(seed=21)
    imu1 = _imu_at(acc1, gyr1)
    imu2 = _imu_at(acc2, gyr2, t0_ns=N * int(1e9 / FS))
    return imu1, imu2


def test_fresh_engine_per_window_semantics():
    """Unrelated windows certified on separate fresh engines must not
    share _last_terminal_state — order of processing must not matter."""
    imu1, imu2 = _two_windows()
    ra = _cert(PhysicsEngineV142, imu1)
    rb = _cert(PhysicsEngineV142, imu2)
    # both are first windows of their own sessions -> continuity NA
    assert ra["law_statuses"]["inter_window_continuity"] == "NOT_ASSESSED"
    assert rb["law_statuses"]["inter_window_continuity"] == "NOT_ASSESSED"


def test_reused_engine_contaminates_continuity():
    """Documented hazard: reusing one engine across unrelated windows
    flips inter_window_continuity NA->PASS. This test pins the
    behavior so harnesses cannot silently regress."""
    imu1, imu2 = _two_windows()
    eng = PhysicsEngineV142()
    eng.certify(imu_raw=imu1, segment="waist", device_id="t",
                session_id="s1", source_type="HIL_BIOLOGICAL")
    r2 = eng.certify(imu_raw=imu2, segment="waist", device_id="t",
                     session_id="s2", source_type="HIL_BIOLOGICAL")
    assert r2["law_statuses"]["inter_window_continuity"] == "PASS"


def test_permutation_invariance_fresh_engines():
    """Results for a set of unrelated windows must be identical
    regardless of processing order when each uses a fresh engine."""
    imu1, imu2 = _two_windows()
    acc3, gyr3 = _motion(seed=22, amp=1.5)
    imu3 = _imu_at(acc3, gyr3, t0_ns=2 * N * int(1e9 / FS))
    wins = [imu1, imu2, imu3]
    orders = [(0, 1, 2), (2, 0, 1), (1, 2, 0)]
    sigs = []
    for order in orders:
        sig = []
        for i in order:
            r = _cert(PhysicsEngineV142, wins[i])
            sig.append((r["tier"],
                        tuple(sorted(r["laws_failed"])),
                        tuple(sorted(r["laws_not_assessed"]))))
        sigs.append(sig)
    # per-window signature must be order-invariant
    for i in range(3):
        col = [s[i] for s in sigs]  # position i in each order differs;
        # compare by matching window index instead
    by_win = {i: set() for i in range(3)}
    for order, sig in zip(orders, sigs):
        for pos, win_idx in enumerate(order):
            by_win[win_idx].add(sig[pos])
    for win_idx, s in by_win.items():
        assert len(s) == 1, f"window {win_idx} result depends on order"


# ---------------------------------------------------------------------------
# Adapter v1.4.2
# ---------------------------------------------------------------------------

def _write_csv(path, header, rows):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        if header:
            w.writerow(header)
        w.writerows(rows)


def _motion_csv_rows(n=512):
    rng = np.random.default_rng(0)
    t = np.arange(n) / FS
    rows = []
    for i in range(n):
        rows.append([i * 0.01,
                     2.0 * np.sin(2 * np.pi * 0.8 * t[i]),
                     1.5 * np.cos(2 * np.pi * 0.6 * t[i]),
                     9.81 + 0.4 * np.sin(2 * np.pi * 1.3 * t[i]),
                     0.5 * np.sin(2 * np.pi * 0.8 * t[i]), 0.0, 0.0])
    return rows


def test_adapter_v142_engine_selected(tmp_path):
    from s2s_standard_v1_3.adapters.column_detect_v1_4_2 import (
        certify_file)
    f = tmp_path / "d.csv"
    _write_csv(f, None, _motion_csv_rows())
    r = certify_file(str(f), accel_columns=[1, 2, 3],
                     gyro_columns=[4, 5, 6], accel_unit="m/s2",
                     engine_version="v1.4.2")
    assert r.get("engine_version") == "v1.4.2"
    assert r.get("tier") != "N/A"


def test_adapter_v142_default_and_coexistence(tmp_path):
    """v1.4.2 is the adapter default; frozen v1.4.1 remains selectable."""
    from s2s_standard_v1_3.adapters.column_detect_v1_4_2 import (
        certify_file)
    f = tmp_path / "d.csv"
    _write_csv(f, None, _motion_csv_rows())
    r_def = certify_file(str(f), accel_columns=[1, 2, 3],
                         gyro_columns=[4, 5, 6], accel_unit="m/s2")
    r_old = certify_file(str(f), accel_columns=[1, 2, 3],
                         gyro_columns=[4, 5, 6], accel_unit="m/s2",
                         engine_version="v1.4.1")
    assert r_def.get("engine_version") == "v1.4.2"
    assert r_old.get("engine_version") == "v1.4.1"
    assert r_def.get("tier") != "N/A" and r_old.get("tier") != "N/A"


def test_adapter_v142_unit_conflict_still_fail_closed(tmp_path):
    from s2s_standard_v1_3.adapters.column_detect_v1_4_2 import (
        certify_file)
    f = tmp_path / "d.csv"
    _write_csv(f, ["t", "ax[g]", "ay[g]", "az[g]",
                   "gx[rad/s]", "gy[rad/s]", "gz[rad/s]"],
               _motion_csv_rows())
    r = certify_file(str(f), accel_columns=[1, 2, 3],
                     gyro_columns=[4, 5, 6], accel_unit="m/s2",
                     engine_version="v1.4.2")
    assert r["tier"] == "N/A"
    assert "onflict" in r["error"]
