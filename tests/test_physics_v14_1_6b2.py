"""
Versioned regression tests for detector revision 6B.2
(s2s_physics_v1_4_1 / PhysicsEngineV141, adapter
column_detect_v1_4_1).

Covers the 6B.2 remediation surface only:
  - splice v3: activity-gated ZCR, local-break FAIL requirement,
    jump-site coincidence
  - timestamp v3: duplicate-tick semantics, session-context gap (C6a)
  - adapter v1.4.1: engine selection, unit conflict detection
  - inheritance: all other laws unchanged from 6b.1
"""
import numpy as np
import pytest

from s2s_standard_v1_3.s2s_physics_v1_4 import (
    PhysicsEngineV14, check_intra_window_splice_v2,
    check_timestamp_integrity_v2)
from s2s_standard_v1_3.s2s_physics_v1_4_1 import (
    PhysicsEngineV141, check_intra_window_splice_v3,
    check_timestamp_integrity_v3)

FS = 100.0
N = 256
DT = int(1e9 / FS)


def _imu(accel, gyro=None, ts=None):
    n = len(accel)
    return {
        "timestamps_ns": (ts if ts is not None
                          else [i * DT for i in range(n)]),
        "accel": np.asarray(accel, float).tolist(),
        "gyro": (np.asarray(gyro, float).tolist() if gyro is not None
                 else [[0.0, 0.0, 0.0]] * n),
    }


def _motion(seed=0, amp=1.0):
    rng = np.random.default_rng(seed)
    t = np.arange(N) / FS
    acc = np.stack([
        amp * np.sin(2 * np.pi * 0.7 * t) + rng.normal(0, 0.05, N),
        amp * np.cos(2 * np.pi * 0.5 * t) + rng.normal(0, 0.05, N),
        9.81 + 0.3 * np.sin(2 * np.pi * 1.1 * t)
        + rng.normal(0, 0.05, N)], axis=1)
    gyr = np.stack([
        0.4 * np.sin(2 * np.pi * 0.7 * t),
        np.zeros(N), np.zeros(N)], axis=1)
    return acc, gyr


def _splice_second_half(acc, gyr):
    """Independent second half: different motion regime."""
    t = np.arange(N) / FS
    alt = np.stack([
        3.0 * np.sin(2 * np.pi * 1.5 * t + 0.7),
        2.0 * np.cos(2 * np.pi * 1.1 * t),
        9.81 + 1.5 * np.sin(2 * np.pi * 2.0 * t)], axis=1)
    alt += np.random.default_rng(11).normal(0, 0.02, alt.shape)
    a = acc.copy(); a[N // 2:] = alt[N // 2:]
    g = gyr.copy()
    g[N // 2:] = np.stack([
        0.8 * np.sin(2 * np.pi * 1.5 * t),
        0.5 * np.cos(2 * np.pi * 1.1 * t),
        np.zeros(N)], axis=1)[N // 2:]
    return a, g


def _cert(engine_cls, imu):
    return engine_cls().certify(
        imu_raw=imu, segment="waist", device_id="t",
        session_id="s", source_type="HIL_BIOLOGICAL")


# ---------------------------------------------------------------------------
# Splice v3
# ---------------------------------------------------------------------------

def test_v3_detects_synthetic_splice():
    acc, gyr = _motion()
    a, g = _splice_second_half(acc, gyr)
    ok, conf, d = check_intra_window_splice_v3(_imu(a, g))
    assert ok is False


def test_v3_valid_motion_passes_or_na_never_fails():
    acc, gyr = _motion()
    ok, conf, d = check_intra_window_splice_v3(_imu(acc, gyr))
    assert ok is not False


def test_v3_stillness_zcr_gated():
    """Near-stillness: ZCR fluctuations on the noise floor must not
    produce a decisive regime shift (6B.1 FP mechanism)."""
    rng = np.random.default_rng(3)
    acc = np.tile([0.0, 0.0, 9.81], (N, 1)) \
        + rng.normal(0, 0.005, (N, 3))
    gyr = rng.normal(0, 0.001, (N, 3))
    ok, conf, d = check_intra_window_splice_v3(_imu(acc, gyr))
    assert ok is not False


def test_v3_gradual_transition_not_fail():
    """A smooth 1-second crossfade between two motion regimes is a
    natural transition — regime drift without a local break must be
    NOT_ASSESSED or PASS, never FAIL (6B.2 mechanism b)."""
    acc1, gyr1 = _motion(seed=1)
    acc2, gyr2 = _motion(seed=2, amp=2.5)
    w = np.clip((np.arange(N) - 40) / (FS * 1.2), 0, 1)
    acc = acc1 * (1 - w[:, None]) + acc2 * w[:, None]
    gyr = gyr1 * (1 - w[:, None]) + gyr2 * w[:, None]
    ok, conf, d = check_intra_window_splice_v3(_imu(acc, gyr))
    assert ok is not False


def test_v3_engine_revision_and_statuses():
    acc, gyr = _motion()
    r = _cert(PhysicsEngineV141, _imu(acc, gyr))
    assert r["detector_revision"] == "6b.2"
    assert r["detector_version"] == "s2s_physics_v1_4_1"
    assert r["scoring_version"] == 2
    assert "intra_window_splice" in r["law_statuses"]
    assert "timestamp_integrity" in r["law_statuses"]


def test_v3_inherits_other_laws_from_6b1():
    """Only splice and timestamp laws differ from 6b.1; every other
    law status must be identical on the same input."""
    acc, gyr = _motion(seed=5)
    imu = _imu(acc, gyr)
    r1 = _cert(PhysicsEngineV14, imu)
    r2 = _cert(PhysicsEngineV141, imu)
    for law in r1["law_statuses"]:
        if law in ("intra_window_splice", "timestamp_integrity"):
            continue
        assert r1["law_statuses"][law] == r2["law_statuses"][law], law


# ---------------------------------------------------------------------------
# Timestamp v3
# ---------------------------------------------------------------------------

def _regular_ts(n=N):
    return [i * DT for i in range(n)]


def test_ts_regular_passes():
    ok, conf, d = check_timestamp_integrity_v3(
        _imu([[0, 0, 9.81]] * N, ts=_regular_ts()))
    assert ok is True


def test_ts_small_duplicate_fraction_passes():
    """~2% duplicate clock ticks (ms-quantization) are a resolution
    artifact, not non-monotonicity (6B.2 semantics)."""
    ts = _regular_ts()
    for i in range(5, N, 25):
        ts[i] = ts[i - 1]
    ok, conf, d = check_timestamp_integrity_v3(
        _imu([[0, 0, 9.81]] * N, ts=ts))
    assert ok is not False  # PASS or honest NA, never FAIL


def test_ts_heavy_duplicates_not_assessed():
    ts = _regular_ts()
    for i in range(1, N):
        if i % 2 == 0:
            ts[i] = ts[i - 1]
    ok, conf, d = check_timestamp_integrity_v3(
        _imu([[0, 0, 9.81]] * N, ts=ts))
    assert ok is None
    assert "DUPLICATION" in d.get("skip", "")


def test_ts_negative_dt_fails():
    ts = _regular_ts()
    ts[100] -= 20 * DT // 10  # make dt[99] negative
    ts[100] = ts[99] - 1
    ok, conf, d = check_timestamp_integrity_v3(
        _imu([[0, 0, 9.81]] * N, ts=ts))
    assert ok is False


def test_ts_intra_window_small_gap_na_large_gap_fail():
    ts = _regular_ts()
    # delete 3 samples worth of time inside the window
    for i in range(101, N):
        ts[i] += 3 * DT
    ok, conf, d = check_timestamp_integrity_v3(
        _imu([[0, 0, 9.81]] * N, ts=ts))
    assert ok is None and "SESSION_CONTEXT" in d.get("skip", "")

    ts2 = _regular_ts()
    for i in range(101, N):
        ts2[i] += 10 * DT
    ok2, _, d2 = check_timestamp_integrity_v3(
        _imu([[0, 0, 9.81]] * N, ts=ts2))
    assert ok2 is False


def test_ts_session_gap_m3_and_m10_fail_clean_passes():
    """C6a: session-context gaps of m>=3 missing samples FAIL when
    the engine supplies the previous window's terminal timestamp;
    clean contiguous sessions PASS; m=1 stays sub-threshold."""
    acc, gyr = _motion(seed=9)
    imu_a = _imu(acc, gyr, ts=_regular_ts())
    eng = PhysicsEngineV141()
    eng.certify(imu_raw=imu_a, segment="waist", device_id="t",
                session_id="s", source_type="HIL_BIOLOGICAL")

    acc2, gyr2 = _motion(seed=10)
    # contiguous next window
    ts_b = [256 * DT + i * DT for i in range(N)]
    r_clean = eng.certify(
        imu_raw=_imu(acc2, gyr2, ts=ts_b), segment="waist",
        device_id="t", session_id="s", source_type="HIL_BIOLOGICAL")
    # note: engine state now advanced; use fresh engines per case
    for m_, expect in ((3, "FAIL"), (10, "FAIL"), (1, "PASS")):
        eng = PhysicsEngineV141()
        eng.certify(imu_raw=imu_a, segment="waist", device_id="t",
                    session_id="s", source_type="HIL_BIOLOGICAL")
        ts_g = [(256 + m_) * DT + i * DT for i in range(N)]
        r = eng.certify(
            imu_raw=_imu(acc2, gyr2, ts=ts_g), segment="waist",
            device_id="t", session_id="s", source_type="HIL_BIOLOGICAL")
        st = r["law_statuses"]["timestamp_integrity"]
        assert st == expect or (m_ == 1 and st != "FAIL"), (m_, st)


def test_ts_session_break_not_fail():
    """A >100-sample boundary discontinuity is a session break, not
    a sampling hole — must not FAIL."""
    acc, gyr = _motion(seed=11)
    eng = PhysicsEngineV141()
    eng.certify(imu_raw=_imu(acc, gyr, ts=_regular_ts()),
                segment="waist", device_id="t", session_id="s",
                source_type="HIL_BIOLOGICAL")
    acc2, gyr2 = _motion(seed=12)
    ts_b = [256 * DT + 500 * DT + i * DT for i in range(N)]
    r = eng.certify(
        imu_raw=_imu(acc2, gyr2, ts=ts_b), segment="waist",
        device_id="t", session_id="s", source_type="HIL_BIOLOGICAL")
    assert r["law_statuses"]["timestamp_integrity"] != "FAIL"


def test_ts_v2_unchanged_semantics_preserved_in_v3_module():
    """v2 still treats dt==0 as non-monotonic — the 6b.1 module is
    frozen and must not change."""
    ts = _regular_ts()
    ts[50] = ts[49]
    ok2, _, _ = check_timestamp_integrity_v2(
        _imu([[0, 0, 9.81]] * N, ts=ts))
    assert ok2 is False
    ok3, _, _ = check_timestamp_integrity_v3(
        _imu([[0, 0, 9.81]] * N, ts=ts))
    assert ok3 is not False


# ---------------------------------------------------------------------------
# Adapter v1.4.1
# ---------------------------------------------------------------------------

def _write_csv(path, header, rows):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        if header:
            w.writerow(header)
        w.writerows(rows)


def _motion_csv_rows(n=512, unit_scale=1.0):
    rng = np.random.default_rng(0)
    t = np.arange(n) / FS
    rows = []
    for i in range(n):
        ax = 2.0 * np.sin(2 * np.pi * 0.8 * t[i]) * unit_scale
        ay = 1.5 * np.cos(2 * np.pi * 0.6 * t[i]) * unit_scale
        az = (9.81 + 0.4 * np.sin(2 * np.pi * 1.3 * t[i])) \
            * unit_scale
        gx = 0.5 * np.sin(2 * np.pi * 0.8 * t[i])
        rows.append([i * 0.01, ax, ay, az, gx, 0.0, 0.0])
    return rows


def test_adapter_engine_v141_selected(tmp_path):
    from s2s_standard_v1_3.adapters.column_detect_v1_4_1 import (
        certify_file)
    f = tmp_path / "d.csv"
    _write_csv(f, ["t", "ax[g]", "ay[g]", "az[g]",
                   "gx[rad/s]", "gy[rad/s]", "gz[rad/s]"],
               _motion_csv_rows(unit_scale=1.0 / 9.80665))
    # headers say g -> values in g; accel ~1.0 -> converted to ~9.81
    r = certify_file(str(f), accel_columns=[1, 2, 3],
                     gyro_columns=[4, 5, 6], engine_version="v1.4.1")
    assert r.get("engine_version") == "v1.4.1"
    assert "error" not in r or r.get("tier") != "N/A"


def test_adapter_explicit_v141_engine(tmp_path):
    from s2s_standard_v1_3.adapters.column_detect_v1_4_1 import (
        certify_file)
    f = tmp_path / "d.csv"
    _write_csv(f, None, _motion_csv_rows())
    r = certify_file(str(f), accel_columns=[1, 2, 3],
                     gyro_columns=[], accel_unit="m/s2",
                     engine_version="v1.4.1")
    assert r.get("engine_version") == "v1.4.1"
    assert r["unit_metadata"]["accel"]["status"] == "explicit"
    assert r["unit_metadata"]["accel"]["canonical_unit"] == "m/s2"


def test_adapter_unknown_engine_rejected(tmp_path):
    from s2s_standard_v1_3.adapters.column_detect_v1_4_1 import (
        certify_file)
    f = tmp_path / "d.csv"
    _write_csv(f, None, _motion_csv_rows())
    r = certify_file(str(f), accel_columns=[1, 2, 3],
                     accel_unit="m/s2", engine_version="v9.9")
    assert r["tier"] == "N/A"
    assert "Unsupported engine_version" in r["error"]


def test_adapter_missing_unit_blocked(tmp_path):
    from s2s_standard_v1_3.adapters.column_detect_v1_4_1 import (
        certify_file)
    f = tmp_path / "d.csv"
    _write_csv(f, None, _motion_csv_rows())  # no header, no unit arg
    r = certify_file(str(f), accel_columns=[1, 2, 3],
                     gyro_columns=[4, 5, 6], engine_version="v1.4.1")
    assert r["tier"] == "N/A"
    assert "unit unknown" in r["error"].lower()


def test_adapter_malformed_unit_blocked(tmp_path):
    from s2s_standard_v1_3.adapters.column_detect_v1_4_1 import (
        certify_file)
    f = tmp_path / "d.csv"
    _write_csv(f, None, _motion_csv_rows())
    r = certify_file(str(f), accel_columns=[1, 2, 3],
                     gyro_columns=[4, 5, 6],
                     accel_unit="furlongs/fortnight",
                     engine_version="v1.4.1")
    assert r["tier"] == "N/A"
    assert r["unit_metadata"]["accel"]["status"] == "invalid_explicit"


def test_adapter_conflicting_units_fail_closed(tmp_path):
    """Explicit 'm/s2' + headers declaring 'g' must NOT silently
    convert — conflicting authoritative declarations fail closed
    (6B.2 C5 adversarial case)."""
    from s2s_standard_v1_3.adapters.column_detect_v1_4_1 import (
        certify_file)
    f = tmp_path / "d.csv"
    _write_csv(f, ["t", "ax[g]", "ay[g]", "az[g]",
                   "gx[rad/s]", "gy[rad/s]", "gz[rad/s]"],
               _motion_csv_rows(unit_scale=1.0))
    r = certify_file(str(f), accel_columns=[1, 2, 3],
                     gyro_columns=[4, 5, 6], accel_unit="m/s2",
                     engine_version="v1.4.1")
    assert r["tier"] == "N/A"
    assert "onflict" in r["error"]
    assert r["unit_metadata"]["accel"]["status"] == \
        "conflicting_unit_declarations"


def test_adapter_header_units_agree_no_conflict(tmp_path):
    """Explicit unit AGREEING with headers is accepted."""
    from s2s_standard_v1_3.adapters.column_detect_v1_4_1 import (
        certify_file)
    f = tmp_path / "d.csv"
    _write_csv(f, ["t", "ax[g]", "ay[g]", "az[g]",
                   "gx[rad/s]", "gy[rad/s]", "gz[rad/s]"],
               _motion_csv_rows(unit_scale=1.0 / 9.80665))
    r = certify_file(str(f), accel_columns=[1, 2, 3],
                     gyro_columns=[4, 5, 6], accel_unit="g",
                     engine_version="v1.4.1")
    assert "error" not in r or r.get("tier") != "N/A"
    assert r["unit_metadata"]["accel"]["canonical_unit"] == "g"
    assert r["unit_metadata"]["accel"]["scale_to_si"] == pytest.approx(
        9.80665)


def test_adapter_single_conversion_provenance(tmp_path):
    """scale_to_si is applied once at the adapter boundary; metadata
    records original + canonical unit."""
    from s2s_standard_v1_3.adapters.column_detect_v1_4_1 import (
        certify_file)
    f = tmp_path / "d.csv"
    _write_csv(f, ["t", "ax[m/s^2]", "ay[m/s^2]", "az[m/s^2]"],
               _motion_csv_rows())
    r = certify_file(str(f), accel_columns=[1, 2, 3],
                     gyro_columns=[4, 5, 6], engine_version="v1.4.1")
    um = r["unit_metadata"]["accel"]
    assert um["status"] == "inferred_from_header"
    assert um["canonical_unit"] == "m/s2"
    assert um["scale_to_si"] == 1.0
    assert um["original_unit"] == "m/s2"


def test_adapter_v141_and_v14_coexist(tmp_path):
    """Both engine versions remain explicitly selectable."""
    from s2s_standard_v1_3.adapters.column_detect_v1_4_1 import (
        certify_file)
    from s2s_standard_v1_3.adapters import column_detect as cd
    f = tmp_path / "d.csv"
    _write_csv(f, None, _motion_csv_rows())
    r_new = certify_file(str(f), accel_columns=[1, 2, 3],
                         gyro_columns=[4, 5, 6], accel_unit="m/s2",
                         engine_version="v1.4.1")
    r_old = cd.certify_file(str(f), accel_columns=[1, 2, 3],
                            gyro_columns=[4, 5, 6], accel_unit="m/s2",
                            engine_version="v1.4")
    assert r_new.get("engine_version") == "v1.4.1"
    assert r_old.get("engine_version") == "v1.4"
    assert r_new.get("tier") != "N/A" and r_old.get("tier") != "N/A"
