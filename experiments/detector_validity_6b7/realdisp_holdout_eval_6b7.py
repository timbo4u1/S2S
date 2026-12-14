#!/usr/bin/env python3
"""6B.7 — REALDISP (UCI 305) one-time holdout evaluation of detector
revision 6b.5 (s2s_physics_v1_4_4 / PhysicsEngineV144).

Protocol: docs/research/HOLDOUT_PROTOCOL_6B6.md (locked) +
append-only addendum HOLDOUT_PROTOCOL_6B6_ADDENDUM_6B7.md (exact
file list, per-file SHA-256, verified column indices — recorded
before any detector execution).

Signal contract (locked):
  scenario  = ideal-placement only (subject1_ideal.log .. subject17)
  sensor     = S5 BACK unit: accel cols 54-56 (0-idx), gyro 57-59
               (UCI 120-col layout: col1 s, col2 us, then 9 blocks
               of 14; block k starts at 0-idx 2+14*(k-1); S5 is the
               5th block -> accel 54,55,56 gyro 57,58,59; label 119)
  timestamps = col0*1e9 + col1*1e3  (s + microseconds -> ns)
  windows    = non-overlapping WIN=210 samples (4.2 s @ ~50 Hz),
               finite accel+gyro, timestamp-monotone
  Arm A denom = windows with constant label in the 33-activity set
               (Null/transition windows counted, excluded)
  segment    = "back"

Engines: v1.3 (frozen baseline), v143 (frozen 6b.4 reference),
v144 (6b.5 candidate under test).

This script must not be run until the addendum hashes are frozen.
"""
import sys, json, hashlib, time, re
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = Path(__file__).resolve().parent
DATA = Path("/Users/timbo/S2S_data/realdisp/extracted")

WIN = 210
RNG_SEED = 20261212
MAX_FAULT_WINDOWS_PER_SESSION = 12
SHAM_N = 200
SEGMENT = "back"

# UCI 305 column layout (0-indexed), verified at format inspection:
COL_T_S = 0
COL_T_US = 1
# sensor block k (1..9) starts at 0-idx 2+14*(k-1); channels:
# +0,1,2 accel | +3,4,5 gyro | +6,7,8 mag | +9..12 quat
# S5 (BACK) is the 5th block -> start 58; accel 58,59,60 gyro 61,62,63
ACC_COLS = [58, 59, 60]
GYR_COLS = [61, 62, 63]
LABEL_COL = 119
ACTIVITIES = {f"A{i}" for i in range(1, 34)}
SUBJECTS = [f"subject{i}" for i in range(1, 18)]

from s2s_standard_v1_3.s2s_physics_v1_4_4 import PhysicsEngineV144
from s2s_standard_v1_3.s2s_physics_v1_4_3 import PhysicsEngineV143
from s2s_standard_v1_3.s2s_physics_v1_4_2 import PhysicsEngineV142
from s2s_standard_v1_3.s2s_physics_v1_4_1 import PhysicsEngineV141
from s2s_standard_v1_3.s2s_physics_v1_3 import PhysicsEngine
from subject_agg import SubjectAggregator

TIER_RANK = {"GOLD": 3, "SILVER": 2, "BRONZE": 1, "REJECTED": 0}


def subject_files():
    files = {}
    for s in SUBJECTS:
        p = DATA / f"{s}_ideal.log"
        if not p.exists():
            # fallback: any subjectN_ideal*.log naming
            cand = sorted(DATA.glob(f"{s}*ideal*.log"))
            p = cand[0] if cand else None
        files[s] = p
    return files


def parse_log(path):
    """Robust parse: skip header/comment lines, require 120 cols."""
    rows = []
    with open(path, "r", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.replace(";", ",").split(",")
            if len(parts) < 120:
                continue
            try:
                vals = [float(x) for x in parts[:120]]
            except ValueError:
                continue
            rows.append(vals)
    a = np.asarray(rows, dtype=np.float64)
    ts_ns = (a[:, COL_T_S] * 1e9 + a[:, COL_T_US] * 1e3).astype(np.int64)
    acc = a[:, ACC_COLS]
    gyr = a[:, GYR_COLS]
    labels = a[:, LABEL_COL].astype(int)
    return ts_ns, acc, gyr, labels


def windows_from_session(ts, acc, gyr, labels):
    """Return (valid_windows, n_null_windows)."""
    out, n_null = [], 0
    for s in range(0, len(ts) - WIN + 1, WIN):
        a = acc[s:s + WIN]
        g = gyr[s:s + WIN]
        t = ts[s:s + WIN]
        lab = labels[s:s + WIN]
        if not (np.isfinite(a).all() and np.isfinite(g).all()):
            continue
        if np.any(np.diff(t) <= 0):
            continue
        if len(set(lab.tolist())) == 1 and int(lab[0]) in \
                {int(x[1:]) for x in ACTIVITIES}:
            out.append((a, g, t))
        else:
            n_null += 1
    return out, n_null


def certify(engine_cls, a, g, ts):
    imu = {
        "timestamps_ns": [int(x) for x in ts],
        "accel": np.asarray(a, float).tolist(),
        "gyro": np.asarray(g, float).tolist(),
    }
    return engine_cls().certify(imu, segment=SEGMENT,
                                device_id="realdisp",
                                session_id="realdisp",
                                source_type="HIL_BIOLOGICAL")


def view(r):
    return {
        "tier": r.get("tier"),
        "score": r.get("physical_law_score"),
        "failed": sorted(r.get("laws_failed", [])),
        "na": sorted(r.get("laws_not_assessed", [])),
        "statuses": r.get("law_statuses", {}),
    }


def deteriorated(v_old, v_new):
    if TIER_RANK.get(v_new["tier"], -1) < TIER_RANK.get(v_old["tier"], -1):
        return True
    old_failed = set(v_old["failed"])
    return any(l not in old_failed for l in v_new["failed"])


def inject(kind, a, g, ts, rng, donor=None):
    a2, g2, ts2 = a.copy(), g.copy(), ts.copy()
    n = len(ts)
    if kind == "spike50":
        a2[n // 2, 0] += 50.0
    elif kind == "spike20":
        a2[n // 2, 0] += 20.0
    elif kind == "step5":
        a2[n // 2:, 0] += 5.0
    elif kind == "step2":
        a2[n // 2:, 0] += 2.0
    elif kind == "freeze32":
        i = n // 2
        a2[i:i + 32] = a2[i - 1]
        g2[i:i + 32] = g2[i - 1]
    elif kind == "freeze16":
        i = n // 2
        a2[i:i + 16] = a2[i - 1]
        g2[i:i + 16] = g2[i - 1]
    elif kind == "donor_splice":
        if donor is not None:
            h = n // 2
            a2[h:] = donor[0][h:]
            g2[h:] = donor[1][h:]
    elif kind == "regime_splice":
        seg = a2[n // 2:]
        a2[n // 2:] = seg * 0.3 + rng.normal(0, 0.15, seg.shape) \
            + np.array([2.0, -1.0, 0.5])
        g2[n // 2:] = rng.normal(0, 0.05, g2[n // 2:].shape)
    elif kind == "jitter":
        ts2 = ts.astype(np.int64).copy()
        jitter = rng.normal(0, 3.0, n) * 1e6
        ts2 = ts2 + np.round(jitter).astype(np.int64)
        ts2 = np.maximum.accumulate(ts2)
    return a2, g2, ts2


FAULT_KINDS = ["spike50", "spike20", "step5", "step2",
               "freeze32", "freeze16", "donor_splice",
               "regime_splice", "jitter"]
TARGET_LAW = {
    "spike50": "pointwise_jerk", "spike20": "pointwise_jerk",
    "step5": "step_discontinuity", "step2": "step_discontinuity",
    "freeze32": "sensor_freeze", "freeze16": "sensor_freeze",
    "donor_splice": "intra_window_splice",
    "regime_splice": "intra_window_splice",
    "jitter": "timestamp_integrity",
}


def boot_ci(rates, seed=RNG_SEED, n_boot=10000):
    rates = np.asarray([r for r in rates if r is not None], float)
    if len(rates) == 0:
        return {"mean": None, "ci95": None, "n_subjects": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(rates), (n_boot, len(rates)))
    boots = rates[idx].mean(axis=1)
    return {"mean": float(rates.mean()),
            "ci95": [float(np.percentile(boots, 2.5)),
                     float(np.percentile(boots, 97.5))],
            "n_subjects": int(len(rates))}


def main():
    t_start = time.time()
    rng = np.random.default_rng(RNG_SEED)

    files = subject_files()
    missing = [s for s, p in files.items() if p is None]
    if missing:
        raise SystemExit(f"missing subject files: {missing}")

    sessions = {}
    fmt = {}
    for s, p in files.items():
        ts, acc, gyr, labels = parse_log(p)
        sessions[s] = (ts, acc, gyr, labels)
        dts = np.diff(ts) / 1e9
        fmt[s] = {
            "n_samples": int(len(ts)),
            "fs_median": float(1.0 / np.median(dts[dts > 0])),
            "dt_ms_p50": float(np.percentile(dts[dts > 0], 50) * 1e3),
            "accel_absmean": float(np.abs(acc).mean()),
            "gyro_absmean": float(np.abs(gyr).mean()),
        }
        print(f"{s}: {fmt[s]}", flush=True)

    # ---------- Arm A ----------
    agg = SubjectAggregator()
    agg_v43 = SubjectAggregator()
    act_frr = {}
    law_fp = {}
    law_fp_v43 = {}
    law_status_counts = {}
    n_win = n_null = 0
    for s, (ts, acc, gyr, labels) in sessions.items():
        wins, nn = windows_from_session(ts, acc, gyr, labels)
        n_null += nn
        for (wa, wg, wt) in wins:
            v13 = certify(PhysicsEngine, wa, wg, wt)
            v43r = certify(PhysicsEngineV143, wa, wg, wt)
            v44r = certify(PhysicsEngineV144, wa, wg, wt)
            v13v, v43v, v44v = view(v13), view(v43r), view(v44r)
            n_win += 1
            agg.add_window(s, "session", deteriorated(v13v, v44v))
            agg_v43.add_window(s, "session", deteriorated(v13v, v43v))
            det = deteriorated(v13v, v44v)
            det43 = deteriorated(v13v, v43v)
            arow = act_frr.setdefault("all", [0, 0])
            arow[1] += 1
            if det:
                arow[0] += 1
                for l in set(v44v["failed"]) - set(v13v["failed"]):
                    law_fp[l] = law_fp.get(l, 0) + 1
            if det43:
                for l in set(v43v["failed"]) - set(v13v["failed"]):
                    law_fp_v43[l] = law_fp_v43.get(l, 0) + 1
            for law in ("pointwise_jerk", "intra_window_splice"):
                stt = v44v["statuses"].get(law)
                law_status_counts.setdefault(law, {})
                law_status_counts[law][stt] = \
                    law_status_counts[law].get(stt, 0) + 1
        print(f"{s}: {len(wins)} valid windows ({nn} null)", flush=True)

    per_subj = agg.finalize()
    per_subj43 = agg_v43.finalize()
    frr_boot = boot_ci([v["frr"] for v in per_subj.values()])
    frr_boot43 = boot_ci([v["frr"] for v in per_subj43.values()])

    # ---------- Arm B ----------
    donor_pool = []
    keys = list(sessions.keys())
    for k in keys[::2]:
        ts, acc, gyr, labels = sessions[k]
        wins, _ = windows_from_session(ts, acc, gyr, labels)
        for (wa, wg, wt) in wins[::5]:
            donor_pool.append((wa, wg))
    print(f"donor pool: {len(donor_pool)}", flush=True)

    fault_results = {}
    elig_total = 0
    for s, (ts, acc, gyr, labels) in sessions.items():
        wins, _ = windows_from_session(ts, acc, gyr, labels)
        order = list(range(len(wins)))
        rng.shuffle(order)
        tested = 0
        for wi in order:
            if tested >= MAX_FAULT_WINDOWS_PER_SESSION:
                break
            wa, wg, wt = wins[wi]
            base = view(certify(PhysicsEngineV144, wa, wg, wt))
            base43 = view(certify(PhysicsEngineV143, wa, wg, wt))
            if base["failed"] or base43["failed"]:
                continue
            elig_total += 1
            tested += 1
            for kind in FAULT_KINDS:
                donor = None
                if kind == "donor_splice":
                    dk = rng.integers(0, len(donor_pool))
                    donor = donor_pool[dk]
                a2, g2, t2 = inject(kind, wa, wg, wt, rng, donor)
                v44 = view(certify(PhysicsEngineV144, a2, g2, t2))
                v43 = view(certify(PhysicsEngineV143, a2, g2, t2))
                tgt = TARGET_LAW[kind]
                res = fault_results.setdefault(kind, {
                    "eligible": 0,
                    "detected_v144": 0, "detected_v143": 0,
                    "na_v144": 0, "na_v143": 0,
                    "law_status_v144": {}, "law_status_v143": {}})
                st44 = v44["statuses"].get(tgt)
                st43 = v43["statuses"].get(tgt)
                res["eligible"] += 1
                res["law_status_v144"][st44] = \
                    res["law_status_v144"].get(st44, 0) + 1
                res["law_status_v143"][st43] = \
                    res["law_status_v143"].get(st43, 0) + 1
                if st44 == "FAIL":
                    res["detected_v144"] += 1
                if st43 == "FAIL":
                    res["detected_v143"] += 1
                if st44 == "NOT_ASSESSED":
                    res["na_v144"] += 1
                if st43 == "NOT_ASSESSED":
                    res["na_v143"] += 1
        print(f"faults {s} done ({tested} windows)", flush=True)

    # ---------- Arm C ----------
    ts0, acc0, gyr0, lab0 = sessions["subject1"]
    wins0, _ = windows_from_session(ts0, acc0, gyr0, lab0)
    w0 = wins0[0]
    sham = [view(certify(PhysicsEngineV144, *w0)) for _ in range(SHAM_N)]
    sham_ok = all(
        s2["tier"] == sham[0]["tier"] and s2["failed"] == sham[0]["failed"]
        and s2["statuses"] == sham[0]["statuses"] for s2 in sham)

    elapsed = time.time() - t_start
    result = {
        "milestone": "6B.7",
        "detector": "s2s_physics_v1_4_4",
        "detector_revision": "6b.5",
        "holdout": "REALDISP UCI-305 ideal-placement, S5 BACK",
        "n_sessions": len(sessions),
        "n_windows_valid": n_win,
        "n_windows_null_excluded": n_null,
        "format": fmt,
        "arm_A": {
            "per_subject_v144": per_subj,
            "subject_mean_frr_v144": frr_boot,
            "per_subject_v143": per_subj43,
            "subject_mean_frr_v143": frr_boot43,
            "per_activity": act_frr,
            "law_fp_v144": law_fp,
            "law_fp_v143": law_fp_v43,
            "law_status_counts_v144": law_status_counts,
        },
        "arm_B": {"eligible_windows": elig_total,
                  "faults": fault_results},
        "arm_C_c11": {"n": SHAM_N, "identical": sham_ok},
        "elapsed_s": elapsed,
    }
    (OUT / "realdisp_holdout_results_6b7.json").write_text(
        json.dumps(result, indent=1, default=str))
    print("subject-mean FRR v144:", frr_boot)
    print("subject-mean FRR v143:", frr_boot43)
    print("law statuses:", law_status_counts)
    print("C11 identical:", sham_ok, f"({elapsed:.0f}s)")


if __name__ == "__main__":
    main()
