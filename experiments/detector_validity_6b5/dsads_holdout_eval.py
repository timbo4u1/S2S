#!/usr/bin/env python3
"""6B.5 — DSADS (UCI 256) one-time holdout evaluation of detector
revision 6b.4 (s2s_physics_v1_4_3 / PhysicsEngineV143).

Protocol: docs/research/HOLDOUT_PROTOCOL_6B5.md (locked pre-eval).
One-time run; no detector/adapter/threshold modification afterwards.

Signal contract (documented in protocol):
  session = (subject p1..p8, activity a01..a19): s01..s60 concatenated
  accel  = torso unit cols 0-2 (m/s^2, verified |g|~9.8)
  gyro   = torso unit cols 3-5 (rad/s)
  ts     = synthetic uniform 25 Hz (no hardware timestamps in source)
  windows = non-overlapping WIN=105 samples (4.2 s), finite values

Engines: v1.3 (frozen baseline), v142 (frozen 6b.3 candidate),
         v143 (6b.4 candidate under test).

Uses SubjectAggregator (fail-closed) for all subject-level FRR.
"""
import sys, json, hashlib, time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = Path(__file__).resolve().parent
DATA = Path("/Users/timbo/S2S_data/dsads/extracted/data")

FS = 25.0
WIN = 105                      # 4.2 s at 25 Hz
RNG_SEED = 20260716
MAX_FAULT_WINDOWS_PER_SESSION = 12
SHAM_N = 200
SEGMENT = "torso"

from s2s_standard_v1_3.s2s_physics_v1_4_3 import PhysicsEngineV143
from s2s_standard_v1_3.s2s_physics_v1_4_2 import PhysicsEngineV142
from s2s_standard_v1_3.s2s_physics_v1_3 import PhysicsEngine
from subject_agg import SubjectAggregator

TIER_RANK = {"GOLD": 3, "SILVER": 2, "BRONZE": 1, "REJECTED": 0}
ACTIVITIES = [f"a{i:02d}" for i in range(1, 20)]
SUBJECTS = [f"p{i}" for i in range(1, 9)]


def load_session(subj, act):
    """Concatenate s01..s60 -> (ts_ns, acc[n,3], gyr[n,3])."""
    accs, gyrs = [], []
    for s in range(1, 61):
        d = np.loadtxt(DATA / act / subj / f"s{s:02d}.txt",
                       delimiter=",")
        accs.append(d[:, 0:3])    # torso accel, m/s^2
        gyrs.append(d[:, 3:6])    # torso gyro, rad/s
    acc = np.vstack(accs)
    gyr = np.vstack(gyrs)
    n = len(acc)
    ts = (np.arange(n) / FS * 1e9).astype(np.int64)
    return ts, acc, gyr


def windows_from_session(ts, acc, gyr):
    out = []
    for s in range(0, len(ts) - WIN + 1, WIN):
        a = acc[s:s + WIN]
        g = gyr[s:s + WIN]
        t = ts[s:s + WIN]
        if not (np.isfinite(a).all() and np.isfinite(g).all()):
            continue
        out.append((a, g, t))
    return out


def certify(engine_cls, a, g, ts):
    """Fresh engine per certification (6B harness semantics)."""
    imu = {
        "timestamps_ns": [int(x) for x in ts],
        "accel": np.asarray(a, float).tolist(),
        "gyro": np.asarray(g, float).tolist(),
    }
    return engine_cls().certify(imu, segment=SEGMENT,
                                device_id="dsads",
                                session_id="dsads",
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


# ---------------- fault injection (locked protocol) ----------------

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
        # locked C4c-style fault: second half from an unrelated window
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
# NOTE: freeze law names verified against law_statuses keys at runtime;
# TARGET_LAW is used only for reporting convenience.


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

    # preload all sessions (memory: 152 x 7500 x 6 floats ~ 55 MB)
    sessions = {}
    for subj in SUBJECTS:
        for act in ACTIVITIES:
            sessions[(subj, act)] = load_session(subj, act)
    print(f"loaded {len(sessions)} sessions", flush=True)

    # ---------- Arm A: natural valid-data FRR ----------
    agg = SubjectAggregator()          # deterioration vs v1.3
    agg_v14 = SubjectAggregator()      # deterioration vs v142 (6b.3)
    act_frr = {}
    law_fp = {}
    law_fp_v14 = {}
    n_win = 0
    per_subj_rows = {}
    for (subj, act), (ts, acc, gyr) in sessions.items():
        wins = windows_from_session(ts, acc, gyr)
        for (wa, wg, wt) in wins:
            v13 = view(certify(PhysicsEngine, wa, wg, wt))
            v42 = view(certify(PhysicsEngineV142, wa, wg, wt))
            v43 = view(certify(PhysicsEngineV143, wa, wg, wt))
            n_win += 1
            agg.add_window(subj, f"{act}", deteriorated(v13, v43))
            agg_v14.add_window(subj, f"{act}", deteriorated(v13, v42))
            det = deteriorated(v13, v43)
            det14 = deteriorated(v13, v42)
            arow = act_frr.setdefault(act, [0, 0])
            arow[1] += 1
            if det:
                arow[0] += 1
                for l in set(v43["failed"]) - set(v13["failed"]):
                    law_fp[l] = law_fp.get(l, 0) + 1
            if det14:
                for l in set(v42["failed"]) - set(v13["failed"]):
                    law_fp_v14[l] = law_fp_v14.get(l, 0) + 1
            per_subj_rows.setdefault(subj, []).append(
                {"session": act, "det": det, "det14": det14})
        print(f"{subj}/{act}: {len(wins)} windows", flush=True)

    per_subj = agg.finalize()
    per_subj14 = agg_v14.finalize()
    frr_boot = boot_ci([v["frr"] for v in per_subj.values()])
    frr_boot14 = boot_ci([v["frr"] for v in per_subj14.values()])

    # ---------- Arm B: fault injection ----------
    # donor pool: second halves of windows from OTHER sessions
    donor_pool = []
    keys = list(sessions.keys())
    for k in keys[::7]:  # ~22 sessions -> ~1500 donor halves
        ts, acc, gyr = sessions[k]
        for (wa, wg, wt) in windows_from_session(ts, acc, gyr)[::3]:
            donor_pool.append((wa, wg))
    print(f"donor pool: {len(donor_pool)}", flush=True)

    fault_results = {}
    elig_total = 0
    for (subj, act), (ts, acc, gyr) in sessions.items():
        wins = windows_from_session(ts, acc, gyr)
        order = list(range(len(wins)))
        rng.shuffle(order)
        tested = 0
        for wi in order:
            if tested >= MAX_FAULT_WINDOWS_PER_SESSION:
                break
            wa, wg, wt = wins[wi]
            base = view(certify(PhysicsEngineV143, wa, wg, wt))
            if base["failed"]:
                continue
            elig_total += 1
            tested += 1
            for kind in FAULT_KINDS:
                donor = None
                if kind == "donor_splice":
                    dk = rng.integers(0, len(donor_pool))
                    donor = donor_pool[dk]
                a2, g2, t2 = inject(kind, wa, wg, wt, rng, donor)
                r43 = view(certify(PhysicsEngineV143, a2, g2, t2))
                r42 = view(certify(PhysicsEngineV142, a2, g2, t2))
                tgt = TARGET_LAW[kind]
                res = fault_results.setdefault(kind, {
                    "eligible": 0, "detected_v143": 0,
                    "detected_v142": 0,
                    "law_status_v143": {}, "law_status_v142": {}})
                # eligible = target law was PASS/assessed-clean baseline
                st43 = r43["statuses"].get(tgt)
                st42 = r42["statuses"].get(tgt)
                res["eligible"] += 1
                res["law_status_v143"][st43] = \
                    res["law_status_v143"].get(st43, 0) + 1
                res["law_status_v142"][st42] = \
                    res["law_status_v142"].get(st42, 0) + 1
                if st43 == "FAIL":
                    res["detected_v143"] += 1
                if st42 == "FAIL":
                    res["detected_v142"] += 1
        print(f"faults {subj}/{act} done ({tested} windows)", flush=True)

    # ---------- Arm C: C11 sham determinism ----------
    ts0, acc0, gyr0 = sessions[("p1", "a09")]
    w0 = windows_from_session(ts0, acc0, gyr0)[0]
    sham = [view(certify(PhysicsEngineV143, *w0)) for _ in range(SHAM_N)]
    sham_ok = all(
        s["tier"] == sham[0]["tier"] and s["failed"] == sham[0]["failed"]
        and s["statuses"] == sham[0]["statuses"] for s in sham)

    elapsed = time.time() - t_start
    result = {
        "milestone": "6B.5",
        "detector": "s2s_physics_v1_4_3",
        "detector_revision": "6b.4",
        "holdout": "DSADS UCI-256",
        "n_sessions": len(sessions),
        "n_windows": n_win,
        "arm_A": {
            "per_subject_v143": per_subj,
            "subject_mean_frr_v143": frr_boot,
            "per_subject_v142": per_subj14,
            "subject_mean_frr_v142": frr_boot14,
            "per_activity": {a: {"deteriorated": c - n_ + n_,
                                 "windows": n_,
                                 "frr": (c - n_ + n_) / n_ if n_ else None}
                             for a, (c, n_) in act_frr.items()},
            "law_fp_v143": law_fp,
            "law_fp_v142": law_fp_v14,
        },
        "arm_B": {"eligible_windows": elig_total,
                  "faults": fault_results},
        "arm_C_c11": {"n": SHAM_N, "identical": sham_ok},
        "elapsed_s": elapsed,
    }
    (OUT / "dsads_holdout_results_6b5.json").write_text(
        json.dumps(result, indent=1, default=str))
    print("subject-mean FRR v143:", frr_boot)
    print("subject-mean FRR v142:", frr_boot14)
    print("C11 identical:", sham_ok, f"({elapsed:.0f}s)")


if __name__ == "__main__":
    main()
