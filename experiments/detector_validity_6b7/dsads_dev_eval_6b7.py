#!/usr/bin/env python3
"""6B.7 — DSADS DEVELOPMENT evaluation of detector revision 6b.5
(s2s_physics_v1_4_4 / PhysicsEngineV144).

DSADS is development-exposed per the 6B.6 reclassification
(docs/research/DETECTOR_FAILURE_AUDIT_6B6.md). This is NOT a holdout
evaluation — it measures whether the two targeted corrections move
the dev metrics in the intended direction before the one-time
REALDISP run. Same signal contract, windowing, fault-injection
protocol, seeds and aggregation as the locked 6B.5 DSADS eval so
numbers are directly comparable.

Engines: v1.3 (frozen baseline), v143 (frozen 6b.4 candidate),
         v144 (6b.5 candidate under test).

Outputs:
  dsads_dev_results_6b7.json   — summary (FRR, faults, C11)
  dsads_dev_lawlog_6b7.jsonl   — per-window law outcomes for the two
                               changed laws (attribution/diagnostics)
"""
import sys, json, time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = Path(__file__).resolve().parent
DATA = Path("/Users/timbo/S2S_data/dsads/extracted/data")

FS = 25.0
WIN = 105
RNG_SEED = 20260716
MAX_FAULT_WINDOWS_PER_SESSION = 12
SHAM_N = 200
SEGMENT = "torso"

from s2s_standard_v1_3.s2s_physics_v1_4_4 import PhysicsEngineV144
from s2s_standard_v1_3.s2s_physics_v1_4_3 import PhysicsEngineV143
from s2s_standard_v1_3.s2s_physics_v1_4_2 import PhysicsEngineV142
from s2s_standard_v1_3.s2s_physics_v1_3 import PhysicsEngine
from subject_agg import SubjectAggregator

TIER_RANK = {"GOLD": 3, "SILVER": 2, "BRONZE": 1, "REJECTED": 0}
ACTIVITIES = [f"a{i:02d}" for i in range(1, 20)]
SUBJECTS = [f"p{i}" for i in range(1, 9)]


def load_session(subj, act):
    accs, gyrs = [], []
    for s in range(1, 61):
        d = np.loadtxt(DATA / act / subj / f"s{s:02d}.txt",
                       delimiter=",")
        accs.append(d[:, 0:3])
        gyrs.append(d[:, 3:6])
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


# ---------------- fault injection (locked protocol, unchanged) --------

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

    sessions = {}
    for subj in SUBJECTS:
        for act in ACTIVITIES:
            sessions[(subj, act)] = load_session(subj, act)
    print(f"loaded {len(sessions)} sessions", flush=True)

    # ---------- Arm A: natural valid-data FRR ----------
    agg = SubjectAggregator()          # deterioration vs v1.3 -> v144
    agg_v43 = SubjectAggregator()      # deterioration vs v1.3 -> v143
    act_frr = {}
    law_fp = {}
    law_fp_v43 = {}
    law_status_counts = {}             # v144 law-level outcomes
    n_win = 0
    lawlog = open(OUT / "dsads_dev_lawlog_6b7.jsonl", "w")
    for (subj, act), (ts, acc, gyr) in sessions.items():
        wins = windows_from_session(ts, acc, gyr)
        for wi, (wa, wg, wt) in enumerate(wins):
            v13 = certify(PhysicsEngine, wa, wg, wt)
            v43r = certify(PhysicsEngineV143, wa, wg, wt)
            v44r = certify(PhysicsEngineV144, wa, wg, wt)
            v13v, v43v, v44v = view(v13), view(v43r), view(v44r)
            n_win += 1
            agg.add_window(subj, act, deteriorated(v13v, v44v))
            agg_v43.add_window(subj, act, deteriorated(v13v, v43v))
            det = deteriorated(v13v, v44v)
            det43 = deteriorated(v13v, v43v)
            arow = act_frr.setdefault(act, [0, 0])
            arow[1] += 1
            if det:
                arow[0] += 1
                for l in set(v44v["failed"]) - set(v13v["failed"]):
                    law_fp[l] = law_fp.get(l, 0) + 1
            if det43:
                for l in set(v43v["failed"]) - set(v13v["failed"]):
                    law_fp_v43[l] = law_fp_v43.get(l, 0) + 1
            for law in ("pointwise_jerk", "intra_window_splice"):
                st = v44v["statuses"].get(law)
                law_status_counts.setdefault(law, {})
                law_status_counts[law][st] = \
                    law_status_counts[law].get(st, 0) + 1
            # compact per-window record for the two changed laws
            det44 = v44r.get("law_details", {})
            lawlog.write(json.dumps({
                "subj": subj, "act": act, "win": wi,
                "pw_status": v44v["statuses"].get("pointwise_jerk"),
                "pw": {k: det44.get("pointwise_jerk", {}).get(k)
                       for k in ("result", "skip", "spike_count",
                                 "excursion_coverage",
                                 "max_excursions_per_s",
                                 "n_excursions", "n_isolated_excursions",
                                 "n_unassessable_runs")},
                "sp_status": v44v["statuses"].get("intra_window_splice"),
                "sp": {k: det44.get("intra_window_splice", {}).get(k)
                       for k in ("result", "skip", "grid",
                                 "n_regime_blocks")},
                "tier": v44v["tier"], "det": det,
            }) + "\n")
        print(f"{subj}/{act}: {len(wins)} windows", flush=True)
    lawlog.close()

    per_subj = agg.finalize()
    per_subj43 = agg_v43.finalize()
    frr_boot = boot_ci([v["frr"] for v in per_subj.values()])
    frr_boot43 = boot_ci([v["frr"] for v in per_subj43.values()])

    # ---------- Arm B: fault injection ----------
    donor_pool = []
    keys = list(sessions.keys())
    for k in keys[::7]:
        ts, acc, gyr = sessions[k]
        for (wa, wg, wt) in windows_from_session(ts, acc, gyr)[::3]:
            donor_pool.append((wa, wg))
    print(f"donor pool: {len(donor_pool)}", flush=True)

    fault_results = {}
    jerk_diag = {}   # aggregate jerk diagnostics on spike injections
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
                r44 = certify(PhysicsEngineV144, a2, g2, t2)
                r43 = certify(PhysicsEngineV143, a2, g2, t2)
                v44, v43 = view(r44), view(r43)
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
                if tgt == "pointwise_jerk":
                    jd = r44.get("law_details", {}).get(
                        "pointwise_jerk", {})
                    agg_j = jerk_diag.setdefault(kind, {
                        "n": 0, "cov_sum": 0.0, "cov_max": 0.0,
                        "unassess_sum": 0, "na": 0})
                    agg_j["n"] += 1
                    agg_j["cov_sum"] += jd.get("excursion_coverage") or 0
                    agg_j["cov_max"] = max(
                        agg_j["cov_max"],
                        jd.get("excursion_coverage") or 0)
                    agg_j["unassess_sum"] += \
                        jd.get("n_unassessable_runs") or 0
                    if st44 == "NOT_ASSESSED":
                        agg_j["na"] += 1
        print(f"faults {subj}/{act} done ({tested} windows)", flush=True)

    # ---------- Arm C: C11 sham determinism ----------
    ts0, acc0, gyr0 = sessions[("p1", "a09")]
    w0 = windows_from_session(ts0, acc0, gyr0)[0]
    sham = [view(certify(PhysicsEngineV144, *w0)) for _ in range(SHAM_N)]
    sham_ok = all(
        s["tier"] == sham[0]["tier"] and s["failed"] == sham[0]["failed"]
        and s["statuses"] == sham[0]["statuses"] for s in sham)

    elapsed = time.time() - t_start
    result = {
        "milestone": "6B.7",
        "detector": "s2s_physics_v1_4_4",
        "detector_revision": "6b.5",
        "dataset_role": "DEVELOPMENT-EXPOSED (DSADS reclassified 6B.6)",
        "n_sessions": len(sessions),
        "n_windows": n_win,
        "arm_A": {
            "per_subject_v144": per_subj,
            "subject_mean_frr_v144": frr_boot,
            "per_subject_v143": per_subj43,
            "subject_mean_frr_v143": frr_boot43,
            "per_activity": {a: {"deteriorated": c,
                                 "windows": n_,
                                 "frr": c / n_ if n_ else None}
                             for a, (c, n_) in act_frr.items()},
            "law_fp_v144": law_fp,
            "law_fp_v143": law_fp_v43,
            "law_status_counts_v144": law_status_counts,
        },
        "arm_B": {"eligible_windows": elig_total,
                  "faults": fault_results,
                  "jerk_injection_diagnostics": jerk_diag},
        "arm_C_c11": {"n": SHAM_N, "identical": sham_ok},
        "elapsed_s": elapsed,
    }
    (OUT / "dsads_dev_results_6b7.json").write_text(
        json.dumps(result, indent=1, default=str))
    print("subject-mean FRR v144:", frr_boot)
    print("subject-mean FRR v143:", frr_boot43)
    print("law statuses:", law_status_counts)
    print("C11 identical:", sham_ok, f"({elapsed:.0f}s)")


if __name__ == "__main__":
    main()
