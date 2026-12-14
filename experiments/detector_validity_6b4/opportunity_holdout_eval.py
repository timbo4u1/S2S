#!/usr/bin/env python3
"""6B.4 — Opportunity UCIDataset one-time holdout evaluation of
detector revision 6b.3 (s2s_physics_v1_4_2).

Protocol: docs/research/HOLDOUT_PROTOCOL_6B4.md (locked pre-eval).
One-time run; no detector/adapter/threshold modification.

Signal contract (documented in protocol):
  accel = .dat cols 38-40 (BACK IMU), milli-g -> *0.00981 m/s^2
  gyro  = zeros (source unit "unknown" -> excluded, documented)
  ts    = col 1 MILLISEC * 1e6 -> timestamps_ns
  windows = non-overlapping 128 samples, NaN-free,
            Locomotion label constant in {1,2,4,5} -> valid

Arms:
  A. natural valid-data FRR (6b-identical deterioration vs v1.3)
  B. controlled fault injection (locked parameter table)
  C. C11 sham re-certification determinism
"""
import sys, json, hashlib, time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
OUT = Path(__file__).resolve().parent
DATA = Path("/Users/timbo/S2S_data/OpportunityUCIDataset/dataset")

WIN = 128
RNG_SEED = 20260715
MAX_FAULT_WINDOWS_PER_SESSION = 30
SHAM_N = 200
SEGMENT = "torso"
MG_TO_MS2 = 0.00981

from s2s_standard_v1_3.s2s_physics_v1_4_2 import PhysicsEngineV142
from s2s_standard_v1_3.s2s_physics_v1_3 import PhysicsEngine

TIER_RANK = {"GOLD": 3, "SILVER": 2, "BRONZE": 1, "REJECTED": 0}
VALID_LABELS = {1, 2, 4, 5}
ACT_NAME = {1: "stand", 2: "walk", 4: "sit", 5: "lie"}


def load_dat(path):
    """Return dict of arrays; accel already in m/s^2."""
    d = np.loadtxt(path)
    ts_ns = (d[:, 0] * 1e6).astype(np.int64)
    acc = d[:, 37:40] * MG_TO_MS2          # cols 38-40, milli-g -> m/s2
    loc = d[:, 243]                        # col 244 Locomotion
    return ts_ns, acc, loc


def windows_from_session(ts, acc, loc):
    """Non-overlapping WIN-sample windows; yields (a,g,ts,loc_label)
    for NaN-free windows with a constant valid locomotion label."""
    n = len(ts)
    out = []
    for s in range(0, n - WIN + 1, WIN):
        a = acc[s:s + WIN]
        t = ts[s:s + WIN]
        l = loc[s:s + WIN]
        if not np.isfinite(a).all():
            continue
        labs = set(int(x) for x in l)
        if len(labs) != 1 or next(iter(labs)) not in VALID_LABELS:
            continue
        g = np.zeros_like(a)   # gyro unit unknown -> zeros (documented)
        out.append((a, g, t, next(iter(labs))))
    return out


def certify(engine_cls, a, g, ts, prev_ts=None):
    """Fresh engine per certification — engine instances carry
    session state (_last_terminal_state); 6B harness semantics."""
    imu = {
        "timestamps_ns": [int(x) for x in ts],
        "accel": np.asarray(a, float).tolist(),
        "gyro": np.asarray(g, float).tolist(),
    }
    if prev_ts is not None:
        imu["_session_prev_ts_ns"] = int(prev_ts)
    return engine_cls().certify(imu, segment=SEGMENT,
                                device_id="opportunity",
                                session_id="opp", source_type="HIL_BIOLOGICAL")


def view(r):
    return {
        "tier": r.get("tier"),
        "score": r.get("physical_law_score"),
        "failed": sorted(r.get("laws_failed", [])),
        "na": sorted(r.get("laws_not_assessed", [])),
        "statuses": r.get("law_statuses", {}),
    }


def deteriorated(v_old, v_new):
    """6B-identical: tier rank drop vs old OR new law FAIL."""
    if TIER_RANK.get(v_new["tier"], -1) < TIER_RANK.get(v_old["tier"], -1):
        return True
    old_failed = set(v_old["failed"])
    return any(l not in old_failed for l in v_new["failed"])


# ---------------- fault injection (locked protocol) ----------------

def inject(kind, a, g, ts, rng):
    a2, g2, ts2 = a.copy(), g.copy(), ts.copy()
    n = len(ts)
    if kind == "spike20":
        a2[n // 2, 0] += 20.0
    elif kind == "spike50":
        a2[n // 2, 0] += 50.0
    elif kind == "step5":
        a2[n // 2:, 0] += 5.0
    elif kind == "step2":
        a2[n // 2:, 0] += 2.0
    elif kind == "freeze16":
        i = n // 2
        a2[i:i + 16] = a2[i - 1]
    elif kind == "splice":
        # second-half regime change: different mean level + variance
        seg = a2[n // 2:]
        a2[n // 2:] = seg * 0.3 + rng.normal(0, 0.15, seg.shape) \
            + np.array([2.0, -1.0, 0.5])
        g2[n // 2:] = rng.normal(0, 0.05, g2[n // 2:].shape)
    elif kind == "gap_session":
        pass  # handled via prev_ts at certify time
    elif kind == "jitter":
        ts2 = ts.astype(np.int64).copy()
        jitter = rng.normal(0, 3.0, n) * 1e6  # sigma=3ms in ns
        ts2 = ts2 + np.round(jitter).astype(np.int64)
        ts2 = np.maximum.accumulate(ts2)  # keep monotone-ish
    return a2, g2, ts2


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
    files = sorted(DATA.glob("S*-*.dat"))
    rng = np.random.default_rng(RNG_SEED)

    # ---------- Arm A: natural valid-data FRR ----------
    per_subj = {}
    act_frr = {}
    law_fp = {}
    n_win = 0
    per_subj_rows = {}
    for f in files:
        subj = f.name.split("-")[0]
        sess = f.stem
        ts, acc, loc = load_dat(f)
        wins = windows_from_session(ts, acc, loc)
        s_det = s_n = 0
        for (wa, wg, wt, lab) in wins:
            v13 = view(certify(PhysicsEngine, wa, wg, wt))
            v42 = view(certify(PhysicsEngineV142, wa, wg, wt))
            n_win += 1; s_n += 1
            if deteriorated(v13, v42):
                s_det += 1
                act = ACT_NAME.get(lab, str(lab))
                arow = act_frr.setdefault(act, [0, 0])
                arow[0] += 1; arow[1] += 1
                for l in set(v42["failed"]) - set(v13["failed"]):
                    law_fp[l] = law_fp.get(l, 0) + 1
            else:
                act = ACT_NAME.get(lab, str(lab))
                arow = act_frr.setdefault(act, [0, 0])
                arow[1] += 1
            per_subj_rows.setdefault(subj, []).append(
                {"session": sess, "act": ACT_NAME.get(lab, str(lab)),
                 "det": deteriorated(v13, v42)})
        agg = per_subj.setdefault(subj, {"windows": 0,
                                          "deteriorated": 0})
        agg["windows"] += s_n
        agg["deteriorated"] += s_det
        print(f"{sess}: {s_n} valid windows, {s_det} deteriorated",
              flush=True)

    per_subj_frr = {s: (v["deteriorated"] / v["windows"]
                        if v["windows"] else None)
                    for s, v in per_subj.items()}
    frr_boot = boot_ci(list(per_subj_frr.values()))
    act_res = {a: {"deteriorated": c - n_ + n_, "windows": n_,
                   "frr": (c - n_ + n_) / n_ if n_ else None}
               for a, (c, n_) in act_frr.items()}
    # fix: arow[0] counted only deteriorated; recompute properly below
    act_res = {}
    for a, (det, tot) in act_frr.items():
        act_res[a] = {"deteriorated": det, "windows": tot,
                      "frr": det / tot if tot else None}

    # ---------- Arm B: fault injection ----------
    fault_results = {}
    elig_total = 0
    for f in files:
        subj = f.name.split("-")[0]
        sess = f.stem
        ts, acc, loc = load_dat(f)
        wins = windows_from_session(ts, acc, loc)
        order = list(range(len(wins)))
        rng.shuffle(order)
        tested = 0
        for wi in order:
            if tested >= MAX_FAULT_WINDOWS_PER_SESSION:
                break
            wa, wg, wt, lab = wins[wi]
            base = view(certify(PhysicsEngineV142, wa, wg, wt))
            if base["failed"]:
                continue
            elig_total += 1
            for kind in ("spike20", "spike50", "step5", "step2",
                         "freeze16", "splice", "jitter"):
                a2, g2, t2 = inject(kind, wa, wg, wt, rng)
                r = certify(PhysicsEngineV142, a2, g2, t2)
                st = r.get("law_statuses", {})
                tgt = {
                    "spike20": "pointwise_jerk", "spike50": "pointwise_jerk",
                    "step5": "step_discontinuity", "step2": "step_discontinuity",
                    "freeze16": "sensor_freeze", "splice": "intra_window_splice",
                    "jitter": "timestamp_integrity",
                }[kind]
                row = fault_results.setdefault(kind, {"detected": 0,
                                                       "total": 0,
                                                       "law_na": 0})
                row["total"] += 1
                if st.get(tgt) == "FAIL":
                    row["detected"] += 1
                elif st.get(tgt) == "NOT_ASSESSED":
                    row["law_na"] += 1
            tested += 1
        print(f"inj {sess}: tested {tested}", flush=True)

    # session-context gap: contiguous window pairs, m=10 missing samples
    gap_res = {"m10_fail": 0, "m10_total": 0, "clean_pass": 0,
               "clean_total": 0}
    for f in files[:8]:
        ts, acc, loc = load_dat(f)
        # build raw (unfiltered) consecutive 128-windows for gap test
        n = len(ts)
        for s in range(0, min(n - 2 * WIN, 4 * WIN), WIN):
            a1 = acc[s:s + WIN]; t1 = ts[s:s + WIN]
            a2 = acc[s + WIN:s + 2 * WIN]; t2 = ts[s + WIN:s + 2 * WIN]
            if not (np.isfinite(a1).all() and np.isfinite(a2).all()):
                continue
            g = np.zeros_like(a1)
            # clean contiguous pair on one engine
            eng = PhysicsEngineV142()
            eng.certify(imu_raw={"timestamps_ns": t1.tolist(),
                                 "accel": a1.tolist(), "gyro": g.tolist()},
                        segment=SEGMENT, device_id="opp",
                        session_id="gap", source_type="HIL_BIOLOGICAL")
            r_clean = eng.certify(
                imu_raw={"timestamps_ns": t2.tolist(),
                         "accel": a2.tolist(), "gyro": g.tolist()},
                segment=SEGMENT, device_id="opp", session_id="gap",
                source_type="HIL_BIOLOGICAL")
            gap_res["clean_total"] += 1
            if r_clean["law_statuses"].get("timestamp_integrity") != "FAIL":
                gap_res["clean_pass"] += 1
            # m=10: shift second window stamps by +10 sample periods
            dt_med = float(np.median(np.diff(t2[t2 > t2[0]]))) \
                if len(t2) > 2 else 33e6
            t2g = t2 + int(round(10 * dt_med))
            eng = PhysicsEngineV142()
            eng.certify(imu_raw={"timestamps_ns": t1.tolist(),
                                 "accel": a1.tolist(), "gyro": g.tolist()},
                        segment=SEGMENT, device_id="opp",
                        session_id="gap", source_type="HIL_BIOLOGICAL")
            r_gap = eng.certify(
                imu_raw={"timestamps_ns": t2g.tolist(),
                         "accel": a2.tolist(), "gyro": g.tolist()},
                segment=SEGMENT, device_id="opp", session_id="gap",
                source_type="HIL_BIOLOGICAL")
            gap_res["m10_total"] += 1
            if r_gap["law_statuses"].get("timestamp_integrity") == "FAIL":
                gap_res["m10_fail"] += 1

    # ---------- Arm C: C11 determinism ----------
    c11 = {"total": 0, "identical": 0}
    ts, acc, loc = load_dat(files[0])
    wins0 = windows_from_session(ts, acc, loc)
    if wins0:
        wa, wg, wt, _ = wins0[0]
        sigs = []
        for _ in range(SHAM_N):
            r = certify(PhysicsEngineV142, wa, wg, wt)
            sigs.append((r.get("tier"),
                         tuple(sorted(r.get("laws_failed", []))),
                         tuple(sorted(r.get("laws_not_assessed", [])))))
        c11["total"] = SHAM_N
        c11["identical"] = sum(1 for s in sigs if s == sigs[0])

    out = {
        "milestone": "6B.4", "detector": "6b.3",
        "detector_module": "s2s_physics_v1_4_2.py",
        "detector_sha256": "5a750a6302f36f498f161798558f36aa3041dbfce86837c5ccadc08220092ef8",
        "holdout": "Opportunity UCIDataset",
        "holdout_root": str(DATA),
        "protocol": "docs/research/HOLDOUT_PROTOCOL_6B4.md",
        "arm_A_valid_frr": {
            "windows": n_win,
            "per_subject": per_subj,
            "per_subject_frr": per_subj_frr,
            "subject_mean_frr": frr_boot["mean"],
            "ci95": frr_boot["ci95"],
            "n_subjects": frr_boot["n_subjects"],
            "by_activity": act_res,
            "new_law_fail_counts": law_fp,
        },
        "arm_B_fault_injection": fault_results,
        "arm_C_session_gap": gap_res,
        "arm_D_c11": c11,
        "per_window_rows": per_subj_rows,
        "eligible_injection_windows": elig_total,
        "runtime_s": round(time.time() - t_start, 1),
    }
    p = OUT / "opportunity_holdout_6b4.json"
    p.write_text(json.dumps(out, indent=2, default=str))
    print("\n=== SUMMARY ===")
    print("windows:", n_win, "subjects:", frr_boot["n_subjects"])
    print("subject-mean FRR:", frr_boot["mean"], "CI95:", frr_boot["ci95"])
    print("by_activity:", json.dumps(act_res, indent=1))
    print("law_fp:", law_fp)
    print("faults:", json.dumps(fault_results, indent=1))
    print("gap:", gap_res, "c11:", c11)
    print("wrote", p)


if __name__ == "__main__":
    main()
