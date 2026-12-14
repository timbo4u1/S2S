#!/usr/bin/env python3
"""6B.2 — PAMAP2 permitted-development evaluation.

PAMAP2 is a permitted DEVELOPMENT source (not an acceptance
evaluation dataset). Uses:

  1. Valid-data audit: certify real PAMAP2 windows (hand IMU,
     acc16g m/s^2 + gyro rad/s as documented) with the 6b.2 engine —
     false-rejection proxy on real human motion, including natural
     activity-transition and high-impact (rope jumping/running)
     windows as C4 controls.
  2. Dev fault injection: medium/large steps, splice, spike injected
     into PAMAP2 windows to measure recall on REAL signal contexts
     (separate from synthetic-battery results).

No C-MHAD or MM-Fit data is used here.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "cross_embodiment" / "milestone_3g"))

import pamap2  # noqa: E402
from s2s_standard_v1_3.s2s_physics_v1_4_1 import PhysicsEngineV141  # noqa: E402

WIN = 256
STRIDE = 256
DATA = Path.home() / "S2S_data" / "pamap2"
OUT = REPO / "experiments" / "detector_validity_6b2" / "pamap2_dev_eval_6b2.json"

# PAMAP2 activity ids (official protocol)
ACT = {0: "transient", 1: "lying", 2: "sitting", 3: "standing",
       4: "walking", 5: "running", 6: "cycling", 7: "nordic_walking",
       8: "ascending_stairs", 9: "descending_stairs",
       10: "vacuum_cleaning", 11: "rope_jumping", 12: "brushing_teeth"}
HIGH_IMPACT = {5, 11}          # running, rope jumping
TRANSIENT = {0}


def windows_for_subject(path):
    """Yield (start, end, activity_ids_window) for hand IMU."""
    sd = pamap2.load_subject(path)
    dev = sd.devices["hand"]
    acc = np.asarray(dev["acc16g"], float)
    gyr = np.asarray(dev["gyro"], float)
    ts = np.asarray(sd.timestamps_s, float)
    acts = np.asarray(sd.activity_ids, int)
    n = min(len(acc), len(gyr), len(ts), len(acts))
    for s in range(0, n - WIN + 1, STRIDE):
        e = s + WIN
        yield s, e, acc[s:e], gyr[s:e], ts[s:e], acts[s:e]


def imu_of(acc, gyr, ts):
    return {
        "timestamps_ns": [int(round(t * 1e9)) for t in ts],
        "accel": np.asarray(acc, float).tolist(),
        "gyro": np.asarray(gyr, float).tolist(),
        "declared_hz": 100.0,
    }


def certify(acc, gyr, ts):
    return PhysicsEngineV141().certify(
        imu_raw=imu_of(acc, gyr, ts), segment="hand",
        device_id="pamap2_hand", session_id="dev", source_type="REAL_DATA")


def main():
    files = pamap2.subject_files(str(DATA))
    rng = np.random.default_rng(20260714)

    valid = {"pure": [], "transition": [], "high_impact": []}
    faults = []
    donor_pool = []

    for path in files:
        sid = path.stem
        for s, e, acc, gyr, ts, acts in windows_for_subject(path):
            uniq = set(int(a) for a in acts)
            if len(uniq) != 1:
                cat = "transition"
            elif uniq & HIGH_IMPACT:
                cat = "high_impact"
            elif uniq & TRANSIENT:
                continue
            else:
                cat = "pure"
            rec = {"subject": sid, "start": int(s),
                   "activities": sorted(uniq)}
            if cat == "transition" and len(valid["transition"]) < 120:
                valid["transition"].append(rec | {"acc": acc, "gyr": gyr,
                                                  "ts": ts})
            elif cat == "high_impact" and len(valid["high_impact"]) < 120:
                valid["high_impact"].append(rec | {"acc": acc, "gyr": gyr,
                                                   "ts": ts})
            elif cat == "pure":
                if len(valid["pure"]) < 240:
                    valid["pure"].append(rec | {"acc": acc, "gyr": gyr,
                                                "ts": ts})
                donor_pool.append((sid, s, acc, gyr, ts))

    print(f"valid windows: pure={len(valid['pure'])} "
          f"transition={len(valid['transition'])} "
          f"impact={len(valid['high_impact'])} donors={len(donor_pool)}")

    # ---- 1. valid-data audit ----
    audit = {}
    for cat, rows in valid.items():
        tiers, law_fails, law_na = {}, {}, {}
        n_fail_windows = 0
        for r in rows:
            res = certify(r["acc"], r["gyr"], r["ts"])
            tiers[res["tier"]] = tiers.get(res["tier"], 0) + 1
            for law in res.get("laws_failed", []):
                law_fails[law] = law_fails.get(law, 0) + 1
            for law in res.get("laws_not_assessed", []):
                law_na[law] = law_na.get(law, 0) + 1
            if res.get("laws_failed"):
                n_fail_windows += 1
        audit[cat] = {"n": len(rows), "tiers": tiers,
                      "windows_with_any_law_fail": n_fail_windows,
                      "law_fail_counts": law_fails,
                      "law_not_assessed_counts": law_na}
        print(cat, tiers, "failwin", n_fail_windows,
              "topfails", sorted(law_fails.items(),
                                 key=lambda kv: -kv[1])[:5])

    # ---- 2. dev fault injection on PAMAP2 windows ----
    # sample up to 60 pure windows for injection
    inj_rows = valid["pure"][:60] + valid["transition"][:20] \
        + valid["high_impact"][:20]
    rng.shuffle(inj_rows)
    inj_rows = inj_rows[:80]

    def run_fault(name, mutator):
        det = {"n": 0, "law_fail": 0, "tier_deteriorated": 0,
               "orig_tiers": {}, "fail_tiers": {}}
        for r in inj_rows:
            acc = np.array(r["acc"], float).copy()
            gyr = np.array(r["gyr"], float).copy()
            ts = np.array(r["ts"], float).copy()
            orig = certify(acc, gyr, ts)
            mutator(acc, gyr, ts, r)
            res = certify(acc, gyr, ts)
            det["n"] += 1
            det["orig_tiers"][orig["tier"]] = \
                det["orig_tiers"].get(orig["tier"], 0) + 1
            det["fail_tiers"][res["tier"]] = \
                det["fail_tiers"].get(res["tier"], 0) + 1
            RANK = {"GOLD": 3, "SILVER": 2, "BRONZE": 1,
                    "REJECTED": 0, "UNVERIFIED": -1}
            newfails = [f for f in res.get("laws_failed", [])
                        if f not in orig.get("laws_failed", [])]
            if newfails:
                det["law_fail"] += 1
            if (RANK.get(res["tier"], -1)
                    < RANK.get(orig["tier"], -1)) or newfails:
                det["tier_deteriorated"] += 1
        det["name"] = name
        return det

    def m_step2(acc, gyr, ts, r):
        acc[WIN // 2:, 2] += 2.0
    def m_step5(acc, gyr, ts, r):
        acc[WIN // 2:, 2] += 5.0
    def m_step5vec(acc, gyr, ts, r):
        acc[WIN // 2:] += np.array([3.0, -4.0, 0.0])
    def m_spike20(acc, gyr, ts, r):
        acc[WIN // 2, 0] += 20.0
    def m_splice(acc, gyr, ts, r):
        # second half from an independent PAMAP2 window (other subject)
        others = [d for d in donor_pool
                  if d[0] != r["subject"]]
        sid, s, dacc, dgyr, dts = others[
            int(rng.integers(len(others)))]
        acc[WIN // 2:] = dacc[WIN // 2:]
        gyr[WIN // 2:] = dgyr[WIN // 2:]

    fault_results = [
        run_fault("step_p2_z", m_step2),
        run_fault("step_p5_z", m_step5),
        run_fault("step_vec5", m_step5vec),
        run_fault("spike_20", m_spike20),
        run_fault("splice_midpoint", m_splice),
    ]
    for f in fault_results:
        print(f["name"], f["n"], "lawfail", f["law_fail"],
              "tierdet", f["tier_deteriorated"])

    out = {
        "engine": "s2s_physics_v1_4_1 (6b.2)",
        "data": "PAMAP2 hand IMU acc16g+gyro, 100Hz nominal, "
                "permitted development source",
        "window": WIN, "stride": STRIDE,
        "subjects": [p.stem for p in files],
        "valid_audit": audit,
        "fault_injection": fault_results,
        "activity_ids": ACT,
    }
    OUT.write_text(json.dumps(out, indent=1, default=str))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
