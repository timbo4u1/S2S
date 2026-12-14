#!/usr/bin/env python3
"""6B.4 dev diagnostic — candidate 6b.3 (v1.4.2) on WISDM (dev-exposed).

NOT a holdout evaluation. WISDM was consumed as the 6B.3 independent
holdout and is now development-exposed. Used only to measure the
development effect of check_pointwise_spike_v3:

  A. valid-data FRR / per-law false positives (fresh engine per window)
  B. injected severe-spike recall (+20/+50 m/s^2, eligible windows)

Usage: python3 wisdm_dev_eval_6b4.py [subject_stride] [max_subjects]
"""
import sys, json
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "detector_validity_6b3"))
from wisdm_holdout_eval import (load_subject, windows_from_blocks,
                                 median_dt_hz, certify, view, DATA)

from s2s_standard_v1_3.s2s_physics_v1_4_2 import PhysicsEngineV142
from s2s_standard_v1_3.s2s_physics_v1_4_1 import PhysicsEngineV141
from s2s_standard_v1_3.s2s_physics_v1_3 import PhysicsEngine

TIER_RANK = {"GOLD": 3, "SILVER": 2, "BRONZE": 1, "REJECTED": 0}

def deteriorated(v_old, v_new):
    if TIER_RANK.get(v_new["tier"], -1) < TIER_RANK.get(v_old["tier"], -1):
        return True
    return any(l not in set(v_old["failed"]) for l in v_new["failed"])

OUT = Path(__file__).resolve().parent
STRIDE = int(sys.argv[1]) if len(sys.argv) > 1 else 3
MAXSUBJ = int(sys.argv[2]) if len(sys.argv) > 2 else 99


def main():
    files = sorted((DATA / "raw/phone/accel").glob("*.txt"))[::STRIDE][:MAXSUBJ]
    # ---------- A. valid windows ----------
    n = 0
    law_fp = {"pointwise_jerk": 0}
    tier_det = 0           # windows where V142 fails a law V141 didn't
    frr_new = 0            # V142 has any law FAIL (valid-data rejection)
    frr_old = 0
    per_subj = {}
    spike_law_fp_new = 0
    spike_law_fp_old = 0
    for f in files:
        subj = int(f.name.split("_")[1])
        cnt = det = fp_n = fp_o = 0
        det_subj = 0
        for act, blks in load_subject(subj).items():
            for (a, g, t) in blks:
                for (wa, wg, wt, bi, wi) in windows_from_blocks([(a, g, t)]):
                    hz = median_dt_hz(wt)
                    r13 = view(certify(PhysicsEngine, wa, wg, wt, hz))
                    r_new = view(certify(PhysicsEngineV142, wa, wg, wt, hz))
                    n += 1; cnt += 1
                    if deteriorated(r13, r_new):
                        frr_new += 1; det_subj += 1
                    pj_n = "pointwise_jerk" in r_new["failed"]
                    pj_o = "pointwise_jerk" in r13["failed"]
                    spike_law_fp_new += pj_n
                    spike_law_fp_old += pj_o
                    new_fail_laws = set(r_new["failed"]) - set(r13["failed"])
                    if new_fail_laws:
                        det += 1
                        for l in new_fail_laws:
                            law_fp[l] = law_fp.get(l, 0) + 1
        per_subj[subj] = {"windows": cnt, "deteriorated": det_subj}
        print(f"subj {subj}: done ({cnt} windows)", flush=True)
    # ---------- B. injected +20/+50 spike recall on eligible windows ----------
    rng = np.random.default_rng(7)
    inj = {"20": [0, 0], "50": [0, 0]}   # offset -> [detected, total]
    done_subj = 0
    for f in files[:12]:
        subj = int(f.name.split("_")[1])
        blocks = []
        for act, blks in load_subject(subj).items():
            blocks.extend(blks)
        wins = []
        for (a, g, t) in blocks:
            wins.extend(windows_from_blocks([(a, g, t)]))
        rng.shuffle(wins)
        tested = 0
        for (wa, wg, wt, bi, wi) in wins:
            if tested >= 120:
                break
            hz = median_dt_hz(wt)
            base = view(certify(PhysicsEngineV142, wa, wg, wt, hz))
            if base["failed"]:
                continue  # eligible = clean assessed window
            for off in (20.0, 50.0):
                a2 = wa.copy()
                a2[128, 0] += off
                r = certify(PhysicsEngineV142, a2, wg, wt, hz)
                st = r.get("law_statuses", {})
                key = "20" if off == 20.0 else "50"
                inj[key][1] += 1
                # detected if pointwise_jerk FAIL or tier deteriorated vs base
                if st.get("pointwise_jerk") == "FAIL" or \
                   r.get("tier") != base.get("tier"):
                    inj[key][0] += 1
            tested += 1
        done_subj += 1
        print(f"inj subj {subj}: tested {tested}", flush=True)
    out = {
        "detector": "6b.3 (s2s_physics_v1_4_2)",
        "baseline": "6b.2 (s2s_physics_v1_4_1)",
        "dataset": "WISDM (dev-exposed post-6B.3)",
        "subject_stride": STRIDE,
        "windows": n,
        "valid_deteriorated_vs_v13_new": frr_new,
        "valid_frr_new": frr_new / n if n else None,
        "new_law_fail_windows_vs_v13": det,
        "pointwise_jerk_fp_new": spike_law_fp_new,
        "pointwise_jerk_fp_old": spike_law_fp_old,
        "new_law_fail_counts": law_fp,
        "injected_spike": inj,
        "per_subj": per_subj,
    }
    p = OUT / "wisdm_dev_eval_6b4.json"
    p.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "per_subj"},
                     indent=2))
    print("wrote", p)


if __name__ == "__main__":
    main()
