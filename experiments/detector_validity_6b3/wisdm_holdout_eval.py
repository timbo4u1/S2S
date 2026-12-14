#!/usr/bin/env python3
"""6B.3 — WISDM independent holdout evaluation of frozen detector 6b.2.

Protocol: docs/research/HOLDOUT_PROTOCOL_6B3.md (locked pre-evaluation).
One-time run; no detector/adapter/threshold modification.

Arms:
  A. natural valid-data FRR (6b.2 deterioration vs v1.3, 6B-identical def)
  B. controlled fault injection (locked parameter table)
  C. C11 sham re-certification determinism
Adapter unit-path eval lives in adapter_unit_eval_6b3.py.
"""
import sys, os, json, math, random, hashlib, time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
DATA = Path.home() / "S2S_data" / "wisdm"
OUT = Path(__file__).resolve().parent
WIN = 256
RNG_SEED = 20260715
MAX_FAULT_WINDOWS_PER_SUBJECT = 30
SHAM_N = 200
SEGMENT = "hand"

from s2s_standard_v1_3.s2s_physics_v1_4_1 import PhysicsEngineV141
from s2s_standard_v1_3.s2s_physics_v1_3 import PhysicsEngine

TIER_RANK = {"GOLD": 3, "SILVER": 2, "BRONZE": 1, "REJECTED": 0}

# target laws per preregistration / fault protocol
TARGET_LAWS = {
    "spike": ["pointwise_jerk", "jerk_bounds"],
    "step": ["step_discontinuity"],
    "freeze": ["sensor_freeze"],
    "splice": ["intra_window_splice"],
    "gap_session": ["timestamp_integrity"],
    "gap_intra": ["timestamp_integrity"],
    "jitter": ["timestamp_integrity"],
    "unit_a": [],
    "unit_g": [],
    "axis_swap": [],
}


def load_subject(subj):
    """Return {activity: (accel (n,3), gyro (n,3), ts_ns (n,))}.

    Gyro is paired to accel within each activity block by linear
    index mapping (streams have unsynchronized clocks — documented
    protocol limitation). Gyro inherits the accel timestamp clock.
    """
    def parse(path):
        rows = [l.strip().rstrip(";").split(",")
                for l in open(path) if l.strip()]
        ts = np.array([int(r[2]) for r in rows], dtype=np.int64)
        v = np.array([[float(r[3]), float(r[4]), float(r[5])]
                      for r in rows], dtype=float)
        acts = [r[1] for r in rows]
        # split into contiguous activity blocks
        blocks = []
        start = 0
        for i in range(1, len(acts) + 1):
            if i == len(acts) or acts[i] != acts[start]:
                blocks.append((acts[start], start, i))
                start = i
        return ts, v, blocks

    a_ts, a_v, a_blocks = parse(
        DATA / "raw/phone/accel" / f"data_{subj}_accel_phone.txt")
    g_ts, g_v, g_blocks = parse(
        DATA / "raw/phone/gyro" / f"data_{subj}_gyro_phone.txt")

    gmap = {}
    for act, s, e in g_blocks:
        gmap.setdefault(act, []).append((s, e))

    out = {}
    for act, s, e in a_blocks:
        na = e - s
        # gyro segments for this activity (in file order)
        cand = [seg for seg in gmap.get(act, [])]
        # pick the gyro block whose index position matches; WISDM has
        # exactly one block per activity per file
        if not cand:
            continue
        gs, ge = cand[0]
        ng = ge - gs
        if ng < WIN:
            continue
        # linear index map accel->gyro within the block
        idx = np.clip(np.round(
            np.arange(na) * (ng - 1) / max(na - 1, 1)).astype(int),
            0, ng - 1)
        gyro = g_v[gs:ge][idx]
        out.setdefault(act, []).append(
            (a_v[s:e], gyro, a_ts[s:e]))
    return out


def windows_from_blocks(blocks):
    """Non-overlapping 256-sample windows inside each block."""
    wins = []  # (accel, gyro, ts, block_id, win_index_in_block)
    for bi, (a, g, t) in enumerate(blocks):
        n = len(t)
        for s in range(0, n - WIN + 1, WIN):
            wins.append((a[s:s + WIN], g[s:s + WIN], t[s:s + WIN],
                         bi, s // WIN))
    return wins


def median_dt_hz(ts):
    d = np.diff(ts.astype(np.float64))
    pos = d[d > 0]
    if not len(pos):
        return 20.0
    med = float(np.median(pos))
    return round(1e9 / med, 1) if med > 0 else 20.0


def certify(engine_cls, a, g, ts, hz, prev_ts=None):
    """Fresh engine per certification — engine instances carry
    session state (_last_terminal_state); 6B harness semantics."""
    imu = {
        "timestamps_ns": [int(x) for x in ts],
        "accel": np.asarray(a, float).tolist(),
        "gyro": np.asarray(g, float).tolist(),
        "declared_hz": hz,
    }
    if prev_ts is not None:
        imu["_session_prev_ts_ns"] = int(prev_ts)
    return engine_cls().certify(imu, segment=SEGMENT,
                                device_id="wisdm_phone",
                                session_id="wisdm")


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

def inject(cond, a, g, ts, rng, donors):
    """Return (a2,g2,ts2,meta,extra) faulted copies."""
    a2, g2, ts2 = a.copy(), g.copy(), ts.copy()
    meta = {}
    extra = {}
    kind = cond[0]
    val = cond[1]
    n = len(ts)
    if kind == "spike":
        i = rng.randint(1, n - 2); ax = rng.randrange(3)
        sgn = rng.choice((-1, 1)); off = sgn * float(val)
        a2[i, ax] += off
        meta = {"sample_index": i, "axis": "xyz"[ax], "offset": off}
    elif kind == "step":
        mid = n // 2
        a2[mid:, 2] += float(val)
        meta = {"start": mid, "z_bias": float(val)}
    elif kind == "freeze":
        k = int(val)
        a2[n - k:] = a2[n - k - 1]
        g2[n - k:] = g2[n - k - 1]
        meta = {"k": k, "anchor": n - k - 1}
    elif kind == "splice":
        d = rng.choice(donors)
        h = n // 2
        a2[h:] = d[0][h:]
        g2[h:] = d[1][h:]
        meta = {"donor": d[2]}
    elif kind == "gap_intra":
        m = int(val)
        # need 256+m source samples; caller passes extended arrays
        ds = rng.randint(1, n - m - 1)
        keep = np.ones(n, dtype=bool)
        keep[ds:ds + m] = False
        ts2, a2, g2 = ts[keep], a[keep], g[keep]
        meta = {"deleted_start": ds, "m": m}
    elif kind == "jitter":
        sig_ns = float(val) * 1e6
        for _ in range(1000):
            noise = np.array([rng.gauss(0, sig_ns) for _ in range(n)])
            j = np.rint(ts.astype(float) + noise - noise[0]).astype(np.int64)
            if np.all(np.diff(j) > 0):
                ts2 = j
                break
        meta = {"sigma_ms": float(val)}
    elif kind == "unit_a":
        a2 = a2 / 9.81
        meta = {"op": "accel/9.81 as m/s2"}
    elif kind == "unit_g":
        g2 = g2 * (180.0 / math.pi)
        meta = {"op": "gyro*180/pi as rad/s"}
    elif kind == "axis_swap":
        a2[:, [0, 2]] = a2[:, [2, 0]]
        g2[:, [0, 2]] = g2[:, [2, 0]]
        meta = {"perm": "x<->z accel+gyro"}
    else:
        raise ValueError(kind)
    return a2, g2, ts2, meta, extra


def gap_session_prev(ts, m, hz):
    """Fake prev terminal ts implying m missing samples at boundary."""
    d = np.diff(ts.astype(float))
    pos = d[d > 0]
    med = float(np.median(pos)) if len(pos) else 1e9 / hz
    return int(ts[0] - (m + 1) * med)


def pair_metrics(orig, faulted, target_laws):
    """eligible/detected vs the window's own original certification."""
    os_, fs_ = orig["statuses"], faulted["statuses"]
    tgt_elig = tgt_det = False
    testable = [l for l in target_laws
                if os_.get(l) in ("PASS", "FAIL")
                and fs_.get(l) in ("PASS", "FAIL", "NOT_ASSESSED")]
    if target_laws:
        tgt_elig = any(os_.get(l) == "PASS" for l in target_laws)
        tgt_det = any(os_.get(l) == "PASS" and fs_.get(l) == "FAIL"
                      for l in target_laws)
    new_fail = any(l not in set(orig["failed"]) for l in faulted["failed"])
    tier_det = (TIER_RANK.get(faulted["tier"], -1)
                < TIER_RANK.get(orig["tier"], -1))
    return {"targeted_eligible": tgt_elig, "targeted_detected": tgt_det,
            "new_failure": new_fail, "tier_deteriorated": tier_det}


def boot_ci(rates, seed=RNG_SEED, n_boot=10000):
    """Subject-cluster bootstrap CI of the equal-weight subject mean."""
    vals = np.array([r for r in rates if r is not None], float)
    if not len(vals):
        return {"mean": None, "ci95": [None, None], "n_subjects": 0}
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for i in range(n_boot):
        means[i] = vals[rng.integers(0, len(vals), len(vals))].mean()
    return {"mean": float(vals.mean()),
            "ci95": [float(np.percentile(means, 2.5)),
                     float(np.percentile(means, 97.5))],
            "n_subjects": int(len(vals))}


def main():
    t0 = time.time()
    subjects = sorted({int(p.name.split("_")[1])
                       for p in (DATA / "raw/phone/accel").glob("*.txt")})
    limit = int(os.environ.get("WISDM_SUBJECT_LIMIT", "0"))
    if limit:
        subjects = subjects[:limit]
    print(f"subjects: {len(subjects)}", flush=True)

    
    # ---------- Arm A: natural valid-data ----------
    valid_records = []   # per-window compact records
    subj_stats = {}      # subj -> counters
    all_windows = {}     # subj -> list of window tuples (for faults/donors/sham)
    print("== loading + certifying valid windows ==", flush=True)
    for si, subj in enumerate(subjects):
        blocks = load_subject(subj)
        recs = []
        wins = []
        for act, blks in sorted(blocks.items()):
            for (a, g, t) in blks:
                ws = windows_from_blocks([(a, g, t)])
                prev_ts = None
                for (wa, wg, wt, bi, wi) in ws:
                    hz = median_dt_hz(wt)
                    # consecutive windows in same block: session ctx
                    r13 = certify(PhysicsEngine, wa, wg, wt, hz,
                                  prev_ts=prev_ts)
                    r42 = certify(PhysicsEngineV141, wa, wg, wt, hz,
                                  prev_ts=prev_ts)
                    v13, v42 = view(r13), view(r42)
                    det = deteriorated(v13, v42)
                    recs.append({
                        "s": subj, "act": act, "w": wi,
                        "t13": v13["tier"], "t42": v42["tier"],
                        "sc42": v42["score"],
                        "f13": v13["failed"], "f42": v42["failed"],
                        "na42": v42["na"],
                        "det": det})
                    wins.append((wa, wg, wt))
                    prev_ts = int(wt[-1])
        valid_records.extend(recs)
        all_windows[subj] = wins
        st = subj_stats.setdefault(subj, {"n": 0, "det": 0})
        st["n"] += len(recs)
        st["det"] += sum(r["det"] for r in recs)
        if si % 10 == 0:
            print(f"  subj {subj}: {len(recs)} windows "
                  f"({time.time()-t0:.0f}s)", flush=True)

    # ---------- Arm B: fault injection ----------
    CONDITIONS = (
        [("spike", v) for v in (5, 20, 50)]
        + [("step", v) for v in (2, 5)]
        + [("freeze", k) for k in (8, 16, 24, 32)]
        + [("splice", None)]
        + [("gap_session", m) for m in (1, 3, 10)]
        + [("gap_intra", m) for m in (1, 3, 10)]
        + [("jitter", s) for s in (1, 3, 6)]
        + [("unit_a", None), ("unit_g", None), ("axis_swap", None)]
    )
    # gap_session is handled separately (no array mutation)
    ARRAY_CONDS = [c for c in CONDITIONS if c[0] != "gap_session"]

    fault_counts = {c[0] + (f"_{c[1]}" if c[1] is not None else ""):
                    {"pairs": 0, "tgt_elig": 0, "tgt_det": 0,
                     "newfail": 0, "tier_det": 0,
                     "per_subj": {}}
                    for c in CONDITIONS}
    cond_names = {c[0] + (f"_{c[1]}" if c[1] is not None else ""): c
                  for c in CONDITIONS}

    print("== fault injection ==", flush=True)
    for subj in subjects:
        wins = all_windows[subj]
        if not wins:
            continue
        rng = random.Random(f"{RNG_SEED}:{subj}")
        donors = []
        for dsub in subjects:
            if dsub != subj and all_windows[dsub]:
                donors.append((all_windows[dsub][0][0],
                               all_windows[dsub][0][1], dsub))
        # up to MAX windows per subject, reused across conditions
        idxs = list(range(len(wins)))
        rng.shuffle(idxs)
        chosen = idxs[:MAX_FAULT_WINDOWS_PER_SUBJECT]
        for (a, g, t) in (wins[i] for i in chosen):
            hz = median_dt_hz(t)
            # original 6b.2 certification (single-window scope)
            o42 = view(certify(PhysicsEngineV141, a, g, t, hz))
            for cname, cond in cond_names.items():
                kind, val = cond
                if kind == "gap_session":
                    m = int(val)
                    prev = gap_session_prev(t, m, hz)
                    f42 = view(certify(PhysicsEngineV141, a, g, t, hz, prev_ts=prev))
                    # v1.3 has no session law; compare vs no-context cert
                    pm = pair_metrics(o42, f42, TARGET_LAWS[kind])
                    key = cname
                    fc = fault_counts[key]
                    fc["pairs"] += 1
                    srow = fc["per_subj"].setdefault(
                        str(subj), {"pairs": 0, "tgt_elig": 0,
                                     "tgt_det": 0, "newfail": 0,
                                     "tier_det": 0})
                    srow["pairs"] += 1
                    if pm["targeted_eligible"]:
                        fc["tgt_elig"] += 1; srow["tgt_elig"] += 1
                        fc["tgt_det"] += pm["targeted_detected"]
                        srow["tgt_det"] += pm["targeted_detected"]
                    fc["newfail"] += pm["new_failure"]
                    srow["newfail"] += pm["new_failure"]
                    fc["tier_det"] += pm["tier_deteriorated"]
                    srow["tier_det"] += pm["tier_deteriorated"]
                    continue
                if kind == "gap_intra":
                    # delete m consecutive samples mid-window; the
                    # remaining 256-m samples keep original timestamps
                    m = int(val)
                    ds = rng.randint(1, WIN - m - 1)
                    keep = np.ones(WIN, dtype=bool)
                    keep[ds:ds + m] = False
                    ta, aa, gg = t[keep], a[keep], g[keep]
                    f42 = view(certify(PhysicsEngineV141, aa, gg, ta, hz))
                    pm = pair_metrics(o42, f42, TARGET_LAWS[kind])
                else:
                    if kind == "splice" and not donors:
                        continue
                    a2, g2, t2, meta, _ = inject(cond, a, g, t, rng,
                                                 donors)
                    f42 = view(certify(PhysicsEngineV141, a2, g2, t2, hz))
                    pm = pair_metrics(o42, f42, TARGET_LAWS.get(kind, []))
                fc = fault_counts[cname]
                fc["pairs"] += 1
                srow = fc["per_subj"].setdefault(
                    str(subj), {"pairs": 0, "tgt_elig": 0, "tgt_det": 0,
                                 "newfail": 0, "tier_det": 0})
                srow["pairs"] += 1
                if pm["targeted_eligible"]:
                    fc["tgt_elig"] += 1; srow["tgt_elig"] += 1
                    fc["tgt_det"] += pm["targeted_detected"]
                    srow["tgt_det"] += pm["targeted_detected"]
                fc["newfail"] += pm["new_failure"]
                srow["newfail"] += pm["new_failure"]
                fc["tier_det"] += pm["tier_deteriorated"]
                srow["tier_deteriorated"] = srow.get("tier_deteriorated", 0)
                srow["tier_det"] += pm["tier_deteriorated"]
        print(f"  faults subj {subj} done ({time.time()-t0:.0f}s)",
              flush=True)

    # ---------- Arm C: C11 sham re-certification ----------
    print("== C11 sham ==", flush=True)
    sham_total = sham_ident = 0
    flat = [w for wins in all_windows.values() for w in wins]
    rng = random.Random(RNG_SEED + 1)
    for (a, g, t) in rng.sample(flat, min(SHAM_N, len(flat))):
        hz = median_dt_hz(t)
        r1 = certify(PhysicsEngineV141, a, g, t, hz)
        r2 = certify(PhysicsEngineV141, a, g, t, hz)
        same = (r1.get("tier") == r2.get("tier")
                and r1.get("law_statuses") == r2.get("law_statuses")
                and r1.get("physical_law_score")
                == r2.get("physical_law_score"))
        sham_total += 1
        sham_ident += int(same)

    # ---------- aggregates ----------
    n_win = len(valid_records)
    n_det = sum(r["det"] for r in valid_records)
    per_subj_frr = {str(s): (st["det"] / st["n"] if st["n"] else None)
                    for s, st in subj_stats.items()}
    frr_boot = boot_ci(list(per_subj_frr.values()))

    # per-law fail/NA rates on valid windows (6b.2)
    law_fail = {}
    law_na = {}
    law_tot = {}
    for r in valid_records:
        for l in r["f42"]:
            law_fail[l] = law_fail.get(l, 0) + 1
        for l in r["na42"]:
            law_na[l] = law_na.get(l, 0) + 1

    # tier transitions
    trans = {}
    for r in valid_records:
        k = f"{r['t13']}->{r['t42']}"
        trans[k] = trans.get(k, 0) + 1

    # splice FP detail: windows where intra_window_splice FAILed on valid
    splice_fp = [r for r in valid_records
                 if "intra_window_splice" in r["f42"]]
    jerk_fp = [r for r in valid_records if "pointwise_jerk" in r["f42"]]

    out = {
        "protocol": "HOLDOUT_PROTOCOL_6B3.md",
        "detector": "s2s_physics_v1_4_1 (6b.2)",
        "baseline_engine": "s2s_physics_v1_3",
        "dataset": "WISDM raw phone accel+gyro",
        "n_subjects": len(subjects),
        "n_valid_windows": n_win,
        "valid": {
            "window_frr": n_det / n_win if n_win else None,
            "subject_mean_frr": frr_boot["mean"],
            "ci95": frr_boot["ci95"],
            "n_subjects_with_windows": frr_boot["n_subjects"],
            "per_subject": per_subj_frr,
            "per_subject_counts": {str(s): dict(st)
                                   for s, st in subj_stats.items()},
            "tier_transitions": trans,
            "windows_deteriorated": n_det,
            "law_fail_counts_6b2": law_fail,
            "law_na_counts_6b2": law_na,
            "splice_law_fail_windows": len(splice_fp),
            "pointwise_jerk_fail_windows": len(jerk_fp),
            "splice_fp_records": splice_fp[:200],
            "deteriorated_records": [r for r in valid_records if r["det"]][:500],
        },
        "faults": fault_counts,
        "c11_sham": {"n": sham_total, "identical": sham_ident},
        "runtime_s": round(time.time() - t0, 1),
    }
    json.dump(out, open(OUT / "wisdm_holdout_6b3.json", "w"), indent=1)
    print(f"DONE {time.time()-t0:.0f}s -> wisdm_holdout_6b3.json",
          flush=True)


if __name__ == "__main__":
    main()
