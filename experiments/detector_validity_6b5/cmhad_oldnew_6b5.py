#!/usr/bin/env python3
"""6B.5 — C-MHAD exposed comparison: v1.3 / 6b.3 / 6b.4 engines.

Same frozen harness as 6B.1 (experiments/cmhad_part_b.py +
certify/evaluate_pair semantics). C-MHAD is development-exposed:
this is a transparent old-vs-new comparison, NOT independent
confirmation and NOT a tuning source.
"""
import sys, json, random
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO/"experiments"))
import numpy as np
import cmhad_part_b as pb
from s2s_standard_v1_3.s2s_physics_v1_3 import PhysicsEngine
from s2s_standard_v1_3.s2s_physics_v1_4 import PhysicsEngineV14
from s2s_standard_v1_3.s2s_physics_v1_4_2 import PhysicsEngineV142
from s2s_standard_v1_3.s2s_physics_v1_4_3 import PhysicsEngineV143

def certify(raw, cand, engine):
    imu_raw={"timestamps_ns":[int(x) for x in raw["timestamps_ns"]],
             "accel":raw["accel"].tolist(),"gyro":raw["gyro"].tolist()}
    return engine.certify(imu_raw=imu_raw,segment=pb.SEGMENT,
        device_id="C-MHAD-Shimmer3-waist",
        session_id=f"S{cand['subject']:02d}_T{cand['trial']:02d}")

def view(r): return pb.result_view(r)

def rates(pairs):
    def m(a,b):
        el=sum(1 for p in pairs if p.get(a)); dt=sum(1 for p in pairs if p.get(b))
        return {"eligible":el,"detected":dt,"rate":(dt/el if el else None)}
    return {"pairs":len(pairs),"errors":sum(1 for p in pairs if "error" in p),
            "primary":m("primary_eligible","primary_detected"),
            "targeted":m("targeted_eligible","targeted_detected"),
            "tier_deterioration":m("tier_eligible","tier_deteriorated")}

def main():
    cands,info=pb.load_candidates(smoke=False)
    step=max(1,len(cands)//400); selected=cands[::step][:400]
    conds=pb.build_conditions()
    engines={"v1.3_old":PhysicsEngine,"6b.3":PhysicsEngineV142,"6b.4":PhysicsEngineV143}
    out={"subset":{"selected":len(selected)},"valid_perwindow":[],"conditions":[]}
    # valid controls: all three engines, per-window detail
    valid=selected[::max(1,len(selected)//120)][:120]
    print("== valid controls ==",flush=True)
    for cand in valid:
        try: src=pb.get_source(cand,extra_samples=0)
        except Exception: continue
        row={"s":cand["subject"],"t":cand["trial"],"w":cand["window_index"]}
        for en,ecls in engines.items():
            r=certify(src,cand,ecls()); v=view(r)
            row[en]={"tier":v["tier"],"score":r.get("physical_law_score"),
                     "failed":v["failed"],"na":v["not_assessed"]}
        out["valid_perwindow"].append(row)
    for en in engines:
        tiers={}
        for r in out["valid_perwindow"]: tiers[r[en]["tier"]]=tiers.get(r[en]["tier"],0)+1
        print(" ",en,tiers,flush=True)
    rng=random.Random(pb.RNG_SEED)
    for cond in conds:
        kind=cond["fault_type"]; extra=int(cond["extra_samples"])
        pool=(pb.gap_candidates(selected,extra) if kind=="gap" else list(selected))
        per={en:[] for en in engines}
        for cand in pool:
            cid=pb._candidate_id(cand)
            try:
                src=pb.get_source(cand,extra_samples=extra)
                fraw,meta,donor=pb.apply_fault(cond,src,rng,cand,cands)
                ovs={};fvs={}
                for en,ecls in engines.items():
                    ovs[en]=view(certify(src,cand,ecls()))
                    fvs[en]=view(certify(fraw,cand,ecls()))
                for en in engines:
                    p=pb.evaluate_pair(ovs[en],fvs[en],cond.get("target_laws",[]))
                    per[en].append({"id":cid,"subject":cand["subject"],"trial":cand["trial"],
                        "window_index":cand["window_index"],
                        "primary_eligible":p["primary_eligible"],"primary_detected":p["primary_detected"],
                        "targeted_eligible":p["targeted_eligible"],"targeted_detected":p["targeted_detected"],
                        "tier_eligible":p["tier_eligible"],"tier_deteriorated":p["tier_deteriorated"],
                        "new_failures":p["new_failures"],
                        "original_tier":p["original_view"]["tier"],"faulted_tier":p["faulted_view"]["tier"]})
            except Exception as e:
                for en in engines: per[en].append({"id":cid,"error":f"{type(e).__name__}: {e}"})
        row={"condition":cond["name"],"fault_type":kind,"severity":cond["severity"],
             "role":cond["role"],"target_laws":cond.get("target_laws",[]),"engines":{}}
        for en,pairs in per.items():
            row["engines"][en]=rates(pairs)
            r=row["engines"][en]
            print(f"  {cond['name']:26s} {en}: prim {r['primary']['detected']}/{r['primary']['eligible']} "
                  f"targ {r['targeted']['detected']}/{r['targeted']['eligible']} "
                  f"tierdet {r['tier_deterioration']['detected']}/{r['tier_deterioration']['eligible']}",flush=True)
        out["conditions"].append(row)
    import hashlib
    out["sources"]={f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
        for f in ["s2s_standard_v1_3/s2s_physics_v1_3.py","s2s_standard_v1_3/s2s_physics_v1_4.py",
                  "s2s_standard_v1_3/s2s_physics_v1_4_1.py","experiments/cmhad_part_b.py"]}
    Path("experiments/detector_validity_6b5/cmhad_oldnew_6b5.json").write_text(json.dumps(out,indent=1,default=str))
    print("wrote experiments/detector_validity_6b5/cmhad_oldnew_6b5.json")

if __name__=="__main__": main()
