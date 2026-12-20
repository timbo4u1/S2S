# DROID Admission MVP — Case Study

**Status: internally validated single-dataset pilot.** No external
customer validation, no training-utility claim.

## Dataset

DROID `droid_100` (RLDS 1.0.0 + local HDF5): 100 episodes, 80 verified
RLDS↔HDF5 pairs, 20 RAW_UNAVAILABLE. Seven-dimensional actions
(6 joint velocities + 1 gripper position); units and reference frame
UNKNOWN; RLDS has no timestamps; camera synchronization NOT_ASSESSED.

## Stage-1 eligibility (`droid.stage1.v1`, frozen)

| Verdict | Count | Notes |
|---|---:|---|
| ADMISSIBLE | 76 | |
| CONDITIONAL | 4 | episodes 38, 55, 61, 78 — 3D WARNING findings carried as restrictions |
| INADMISSIBLE | 20 | unverified RLDS↔HDF5 pairs |

## Requirements-driven divergence (identical evidence)

| R | ADMISSIBLE | CONDITIONAL | BLOCKED | INADMISSIBLE |
|---|---:|---:|---:|---:|
| R1 unit-agnostic action prediction | 76 | 4 | 0 | 20 |
| R2 synchronized multimodal (camera sync + timestamps required) | 0 | 0 | 80 | 20 |
| R3 = R1 + forbidden plateau restrictions | 76 | 0 | 0 | 24 |

R2 demonstrates fail-closed behavior: camera/action synchronization is
NOT_ASSESSED, so every usable episode is BLOCKED — no synchronized
observations are invented. R3 demonstrates explicit rejection of
CONDITIONAL records via `forbidden_restrictions`.

## Independent re-verification (8.2.3, `s2s.rlds_verify.v1`)

- 100/100 RLDS episodes re-parsed from TFRecord shards and matched the
  frozen candidate manifest field-by-field (shard, file path, step
  counts, boundary flags, action/observation float counts → implied
  dims, image frame counts, reward counts). 0 parse failures; all
  shard length declarations conform.
- 100/100 HDF5 source files re-hashed (8.2.2 verifier).
- **Bounded coverage:** RLDS floating-point values were not re-unpacked
  in the 8.2.3 step (finiteness was established at 8.1/8.2.1); HDF5
  verification is file-level hashing, not content re-parse.
- Conditional acknowledgement records are SHA-256 **integrity** hashes —
  not signatures; the acknowledging actor is unattributed.

## Limitations

- Single dataset/profile; the public repo ships a synthetic demo
  profile, not the DROID artifacts (they contain local paths and
  upstream-license-sensitive content).
- Stage-1 selection preference ordering is a documented hypothesis
  (skip-action semantics UNKNOWN); it is not a validated quality score
  and has not been shown to improve behavior cloning.
- No physical robot task success is claimed or demonstrated.
