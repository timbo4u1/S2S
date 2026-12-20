# S2S Admission — Synthetic Demo Walkthrough

One-page guide to the public MVP demo. Everything runs from a repo
checkout with **Python 3.9+ stdlib only** — no installs, no datasets.

## 1. Inspect the profile

```bash
python -m s2s_admission inspect \
  --profile profiles/synthetic_profile/profile.json
```

Shows dataset identity, 6 episodes, eligibility counts
(2 ADMISSIBLE / 2 CONDITIONAL / 2 INADMISSIBLE), and — importantly —
the `known_limitations`: UNKNOWN units, absent timestamps, NOT_ASSESSED
camera sync. The tool surfaces what is *not* established, up front.

## 2. Assess

```bash
python -m s2s_admission assess --profile profiles/synthetic_profile/profile.json
```

Reports verdict counts and checks declared eligibility verdicts
against hard evidence gates (`assess_consistent: true`).

## 3–5. Validate under three requirements docs

```bash
R=profiles/synthetic_profile/requirements
P=profiles/synthetic_profile/profile.json
python -m s2s_admission validate $R/r1_unit_agnostic.json        --profile $P
python -m s2s_admission validate $R/r2_synchronized_camera.json  --profile $P
python -m s2s_admission validate $R/r3_no_stale.json             --profile $P
```

| R | Result | Why |
|---|---|---|
| R1 unit-agnostic | 2 ADMISSIBLE, 2 CONDITIONAL, 2 INADMISSIBLE | Needs only verified pairs + 8-dim actions + ≥50 steps |
| R2 camera sync | 4 BLOCKED_NOT_ESTABLISHED, 2 INADMISSIBLE | Timestamps ABSENT + camera sync NOT_ASSESSED → fail closed |
| R3 no-stale | 2 ADMISSIBLE, 1 CONDITIONAL, 3 INADMISSIBLE | `forbidden_restrictions:["STALE"]` rejects one CONDITIONAL episode |

Same evidence, three different admission outcomes — admission is a
function of (evidence × requirements), not a single quality score.

## 6–7. Manifest + verify

```bash
python -m s2s_admission manifest $R/r1_unit_agnostic.json --profile $P -o manifest.json
python -m s2s_admission manifest $R/r1_unit_agnostic.json --profile $P -o manifest2.json
cmp manifest.json manifest2.json            # deterministic
tamper() { python3 -c "import json;m=json.load(open('manifest.json'));m['episodes'][0]['record_id']='x';json.dump(m,open('manifest.json','w'))"; }
python -m s2s_admission verify manifest.json --profile $P   # ALL CHECKS PASSED
```

`verify` re-checks the manifest self-hash, profile hash, per-record
identities, **re-hashes all 6 content files**, and confirms conditional
restrictions/acknowledgements survived. Tamper with any field → exit 1.

## What to notice

- Every verdict has an explicit reason; exclusions are never silent.
- `BLOCKED_NOT_ESTABLISHED` ≠ `INADMISSIBLE`: "cannot verify" vs
  "proven ineligible".
- CONDITIONAL admissions carry their restrictions into the manifest.
- The manifest is a JSON file you can diff, hash, and archive.

Full transcript: [`transcript.txt`](transcript.txt).
Example manifest: [`manifest_r1.json`](manifest_r1.json).
