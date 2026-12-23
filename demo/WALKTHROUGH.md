# S2S Admission — Synthetic Demo Walkthrough

One-page guide to the public MVP demo. Everything runs with
**Python 3.9+ stdlib only** — no datasets, no external dependencies.

## 1. Inspect the profile

```bash
pip install -e ./admission-dist   # or run from admission-dist/ without installing
s2s-admission inspect --profile synthetic
```

Shows dataset identity, 6 episodes, eligibility counts
(2 ADMISSIBLE / 2 CONDITIONAL / 2 INADMISSIBLE), and — importantly —
the `known_limitations`: UNKNOWN units, absent timestamps, NOT_ASSESSED
camera sync. The tool surfaces what is *not* established, up front.

## 2. Assess

```bash
s2s-admission assess --profile synthetic
```

Reports verdict counts and checks declared eligibility verdicts
against hard evidence gates (`assess_consistent: true`).

## 3–5. Validate under three requirements docs

```bash
s2s-admission validate r1 --profile synthetic   # unit-agnostic requirements
s2s-admission validate r2 --profile synthetic   # camera-sync requirements
s2s-admission validate r3 --profile synthetic   # no-stale restrictions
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
s2s-admission manifest r1 --profile synthetic -o manifest.json
s2s-admission manifest r1 --profile synthetic -o manifest2.json
cmp manifest.json manifest2.json            # deterministic
python -m s2s_admission verify manifest.json --profile synthetic --requirements r1   # ALL CHECKS PASSED
```

`verify` re-checks the manifest self-hash, profile hash, per-record
identities, **re-hashes all 6 content files**, confirms conditional
restrictions/acknowledgements survived, **and recomputes every
admission decision** from the profile + requirements — `all_passed`
requires both integrity and `decisions_verified`. Tamper with any
field → exit 1.

## What to notice

- Every verdict has an explicit reason; exclusions are never silent.
- `BLOCKED_NOT_ESTABLISHED` ≠ `INADMISSIBLE`: "cannot verify" vs
  "proven ineligible".
- CONDITIONAL admissions carry their restrictions into the manifest.
- The manifest is a JSON file you can diff, hash, and archive.

Full transcript: [`transcript.txt`](transcript.txt).
Example manifest: [`manifest_r1.json`](manifest_r1.json).
