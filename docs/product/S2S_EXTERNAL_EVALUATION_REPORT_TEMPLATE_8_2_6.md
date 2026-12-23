# S2S External Evaluation — Report Template (8.2.6)

Reusable templates for an independent engineering evaluation of
`s2s-admission`. Replace every `[…]` placeholder. Do not include real
participant names in shared copies, private absolute paths, credentials,
or raw third-party dataset content. Synthetic fixtures must be labeled
synthetic. Report ALL scenarios — selective reporting invalidates the
evaluation.

---

## A. Cover sheet

| Field | Value |
|---|---|
| Evaluator team / role | […] |
| Evaluation dates | […] |
| Package artifact evaluated | `s2s-admission` version […], wheel sha256 […] / sdist sha256 […] |
| Python versions tested | […] |
| Dataset description | see §B |
| S2S-team interactions | count […], all logged in §H |
| Pre-registered expectations | file/date […] (must predate CLI runs) |

## B. Dataset & adapter description (T1)

| Item | Answer |
|---|---|
| Dataset name / version / license basis for use | […] |
| n episodes profiled | […] |
| Raw format(s) | […] |
| Adapter approach (language, LOC, structure) | […] |
| Profile file produced | path-hash only, no raw data […] |
| Adapter-side vs engine-side issues encountered | […] |

## C. Evidence mapping table (T2)

One row per evidence property the dataset has or lacks:

| Dataset property | `s2s.profile.v1` location | Value emitted | Faithful? (Y/N/lossy→describe) |
|---|---|---|---|
| e.g. action vector dim/units/frame | `episodes[].evidence.action_integrity` | […] | […] |
| e.g. timestamps | `…evidence.temporal.rlds_timestamps` | […] | […] |
| e.g. camera sync | `…evidence.temporal.camera_sync` | […] | […] |
| e.g. content integrity | `content_sha256` + `content_path` | […] | […] |
| Properties NOT expressible in schema | — | — | […] |

## D. Requirement specifications (T3)

For each requirements doc written (minimum two: permissive + tighter):

| Field | R-permissive | R-tight |
|---|---|---|
| experiment_id / version | […] | […] |
| requires.* (all fields) | […] | […] |
| acknowledge_conditional / conditional_policy | […] | […] |
| forbidden_restrictions | […] | […] |
| requirements sha256 (first 12) | […] | […] |

## E. Expected-vs-observed verdicts (T4)

Pre-registered expectations FIRST (submit/date), then observed:

| Scenario # (S1–S12 or custom) | Episode/record_id | Expected admission + reason | Observed admission + reason(s) | Match? | Discrepancy class (adapter/engine/doc/evaluator-error) | Explanation |
|---|---|---|---|---|---|---|
| S1 | […] | ADMISSIBLE | […] | | | |
| … | | | | | | |

**Every mismatch MUST have a non-empty explanation.** Unexplained
mismatches are reported as defects, not smoothed over.

## F. Integration-time measurements (T5)

| Metric | Value |
|---|---|
| Time to first successful install | […] |
| Time to first valid profile (`assess` runs) | […] |
| Adapter LOC / schema errors hit | […] / […] |
| Doc stalls (count + one-line each) | […] |
| Blocking questions to S2S team (verbatim in §H) | […] |
| Time to first manifest `verify` ALL-PASS | […] |
| Total evaluator effort | […] person-hours |

## G. Defects & reproducibility issues (T6)

| # | Severity (blocker/major/minor/cosmetic) | Class (adapter/engine/doc/other) | Description | Reproduction steps | Expected vs actual |
|---|---|---|---|---|---|
| 1 | | | | | |

Also record: failed test cases that were NOT defects (e.g., correct
fail-closed behavior that surprised the evaluator) — these are
findings, not bugs.

## H. S2S-team interaction log (T7)

| # | Timestamp | Question (verbatim) | Response given | Item marked assisted? |
|---|---|---|---|---|
| 1 | | | | |

## I. Manifest & verification evidence (T8)

| Check | Command | Result | Evidence |
|---|---|---|---|
| Determinism | two `manifest` runs + `cmp` | identical / differed | hashes […] |
| Verify clean | `verify manifest --profile … --requirements …` | ALL CHECKS PASSED / FAIL (`integrity_passed` + `decisions_verified`) | exit code […] |
| Tamper manifest field | edit + `verify` | detected / missed | exit code […] |
| Tamper content file | flip byte + `verify` | detected / missed | exit code […] |
| Absolute-path note | manifest hash across two install dirs | differed (expected) / identical | […] |

## J. Evaluator conclusions (T9)

1. Could you complete the evaluation unassisted? Where did you stall?
2. Did admission verdicts match your experiment intent? Any verdict
   you disagreed with — and why?
3. What did the tool surface about your data that your existing
   workflow missed (or didn't)?
4. Which manual data-prep steps did it eliminate? Which remain?
5. Would you integrate it into your real training pipeline? The
   smallest change that would make you say yes?
6. What would you pay for, if anything? (Record verbatim; do not lead.)

## K. Limitations & conflicts of interest (T10)

| Item | Disclosure |
|---|---|
| Dataset size / representativeness | […] |
| Evaluator relationship to S2S team | […] |
| Any S2S-team assistance received | […] (must match §H) |
| Results NOT generalizable because… | […] |
| Synthetic-fixture results used? (must be labeled) | […] |
| Known untested paths | […] |

**Signature:** evaluator name/role ________  date ________
S2S-team receipt: ________  date ________
