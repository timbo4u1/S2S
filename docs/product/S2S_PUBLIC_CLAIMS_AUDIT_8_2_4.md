# S2S Public Claims Audit — 8_2_4

Every public-facing claim in the PR, mapped to its evidence class.

| Claim (where) | Class | Evidence |
|---|---|---|
| "Evidence-gated, experiment-specific admission" | Mechanism (internally validated) | 8.2.2 MVP: 23/23 tests; R1/R2/R3 divergence reproduced in clean env |
| "Reproducible manifests, independent verification" | Mechanism | Byte-identical manifest across dev + clean venv; verify re-hashes sources |
| "UNKNOWN never becomes PASS; BLOCKED fail-closed" | Mechanism | Engine semantics + tests (R2 → 80 BLOCKED on DROID; 4 on synthetic) |
| DROID 76/4/20 eligibility; R1 76+4 / R2 80-blocked / R3 76+24 | Internal pilot result | 8.2.2 acceptance artifacts; labeled "internally validated single-dataset pilot" |
| 100/100 RLDS structural re-parse; 100/100 HDF5 re-hash | Internal verification | 8.2.3 `s2s.rlds_verify.v1` + 8.2.2 verify; bounded coverage disclosed |
| "Synthetic demo exercises every verdict" | Synthetic demonstration | `admission-dist/s2s_admission/profiles/synthetic_profile/` + 18 public tests |
| "E2S selection did not outperform R2S" | Negative research result (disclosed) | 7B.3.3 postmortem |
| "No physical robot task success demonstrated" | Explicit non-claim | — |
| "No external customer validation" | Explicit non-claim | evaluation protocol prepared, not executed |
| PyPI `s2s-certify` 1.8.0 live; `s2s-admission` name available | Verified external fact | PyPI JSON API, 2026-12-17 |
| Zenodo DOI 10.5281/zenodo.22912004 | Verified external fact | doi.org resolves; Zenodo API metadata fetched |

## Claims deliberately NOT made

- S2S selects better training data.
- S2S improves robot/task performance.
- S2S provides independent certification.
- The DROID preference ordering predicts learning utility.
- Customer validation, commercial demand, or willingness to pay.
- That `pip install s2s-certify` provides the admission CLI.

## Marketing-language check

README/docs avoid "certified robot data" for the admission MVP;
"certif*" appears only for the pre-existing `s2s-certify` sensor
product, whose physics-tier semantics are unchanged.
