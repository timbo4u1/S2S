# Detector-Validity Threshold Review (Milestone 6A.1)

Review of `DETECTOR_VALIDITY_PREREGISTRATION_V1.md` §6 proposed
criteria. **No threshold has been modified** — this document reviews
the proposals and flags weak rationale for the approver.

## 1. Proposed criteria extracted verbatim

| id | fault / scope | min recall | max FRR | precision req. | NOT_ASSESSED treatment | confidence | sample size | unit of inference | rationale (as proposed) |
|---|---|---|---|---|---|---|---|---|---|
| C1 | spike, sev ≥20 m/s² | ≥0.80 | — | implied by recall on faulted set | n/a | 95% subject-bootstrap CI, lower bound ≥0.60 | C-MHAD 12 subjects + MM-Fit w19 (1 subject) | subject/session | unambiguous corruption; baseline targeted 0% |
| C2 | freeze_k32 | ≥0.90 | — | implied | n/a | 95% CI | same | subject | already ~100% law-level — must not regress |
| C3 | freeze_k16 | ≥0.70 | — | implied | n/a | 95% CI | same | subject | baseline ~44%; "recoverable" per Part B |
| C4 | step/splice, sev ≥medium | ≥0.60 | — | implied | n/a | 95% CI | same | subject | baseline ~0–19% |
| C5 | unit errors | ≥0.50 | — | implied | n/a | 95% CI | same | subject | baseline 6–17%; hard but consequential |
| C6 | timestamp gap m≥3 | ≥0.50 | — | implied | n/a | 95% CI | same | subject/session | baseline ≤2%; may require session-context law |
| C7 | jitter σ≤3 ms | recall ≥0.30 OR documented limitation | — | n/a | NOT_ASSESSED acceptable | 95% CI | same | session | physically near-impossible single-window |
| C8 | valid-data FRR (all controls) | — | ≤0.05 mean, upper 95% CI ≤0.10 | — | n/a | 95% CI | same | subject | false rejection shrinks training data |
| C9 | stillness | noisy rest MUST NOT reject; exact rest may | folded into C8 | — | n/a | — | same | subject | real sensors always noisy |
| C10 | NOT_ASSESSED honesty | no silent PASS; rate reported per law | — | — | mandatory reporting | — | all | window | prevents fake coverage |
| C11 | determinism | 100% identical sham re-certification | — | — | n/a | — | sample | window | reproducibility floor |

## 2. Evaluation of the 3:1 FN:FR weighting

The preregistration states missed corruption costs ≈3× false
rejection, weighting criteria toward recall. **This is a proposal,
not a universal law.** Where the trade-off actually changes:

- **By fault severity.** For catastrophic, unambiguous faults
  (freeze_k32, large spikes, gross unit errors) FN cost is very
  high — corrupted windows propagate silently into every downstream
  consumer. For borderline faults (small steps, jitter, borderline
  freezes) the corrupted window may be nearly harmless, so the
  effective FN:FR ratio drops toward 1:1 or below. A flat 3:1
  across all severities over-weights recall on low-severity faults.
- **By downstream use case.** If S2S output feeds *safety-adjacent*
  filtering (robot command gating), FN cost dominates → weighting
  should be higher (5:1+). If it feeds *training-data curation*
  (the current hypothesis), a missed corruption degrades a model
  gradually while false rejection only shrinks data → 3:1 is
  defensible but should be sensitivity-tested at 1:1 and 5:1.
- **By dataset size.** On small datasets (MM-Fit w19 = 1 subject)
  each false rejection is a larger fraction of retained data →
  effective FR cost rises; on PAMAP2-scale corpora it falls.

**Recommendation (not applied):** keep 3:1 as the headline
weighting for the training-data use case, but report criteria
sensitivity at 1:1 and 5:1 so approvers see which thresholds are
weighting-dependent.

## 3. Thresholds lacking fully defensible rationale

| id | issue |
|---|---|
| C3 freeze_k16 ≥0.70 | Baseline ~44%; the "recoverable" prediction is qualitative. 0.70 is a round-number target, not derived from an effect-size or cost model. Defensible as "meaningful improvement over baseline" but arbitrary in absolute terms. |
| C4 step/splice ≥0.60 | Baseline 0–19%; 0.60 chosen for symmetry with C5, no independent derivation. |
| C5 unit errors ≥0.50 | Baseline 6–17%; 0.50 asserts unit faults are reliably detectable single-window, which the baseline casts doubt on. May be unreachable without metadata-layer detection — flagged for approver. |
| C6 gap m≥3 ≥0.50 | Requires session-context evidence the single-window protocol lacks; threshold presumes a law that doesn't yet exist. Should be conditioned on "if session context is provided". |
| C7 jitter | Correctly hedged (NOT_ASSESSED acceptable) — the only criterion that honestly encodes a likely detector limitation. |
| C8 FRR ≤0.05/0.10 | Reasonable but the 0.10 upper-CI bound at n≈13 subjects will be hard to satisfy if true FRR is ~3%; sample-size math should be checked before locking. |
| All recall CIs | With 12 C-MHAD subjects + 1 MM-Fit subject, subject-level bootstrap CIs will be wide (±0.15–0.25). Several criteria may be underpowered — the preregistration already requires reporting this rather than overclaiming. |

## 4. Items requiring approver decision

1. Accept or adjust C3/C4/C5/C6 absolute recall targets.
2. Accept 3:1 weighting or require sensitivity analysis.
3. Decide whether C6 is conditioned on session-context availability.
4. Confirm MM-Fit w19 counts as 1 independent subject for CI
   purposes (see exposure audit — participant mapping undocumented).
