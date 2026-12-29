# PushT NO-GO → GO Results

Two independent experiments; same four synthetic fault families,
independent corruption and training seeds. Neither verdict is
revised by the other.

## Experiment 1 — 8.2.7.4: statistics-only selection → NO-GO

- 82/206 episodes corrupted: frozen obs, zeroed obs, 15-frame action
  shift, cross-episode action substitution (~balanced).
- Detector: all-18-channels `CONSTANT` rule (S2S signal diagnostics
  v1.1, frozen wheel `s2s_admission-0.2.0rc1`).
- Detection: precision 1.000, recall 0.512 — perfect on observation
  faults, **zero detection of both action faults**.
- Utility (BC policy, MLP 18→1024×4→16, 20k steps, seeds 0–4,
  50 rollouts/model): validity guardrails passed, but
  `s2s_diagnostic` = 0.004 vs `random_matched` = 0.000 — fails the
  +0.05 / ≥4-of-5-win criteria. **NO-GO.**

## Experiment 2 — 8.2.7.5: + action–state tracking → GO

- Metric (frozen before corruption):
  `E_episode = min_{k=1..5} mean‖state[t+k] − action[t]‖₂`;
  threshold = 3 × clean median = **15.63 px**.
- New corruption realization, seed **314159**.
- Detection: precision 1.000, recall 1.000, clean FPR 0.000 — all 82
  corrupted episodes, including both action-fault families.
- Utility (same policy config; train seeds 101–105, eval
  200000–200049):

| arm | retained eps | success | coverage |
|---|---|---|---|
| untrained floor | — | 0.000 | 0.082 |
| clean_full | 206 | 0.088±0.060 | 0.594 |
| corrupted_none | 206 | 0.000 | 0.180 |
| s2s_constant_only | 164 | 0.008±0.016 | 0.208 |
| random_matched_constant | 164 | 0.000 | 0.175 |
| **s2s_combined (experimental)** | **124** | **0.124±0.057** | **0.516** |
| random_matched_combined | 124 | 0.000 | 0.167 |
| synthetic_oracle_all | 124 | 0.124±0.057 | 0.516 |

- Primary comparison vs matched random: **+0.124** mean paired
  difference, **5/5** seed wins → **GO** (scoped to this dataset,
  fault mixture, metric, rule, policy).
- Statistics-only in this run: **0.008** (the correct comparison —
  not the 0.004 from experiment 1).
- `synthetic_oracle_all` uses the hidden corruption map — a
  reference ceiling forbidden to other arms. Perfect detection made
  the combined retained set identical to oracle's (124 episodes).

## Severity limits (8.2.7.6)

Non-circular action shifts, both directions, frozen threshold:

| shift | positive recall | negative recall |
|---|---|---|
| 1 | 0.000 | 0.000 |
| 3 | 0.000 | 0.524 |
| 5 | 0.988 | 1.000 |
| 8 | 1.000 | 1.000 |
| 15 | 1.000 | 1.000 |

Zero false positives throughout. The min-lag(1–5) search absorbs
small shifts inside its window — **no claim of sensitivity to small
timing errors**.

## Figures

`figures/pusht_clean_vs_corrupted.*`, `pusht_severity_recall.*`,
`pusht_training_comparison.*`.
