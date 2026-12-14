# STEP_DISCONTINUITY_COVERAGE_DECISION_6B7 — prospective design record

Status: **diagnostic + prospective policy question only**. No
locked preregistration text, acceptance criterion, selection policy
(`3g.2.selection.v3.2.2`) or package (`3G.4.6`) was modified. The
locked C8 deterioration definition is unchanged.

## 1. Observed behaviour (DSADS dev data, detector 6b.5)

`step_discontinuity` returns `NOT_ASSESSED / INSUFFICIENT_DATA` on
**all 10,792** valid 105-sample @ 25 Hz windows (100%).

| step_discontinuity status | count | resulting tiers |
|---------------------------|-------|-----------------|
| NOT_ASSESSED | 10,792 | SILVER 9,758 / REJECTED 664 / BRONZE 370 |
| PASS | 0 | — |
| FAIL | 0 | — |

Because `step_discontinuity` is a CORE evidence law, the
evidence-coverage gate caps every otherwise-clean window at
SILVER: **zero windows can reach GOLD at this operating point**.
The 781 GOLD→SILVER deteriorations counted in the 6B.6 C8 audit
are this coverage-cap artifact — identical signal, identical law
outcomes, different tier because v1.3 lacks the coverage gate.

## 2. Distinctions the current framework does not make

The coverage gate treats three semantically different situations
identically:

1. **Required evidence missing** — the law was configured but its
   input prerequisites (e.g., minimum samples for its internal
   grid) were not met. Here: `INSUFFICIENT_DATA` at n=105.
2. **Measurement not applicable at the available resolution** —
   the phenomenon the law measures cannot be resolved by the
   sampling/time support, regardless of sample count.
3. **Measurement applicable but failed** — genuine FAIL.

Case 1 and 2 are both reported as `NOT_ASSESSED`, and the coverage
gate caps tier identically for both. A use-case profile that
requires GOLD therefore cannot distinguish "we did not look" from
"we could not have looked" from "we looked and it was fine".

## 3. Measured eligibility consequences (DSADS dev)

- Windows actually excluded from retrieval/training under a
  GOLD-requiring profile: all 10,792 (0 GOLD achievable).
- Windows remaining eligible under SILVER-accepting profiles:
  9,758 (the remainder are REJECTED/BRONZE for other reasons).
- Actual experiment-eligibility impact beyond tier: **none
  measured** — no downstream consumer in this milestone applies a
  GOLD-only filter; the impact is latent in the tier field.

## 4. Prospective design options (for preregistration owners — NOT implemented)

- **Option A — applicability-aware NA reason codes**: extend the
  NOT_ASSESSED taxonomy so `INSUFFICIENT_DATA` (case 1) and
  `NOT_APPLICABLE_AT_RESOLUTION` (case 2) are distinguishable in
  `law_details`, letting use-case profiles weight them differently.
- **Option B — resolution-scaled step law**: give
  `step_discontinuity` the same time-based grid treatment applied
  to `intra_window_splice` in 6b.5, so it can assess at 25 Hz
  instead of returning INSUFFICIENT_DATA. This is a detector
  change requiring its own dev evidence and holdout.
- **Option C — profile-level evidence requirements**: let
  use-case profiles declare which CORE laws are *required* vs
  *advisory*, so the coverage cap applies only where the profile
  demands the evidence. Selection-policy change; out of scope here.

Recommendation: Option A is the smallest honest change and
preserves the locked semantics; Option B is the physically
complete fix but expands detector scope. Neither is implemented
in 6B.7.

## 5. What remains FAIL / NOT_ASSESSED / PASS

- `step_discontinuity`: NOT_ASSESSED on 100% of assessed windows at
  the DSADS operating point; 0 FAIL, 0 PASS.
- C8 locked deterioration: still counts these tier caps; the
  candidate's dev FRR (0.091) remains above the ≤0.05 gate
  primarily because of this coverage artifact plus 85 residual
  `pointwise_jerk` FAILs.
