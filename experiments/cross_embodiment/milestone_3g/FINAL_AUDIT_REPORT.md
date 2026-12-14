# Milestone 3G.1 — Final Evidence and Verdict Consistency Audit

**Mode:** read-only audit. No engine execution, no code changes, no output
modification. Audited artifacts: `milestone_3g/` package, generated
passports/manifest/views, `tests/test_3g_passport.py`, plan document,
current `s2s_physics_v1_3.py`.

## 1. Denominator and data accounting — VERIFIED

Independent recount of `passports.jsonl.gz` (31,851 lines):

| Quantity | Reported | Recounted | Verdict |
|---|---|---|---|
| Temporal windows per device-stream | 10,617 | 10,617 × 3 devices | ✓ |
| Device-window passports | 31,851 | 31,851 | ✓ |
| Engine certifications | 25,602 | 25,602 (= 31,851 − 6,249) | ✓ |
| Invalid-input NOT_ASSESSED | 6,249 | 6,249 (`INVALID_INPUT_PRESENT`) | ✓ |
| Participants | 9 | 9 (subject101–109) | ✓ |
| subject109 coverage | flagged small | 99 passports = 0.31 % of corpus | ✓ |

Per-participant passports: s101 2,613 · s102 5,238 · s103 2,961 ·
s104 3,861 · s105 4,389 · s106 4,239 · s107 3,672 · s108 4,779 ·
s109 99. Per-device: hand/chest/ankle = 10,617 each — exact balance,
no cross-device merging. Per-use-case counts in §3.

**Percentage denominators:** all reported fractions use n=31,851
(passports) or n=25,602 (engine-assessed subset, explicitly labeled
"reference"). No window-level count is presented as an independent
statistical unit; subject/device strata are reported separately.

## 2. Physical validity vs. engine tiers — INTENTIONALLY DIFFERENT, CONSISTENT

Full cross-tabulation (all 31,851 passports):

| physical \ tier | GOLD | SILVER | BRONZE | REJECTED | none (not run) |
|---|---|---|---|---|---|
| PASS | 5,187 | 1,007 | 0 | 0 | 0 |
| WARNING | 2,786 | 5,712 | 0 | 0 | 0 |
| REJECTED | 0 | 7,606 | 1,074 | 2,230 | 0 |
| NOT_ASSESSED | 0 | 0 | 0 | 0 | 6,249 |

- **Different questions, different rules.** Dimension status = plan §1.3
  "worst assessed law": any law FAIL ⇒ REJECTED; low-confidence (<60)
  PASS ⇒ WARNING. Tier = engine's score-band aggregate (GOLD needs
  score≥75 *and zero fails*; SILVER ≥55; BRONZE ≥35; else REJECTED).
- **Consistency checks all hold:** every engine-REJECTED (2,230) and
  BRONZE (1,074) window is physical-REJECTED; no GOLD window is
  physical-REJECTED (GOLD requires zero fails by definition); the
  6,249 NaN-skipped windows correctly have no tier.
- SILVER splits three ways because SILVER permits failed laws (score
  band) — physical REJECTED captures the fail presence, WARNING/PASS
  capture zero-fail windows by confidence. This divergence is the
  intended strictness, not an error.
- **No artificial alignment exists or is needed**; tier is retained
  per passport as `engine_tier_reference` only.

## 3. Use-case verdict precedence — VERIFIED

Exact verdict distributions (all 31,851):

| Use case | ADMISSIBLE | CONDITIONAL | BLOCKED_NOT_ESTABLISHED | INADMISSIBLE |
|---|---|---|---|---|
| inertial_movement_pretraining | 6,194 | 8,498 | 6,249 | 10,910 |
| human_activity_learning | 0 | 9,384 | 11,557 | 10,910 |
| action_sequence_learning | 0 | 9,384 | 11,557 | 10,910 |
| robot_behavior_cloning | 0 | 0 | 31,851 | 0 |
| contact_aware_manipulation | 0 | 0 | 31,851 | 0 |

- **Independent re-derivation:** verdict rules re-implemented from the
  plan and re-evaluated on a 3,000-passport random sample → **0
  mismatches**. Verdicts are computed per passport from that segment's
  own dimension statuses — never from corpus aggregates.
- **BLOCKED rule holds:** every mandatory-`NOT_ASSESSED` segment gets
  `BLOCKED_NOT_ESTABLISHED` (e.g. physical NA → pretraining BLOCKED,
  verified on samples); semantic NA (activity_id=0, 10,254 segments)
  additionally blocks activity/action-sequence learning.
- **Semantic WARNING (21,597 = 67.8 %)** = protocol GUI labels,
  unverified, coarse activityID boundaries → caps label-dependent uses
  at CONDITIONAL. **Semantic NOT_ASSESSED (10,254 = 32.2 %)** =
  activity_id 0 (unlabeled/transition) → BLOCKED for label-dependent
  uses. Both handled distinctly, as designed.
- **Robot use cases:** 100 % BLOCKED via
  `EMBODIMENT_SCOPE_UNSUPPORTED:human_wearable` — correct; PAMAP2 has
  no robot embodiment/contact/object-state evidence.
- **Minor finding (cosmetic, not corrected — read-only):**
  embodiment-gated verdicts carry `UC_BLOCK:…` but omit the canonical
  `UC:<use_case>:<verdict>` reason code present on all other verdicts
  (early return in `verdicts.evaluate_use_case`). The verdict itself is
  correct and explained; a one-line patch would align the code
  vocabulary if desired in 3G.2.

## 4. Continuity and window integrity — VERIFIED with one documented subtlety

- Chronological non-overlapping 256-sample windows per subject;
  verified `window_index` sequential and row ranges contiguous.
- One `PhysicsEngine` per (subject × device): continuity state carries
  across that stream's windows in order; no reset at window boundaries
  (intended — `inter_window_continuity` is meaningful only this way).
- Devices never share engine state; subjects fully isolated.
- Malformed row (subject101, 1 row) and trailing partial windows
  (1,351 rows total across subjects) counted in manifest totals.
- **Subtlety (documented, not a defect):** NaN-containing windows skip
  `certify()` entirely, so the engine's continuity state carries from
  the last *assessed* window across the gap. The next assessed window's
  real timestamps preserve the elapsed time, so continuity sees the
  true (larger) inter-window delta — the gap is not silently bridged
  in the time domain, but it is also not explicitly flagged to the
  engine. Recommend adding this to passport limitations in 3G.2.
- No contamination path found: each window's features derive only from
  its own row range; engine state is per-stream and sequential.

## 5. Evidence Passport integrity — VERIFIED

- All six dimensions present on every passport; required top-level
  keys present (schema test + spot checks).
- Source hashes: subject101 sha256 recomputed independently —
  **matches** manifest and passport records; all 9 subjects hashed.
- Scope/inheritance fields present (`measured_at_scope`,
  `inherited_from`, `inheritance_permitted`, `evidence_refs`);
  stream-audit inheritance into temporal_integrity is declared.
- Invalid-input records retain `INVALID_INPUT_PRESENT` explanation and
  produce no engine output — verified on samples.
- Reason codes match verdicts (re-derivation clean; cosmetic
  `UC:`-code gap noted in §3).
- Serialization deterministic (`sort_keys`, fixed structure; test
  asserts byte-identical output).
- Manifest `totals` agree exactly with independent recount
  (31,851 = 25,602 + 6,249; per-device 10,617 each).

## 6. Testing — RETAINED RECORD

- Focused `test_3g_passport.py`: **19/19 pass** (re-verified this audit:
  schema, determinism, hash integrity, verdict precedence,
  NOT_ASSESSED≠REJECTED, reason codes, isolation, real-data e2e).
- Relevant suite: **141 passed**.
- Full suite: **615 collected, 614 passed, 1 failed** (209.5 s) —
  sole failure `test_sensor_freeze.py::test_latency_budget`
  (5.82 ms vs 5 ms), the known timing-sensitive flake; unrelated,
  not weakened, not described as clean.

## 7. Scientific interpretation

**3G.1 establishes:** the foundation-data assessment infrastructure
works end-to-end on real human inertial data — reproducible,
traceable, use-case-specific evidence profiles with honest
NOT_ASSESSED handling, scope/inheritance metadata, and reason codes.
Current-engine tier variation is non-degenerate (GOLD 31 % / SILVER
56 % / BRONZE 4 % / REJECTED 9 % of assessed windows).

**3G.1 does not establish:** downstream model performance or any
selection benefit; semantic knowledge beyond unverified protocol
labels; compositional readiness (level-3/4 remain NOT_ASSESSED);
cross-embodiment or robotics applicability; or any universal dataset
quality claim. Physical validity ≠ engine certification tier ≠
use-case admissibility — three distinct layers, correctly separated.

**Unresolved:** whether WARNING-level physical evidence should gate
more strictly per use case; continuity-across-NaN-gap semantics;
embodiment-blocked reason-code vocabulary; whether acc6g/mag/temp/
orientation channels deserve dedicated (non-physics) evidence checks
in 3G.2.

## Working-tree preservation

Only `milestone_3g/FINAL_AUDIT_REPORT.md` added. Readiness matrix,
3F.3 plan/outputs, audit, all untracked trees untouched. No staging,
commits, pushes, or PRs.
