# Milestone 3G.2 — Evidence Passport Hardening and Use-Case Corpus Selection

**Status:** complete. Builds on 3G.1 without modifying its outputs.
Original `outputs/passports.jsonl.gz`, `use_case_views.json`,
`assessment_summary.json` and `reproducibility_manifest.json` are
byte-identical to 3G.1 (verified via recorded sha256 inputs in the v2
manifest). All new artifacts live under `outputs/v2/`.

## 1. Audit finding corrected

`verdicts.evaluate_use_case` now appends the canonical
`UC:<uc>:<verdict>` reason code on the embodiment-gate early-return
path (`verdicts.py`). Verdict precedence is unchanged — the fix adds a
reason code only; no verdict logic was touched. Regression coverage in
`tests/test_3g2_passport.py` (`test_embodiment_blocked_has_canonical_code`,
`test_every_verdict_has_canonical_and_dim_codes`).

## 2. Exhaustive verdict verification

New `verifier.py` re-derives every use-case verdict from stored
dimension statuses using an **independent** restatement of the plan's
rules (it deliberately does not import `verdicts.py`), and checks:
mandatory-dimension coverage, verdict precedence, canonical
reason-code presence (in both the per-UC entry and the passport-level
set), `DIM:` codes, explanatory codes for non-ADMISSIBLE verdicts,
dimension completeness, scope fields, and inheritance-flag
consistency.

Results (`outputs/v2/verifier_report_v1.json`,
`verifier_report_v2.json`):

| Corpus | Passports | Verdict mismatches | Issues |
|---|---|---|---|
| 3G.1 v1 (original) | 31,851 | **0** | 127,404 — all `missing canonical` (2 robot UCs × 2 checks × 31,851), i.e. exactly the known audit finding |
| 3G.2 v2 (hardened) | 31,851 | **0** | **0** |

No mismatch required investigation: v1 verdict *values* were always
correct; only the canonical code was absent.

## 3. Passport hardening (schema `3g.2.0`)

`harden.py` transforms v1 passports deterministically — **no engine
re-run** (`derived_from.engine_rerun: false`). Each v2 passport adds:

- `schema` block (id, version, dimension/verdict vocabularies) and
  bumped `passport_version`.
- Per-dimension `assessment_engine` (module/file/scoring_version or
  `not_run` for INVALID_INPUT_PRESENT windows), `reason_codes`, and
  `limitations`.
- `continuity` block per passport:
  - assessed windows: `windows_skipped_since_last_assessed`,
    `elapsed_timestamp_gap_s`, `continuity_check_spans_gap`,
    `engine_continuity_state`, and an explicit limitation when the
    engine's `inter_window_continuity` spans skipped windows;
  - skipped windows: `role: skipped_invalid_window`,
    `consecutive_skipped_in_run`, `engine_continuity_state:
    not_updated`;
  - first assessed window per stream marked `initialized`.

Continuity-gap census over all 31,851 passports: 27 streams × first
assessed window; 25,575 assessed + 6,249 skipped = 25,602 engine runs
(reconciles exactly). Skip-runs preceding assessed windows range 1–47
consecutive invalid windows; maximum elapsed timestamp gap **120.33 s**
(47 windows ≈ 120 s of invalid input). These gaps are now explicit per
passport rather than implicit in engine state.

All six dimensions, all statuses, all law-level details and all verdict
values are preserved verbatim (dimension distributions identical to
3G.1; verdict-value mismatches = 0).

## 4. Selection granularity

`selection.py` (`POLICY_VERSION = 3g.2.selection.v1`) implements three
granularities; sequence/transition selection is explicitly reserved for
3G.3:

- **A. device-window** — one passport = one (subject, device, window).
- **B. temporal-window** — (subject, window_index) across devices;
  aggregate verdict = worst constituent device verdict.
- **C. multi-device bundle** — same grouping, formed only because
  temporal association is *evidenced*: all three IMU blocks share the
  artifact's single col-0 timestamp (`ASSOCIATION_EVIDENCE`, status
  **WARNING** — merged ~100 Hz timeline, per-device rates differ <0.4%,
  not separately recorded). Bundles are capped at CONDITIONAL while
  association ≠ PASS; a NOT_ASSESSED association would yield
  BLOCKED_NOT_ESTABLISHED (code path tested). Stream passports are
  always preserved individually — bundles never replace them.

## 5. Corpus views (`outputs/v2/corpus_views_v2.json`)

Per use case × granularity: policy version, input passport sha256,
included/conditional/blocked/excluded identifier lists, conditional-use
restrictions, verdict + reason-code distributions, participant/device/
activity coverage, retention fractions, missing-evidence notes.
No universal corpus, no universal score.

Device-window bucket counts (= 3G.1 verdicts, unchanged):

| Use case | selected | conditional | blocked_retained | excluded |
|---|---|---|---|---|
| inertial_movement_pretraining | 6,194 | 8,498 | 6,249 | 10,910 |
| human_activity_learning | 0 | 9,384 | 11,557 | 10,910 |
| action_sequence_learning | 0 | 9,384 | 11,557 | 10,910 |
| robot_behavior_cloning | 0 | 0 | 31,851 | 0 |
| contact_aware_manipulation | 0 | 0 | 31,851 | 0 |

Temporal-window (worst-of-3-devices) is much stricter — e.g.
pretraining: 136 selected / 1,500 conditional / 2,402 blocked /
6,579 excluded of 10,617 temporal windows. Multi-device bundles: 0
selected anywhere (association WARNING caps at CONDITIONAL),
1,636 conditional for pretraining. This is the intended conservative
semantics, reported explicitly rather than smoothed over.

## 6. Diversity preservation

Selection is verdict-driven only — no tier thresholding, no label or
downstream-outcome use. Every bucket reports per-participant, per-device
and per-activity-id coverage; WARNING-quality valid segments remain
visible as `conditional` with explicit restrictions; rare/unmapped
activity IDs (12, 13, 16, 17, 24) retain full counts in coverage tables.
Blocked segments are retained, not destroyed, and stay re-assessable
for other purposes.

## 7. Tests

`tests/test_3g2_passport.py` — **18 tests**: canonical-code completeness,
verdict re-derivation tamper detection, verifier cleanliness on v2 and
flagging on v1, verdict-value preservation, schema/engine attribution,
continuity-gap representation (both roles), deterministic hardening,
bucket partition/disjointness, conditional restrictions, temporal
grouping, bundle association requirement (incl. NOT_ASSESSED→blocked
policy path), policy-version labels, and generated-artifact integrity.

Results: focused 18/18 pass; combined with `test_3g_passport.py`
37/37 pass. Full suite: see §8.

## 8. Test record (honest)

Full suite `pytest tests/ -q`: **633 collected, 632 passed, 1 failed**
(207 s). Sole failure `test_sensor_freeze.py::test_latency_budget`
(5.08 ms vs 5 ms; 9.77 ms in an earlier `-x` run under load) — the
known timing-sensitive flake, unrelated to 3G.2 (no engine or timing
code touched), not weakened.

## 9. What 3G.2 establishes / does not establish

Establishes: a versioned, hardened passport schema; exhaustive
machine-checked verdict consistency (zero unexplained mismatches);
explicit continuity-gap provenance; and reproducible, explainable,
use-case-specific corpus views at three granularities with full
provenance back to sha256-verified source artifacts.

Does not establish: downstream learning benefit, semantic verification
beyond protocol labels, compositional readiness (3G.3), any robot
applicability, or any universal quality ranking.

## Files

- `milestone_3g/verdicts.py` (canonical-code fix), `verifier.py`,
  `harden.py`, `selection.py`, `runner2.py` (new)
- `milestone_3g/outputs/v2/`: `passports_v2.jsonl.gz` (31,851),
  `corpus_views_v2.json`, `assessment_summary_v2.json`,
  `verifier_report_v1.json`, `verifier_report_v2.json`,
  `reproducibility_manifest_v2.json`
- `tests/test_3g2_passport.py`
