# Milestone 6A.1 — Final Approval Record

**Date:** 2025-12-08
**Scope:** documentation/protocol lock only. No detector code,
physical laws, thresholds, scoring, packages, experiments, or Git
operations were modified. Detector under test remains
`s2s_physics_v1_3.py` SHA-256
`5f4539de4493f320ca0bd9bfc843d970b762835b11c40c2a8b1e670c61c8ddc2`
(scoring_version 2) — preserved as the frozen baseline.

This record makes `docs/research/DETECTOR_VALIDITY_PREREGISTRATION_V1.md`
(including **Amendment 6A.1**) the fixed implementation contract for
Milestone 6B.

## D1–D5 decisions

| decision | outcome |
|---|---|
| D1 thresholds | APPROVED with revisions per Amendment A1 (C3/C4/C5/C6 restructured; provisional flags retained) |
| D2 MM-Fit units | CONDITIONALLY APPROVED — author-documented m/s² / rad/s accepted subject to pre-evaluation verification steps in A5 |
| D3 C-MHAD role | APPROVED — exposed old-vs-new comparison dataset only, never a blind holdout |
| D4 CI design | DESIGN-APPROVED — fast PR CI + scheduled/manual full regression + controlled latency benchmarking; no workflow files modified |
| D5 detector development | AUTHORIZED — implementation proceeds under separate Milestone 6B task against the frozen baseline |

## Approved C1–C11 (final, per Amendment A1)

C1 spike recall ≥0.80 / lower 95% CI ≥0.60 @ ≥20 m/s² ·
C2 freeze_k32 recall ≥0.90 law-level (tier deterioration reported
separately) · C3 freeze_k16 ≥0.60 / lower CI ≥0.40 PROVISIONAL ·
C4a large step ≥+5 m/s² ≥0.70 · C4b medium step ≥0.40 PROVISIONAL ·
C4c medium splice ≥0.40 PROVISIONAL · C5a engine unit-error ≥0.30
DIAGNOSTIC ONLY · C5b end-to-end unit-error ≥0.80 PROVISIONAL ·
C6a session-context gap m≥3 ≥0.60 PROVISIONAL · C6b single-window
gaps → NOT_ASSESSED mandatory · C7 jitter NOT_ASSESSED if documented,
else ≥0.30 or documented limitation · C8 valid FRR ≤0.05 / upper 95%
CI ≤0.10 · C9 noisy rest must not reject, bit-exact rest may be
NOT_ASSESSED · C10 no silent PASS, per-law applicability/NOT_ASSESSED
reported · C11 100% deterministic sham re-certification.

## Definitions still requiring implementation-time specification

Fixed in Amendment A2 but requiring numeric/structural realization
in the fault-injection code before test generation: large-step
axis/vector + duration, medium-step band [+2,+5) m/s², medium-splice
construction, freeze k ∈ {8,16,24,32} sample indexing, gap m≥3
deletion/timestamp semantics + nominal-fs context, unit-error
conversion constants (×9.80665, ×π/180, ÷9.80665) and unsupported-
unit NOT_ASSESSED behavior.

## Dataset roles (binding)

- PAMAP2 — development + fault injection.
- NinaPro DB5 — development + cross-dataset validation.
- C-MHAD — exposed old-vs-new comparison ONLY.
- MM-Fit w19 — conditional single-subject blind holdout; one-time
  evaluation only after corrected detector freeze; no tuning,
  rule selection, performance evaluation, or algorithm selection.

## Statistical limitations (binding)

Subject/session-level inference; 95% cluster bootstrap, 10,000
replicates; 13 sessions are not 13 independent subjects; w19 = n=1
with no cross-subject generalization claims; screening-grade vs
single-subject confirmatory distinction mandatory; underpowered
criteria flagged not overclaimed.

## Amendment and source hashes

- Preregistration amended: `DETECTOR_VALIDITY_PREREGISTRATION_V1.md`
  post-amendment SHA-256
  `118f0988b4036f165327f91ed88b4b9fe993b0021af33026960ecc7e82e2c630`.
- Decision doc: `DETECTOR_THRESHOLD_DECISION_D1.md`
  `2121fe0304ed030feef45897c8ba623cf82fb942a8a34b4892e49cd338ac8516`.
- Unit verification: `MMFIT_W19_UNIT_VERIFICATION_6A1.md`
  `453c1b70a565a6036a8db07c3cd696070f857e74d7b1e93dbedc3ce09c8e47d8`.
- Prior approval package:
  `MILESTONE_6A1_APPROVAL_PACKAGE.md`
  `7e253a4a8efabee504aa9b5d14732e237d6a3da5ba54ba8ac6da3f254f4742ee`.
- Frozen detector: `5f4539de4493f320ca0bd9bfc843d970b762835b11c40c2a8b1e670c61c8ddc2`.

## Statement

No detector code, physical-law implementation, threshold, scoring
logic, package structure, selection artifact, or Git state was
modified by this task. The preregistration amendment preserves all
original proposals and adds the approved decisions as a labelled
amendment. Milestone 6B detector implementation may now begin under
a separate task.
