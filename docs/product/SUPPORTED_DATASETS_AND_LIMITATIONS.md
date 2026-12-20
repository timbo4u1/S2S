# Supported Datasets and Limitations

## Supported today

| Profile | Status | Notes |
|---|---|---|
| `s2s_synthetic_demo_v1` | Public, bundled | 6 fabricated episodes; exercises every verdict. Workflow mechanics only — no physical validity. |
| DROID `droid_100` | Internally validated pilot | Full pipeline verified internally (8.2.2/8.2.3). Artifacts are **not** redistributed publicly (local paths, upstream licensing ambiguity, operator metadata). |

## Adapter boundary

New datasets integrate by producing a `s2s.profile.v1` document —
see `s2s_admission/core.py` (`load_profile`) for the required schema
and `docs/product/ARCHITECTURE.md` for the evidence-record contract.
Each dataset needs its own qualified eligibility policy; S2S does not
ship a universal quality score.

## Explicit non-support

- **No camera-fused admission.** RLDS image streams exist but
  timestamps are absent and camera↔state synchronization is
  NOT_ASSESSED. Requirements needing camera sync fail closed
  (BLOCKED_NOT_ESTABLISHED) — by design.
- **No physical-unit claims.** Action units/reference frames remain
  UNKNOWN; metrics must be unit-agnostic.
- **No operator/embodiment identity.** User strings are noisy;
  embodiment is UNKNOWN unless independently established.
- **No outcome claims.** Collection success/failure flags are not
  verified task outcomes and are excluded from eligibility.
- **No ALOHA/REALDISP adapter.** Audited but not admitted; single-task
  coverage and unverified video mapping remain open issues.
- **No selection-utility claim.** The internal Stage-1 preference
  ordering is a hypothesis under test, not a product feature.

## Requirements documents

`requires` fields and their fail-closed semantics are documented in
the evidence contract; shipped examples live in
`admission-dist/s2s_admission/profiles/synthetic_profile/requirements/`. Unknown requirement keys
are ignored by the engine — lint your documents before relying on
them (see `experiments/robot_learning_8_2_3/req_lint_8_2_3.py` in the
research tree, or validate carefully against
`docs/product/ARCHITECTURE.md`).
