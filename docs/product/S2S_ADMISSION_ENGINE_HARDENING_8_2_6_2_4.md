# S2S Admission Engine Hardening — 0.1.1 Candidate (Milestone 8.2.6.2.4)

**Status:** merged to `main` via PR #50 (merge commit `fdd7458`).
**Not published** — `s2s-admission==0.1.1` remains an unpublished
candidate; published `s2s-admission==0.1.0` (wheel `4c1996ec…`,
sdist `1d1a40be…`) is unchanged and remains the latest PyPI release.
A subsequent typed profile/evidence schema hardening
(`S2S_PROFILE_SCHEMA_8_2_6_2_6.md`) builds on this candidate.

This milestone remediates every confirmed finding of the 0.1.0
published-artifact safety audit
(`~/Downloads/S2S_ADMISSION_0_1_0_SAFETY_AUDIT_8_2_6_2_3/AUDIT_REPORT.md`,
finding IDs F1–F6).

## Part A — Evidence-consistency enforcement (F1)

- New `ProfileInconsistentError` (core.py) carrying
  `mismatches`, `affected_episode_indices`, and `to_dict()`.
- `_episode_consistency_issue()` extracted from `assess_profile` and
  reused — single source of truth for the hard gates
  (`verified_pair`, `dim` present, `all_finite`).
- `validate_dataset` runs `assess_profile` first and refuses on any
  mismatch — **no decisions are produced**.
- `validate_episode` enforces the same check per episode, so direct
  core-API calls cannot bypass the gate.
- `build_manifest` generates decisions via `validate_dataset`
  internally — the gate cannot be bypassed at manifest level either.
- CLI maps the error to a structured JSON `profile_inconsistent`
  payload on stderr, exit 2, no traceback.

The audit fixture (`all_finite:false` + declared `ADMISSIBLE`) now
produces **no admission decision and no manifest** (exit 2).

Scope honesty: this detects *declared* evidence contradicting
*declared* eligibility. It does not — and cannot — verify that an
adapter faithfully represented raw source data.

## Part B — Strict requirements schema (F2–F5)

New module `s2s_admission/requirements.py`:

- `REQUIREMENTS_SCHEMA = "s2s.experiment_requirements.v1"` enforced
  exactly.
- Allowed root keys, `requires` keys, boolean keys, numeric keys,
  `modalities` ∈ {`state_action`, `camera`},
  `conditional_policy` ∈ {`allow_with_acknowledgement`, `reject`},
  string-list keys — all inventoried from the engine, bundled
  fixtures and docs; no new semantics invented.
- Strict types: JSON booleans only (string `"false"` rejected),
  `action_dim` integer (booleans rejected), `min_steps` number,
  `modalities`/`forbidden_restrictions`/`notes` typed lists.
- Unknown keys at every level rejected — the audit typo
  `camera_synch_required` now fails with
  `$.requires.camera_synch_required: unknown requirement`.
- `RequirementsError` carries machine-readable `errors[]` with
  `path`/`expected`/`actual`/`message`; CLI prints
  `requirements_invalid` JSON, exit 2, no traceback.
- `validate_episode` re-validates the requirements mapping it
  consumes (`require_schema=False` for dict-level callers).

## Part C — Untrusted validation-file decisions eliminated (F6)

- `manifest --validation-file` **removed** (argparse rejects it).
- `core.build_manifest(profile, requirements_path)` replaces
  `build_manifest(validation, profile)` — decisions are always
  engine-generated.
- `verify_manifest(manifest_path, profile=None, requirements_path=None)`
  now reports three separate results:
  - `integrity_passed` — the previous check suite (self-hash, profile
    hash, identities, content re-hash, conditional preservation,
    counts).
  - `semantic` — recomputes `validate_dataset` from the supplied
    profile + exact requirements document; checks requirements
    identity (SHA-256 + `experiment_id`) and compares every decision
    field (`admission`, `reasons`, `restrictions`,
    `conditional_acknowledged`, `stage1_verdict`, counts, admitted
    list) against the manifest.
  - `all_passed` = `integrity_passed AND decisions_verified` —
    **overall success is never reported when semantic decisions have
    not been verified** (missing profile/requirements →
    `performed:false` → `all_passed:false`, exit 1).
- `verify --requirements` added (r1/r2/r3 aliases resolved against
  the profile); defaults to the requirements path recorded in the
  manifest when readable — so 0.1.0 manifests remain verifiable.
- The audit's fabricated all-ADMISSIBLE manifest now yields
  `integrity_passed:true` but `decisions_verified:false`,
  `all_passed:false`, exit 1, with per-episode field mismatches.

## Part D — Regression tests

`tests/test_admission_hardening.py` — 24 tests covering all 17
required cases plus extras (CLI exit codes, no-traceback errors,
per-episode API gate, requirements-identity mismatch, conditional
preservation under verification). `tests/test_admission_mvp.py`
updated for the new `build_manifest`/`verify_manifest` signatures.
Both files now run in the `admission-mvp` and
`admission-python-compat` CI jobs (and the hardening file also runs
in the main `test` job via `pytest tests/`).

## Part E — Documentation

- `S2S_ADMISSION_INSTALLATION_GUIDE_8_2_5.md` — safe sequence
  (assess → gate → validate → manifest → verify), enforced gates,
  exit-code semantics, `--requirements`.
- `S2S_ADMISSION_REQUIREMENTS_SCHEMA_8_2_6_2_4.md` — **new**: full
  requirements schema reference.
- `ARCHITECTURE.md` — enforcement gates + two-axis verification.
- `S2S_ADAPTER_INTEGRATION_CHECKLIST_8_2_6.md` — strict-schema and
  enforced-gate checklist items.
- `S2S_EXTERNAL_ENGINEERING_EVALUATION_PROTOCOL_8_2_6.md` — S12 and
  the honest-limitations note updated: consistency is now enforced;
  raw-fidelity limitation preserved.
- `S2S_EXTERNAL_EVALUATION_REPORT_TEMPLATE_8_2_6.md`, `README.md`,
  `demo/WALKTHROUGH.md`, `demo/transcript.txt`,
  `demo/run_demo.sh`, `demo/manifest_r1.json`, `admission-dist/README.md`,
  `S2S_PRODUCT_POSITIONING_AND_VALUE_HYPOTHESES_8_2_6_2_3.md`,
  `CHANGELOG.md` — verify invocation and 0.1.1 notes.

## Compatibility changes (deliberate)

| Change | 0.1.0 | 0.1.1 |
|---|---|---|
| `validate`/`manifest` on inconsistent profile | decisions emitted | refused, exit 2 |
| Requirements doc with unknown keys/types | silently ignored/crash | `requirements_invalid`, exit 2 |
| `manifest --validation-file` | accepted untrusted decisions | removed |
| `verify` success criterion | integrity checks only | integrity + semantic recompute |
| `build_manifest` signature | `(validation, profile)` | `(profile, requirements_path)` |
| `verify_manifest` signature | `(path, profile)` | `(path, profile, requirements_path)` |

Decision semantics for valid inputs are unchanged
(`s2s.dataset_admission.v1`); manifest format unchanged — 0.1.0
manifests still verify under 0.1.1 when profile + requirements are
available.

## Honest limitations (unchanged)

- Hashes are not digital signatures; `verify` does not authenticate
  who created a profile.
- The engine never inspects raw source values; adapter fidelity to
  raw data remains an adapter-side obligation the gates cannot
  establish.
- `load_profile` structural validation is still not a comprehensive
  typed schema.
