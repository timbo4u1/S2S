# S2S Architecture (public product view)

## Layers

```
┌─────────────────────────────────────────────────────────┐
│ Product surfaces                                          │
│  s2s-certify / s2s-refinery   s2s-admission (python -m)  │
├─────────────────────────────────────────────────────────┤
│ Admission engine  (s2s_admission/core.py + requirements.py    │
│                    + profile_schema.py)                        │
│  inspect → assess → validate(R) → manifest → verify            │
│  enforced gates: typed profile schema → profile consistency    │
│  → strict R schema → semantic decision recomputation           │
│  verdicts: ADMISSIBLE / CONDITIONAL / INADMISSIBLE /     │
│           BLOCKED_NOT_ESTABLISHED                        │
├─────────────────────────────────────────────────────────┤
│ Dataset profile  (s2s.profile.v1)                        │
│  identity, per-record evidence records, eligibility      │
│  verdicts, source refs + content hashes                  │
├─────────────────────────────────────────────────────────┤
│ Adapters (per dataset, separately versioned)             │
│  produce profiles from raw sources; own all             │
│  dataset-specific parsing and eligibility policy         │
└─────────────────────────────────────────────────────────┘
```

## Evidence record schema (`s2s.evidence_record.v1`)

Each record carries five independent sections — never collapsed:

- `provenance` — verified pair, source refs, step counts, hashes
- `action_integrity` — dimension, units, reference frame, finiteness
- `observation_integrity` — field validity, missingness
- `temporal` — timestamp presence, camera sync status
- `metadata` — task/scene/operator fields, preserved but non-scoring

`UNKNOWN`, `NOT_ASSESSED`, `ABSENT`, `EXCLUDED_UNSYNCED` are explicit
states. The engine treats them as *unestablished*, which yields
`BLOCKED_NOT_ESTABLISHED` when a requirement needs them — never PASS.

## Admission semantics (frozen `s2s.dataset_admission.v1`)

1. `INADMISSIBLE` eligibility can never be rescued by requirements.
2. Requirement failures split into proven-ineligible (`INADMISSIBLE`:
   wrong dimension, unverified pair, below minimum steps) and
   unverifiable (`BLOCKED_NOT_ESTABLISHED`: UNKNOWN units, absent
   timestamps, NOT_ASSESSED camera sync).
3. `CONDITIONAL` episodes require explicit acknowledgement
   (`acknowledge_conditional`); acknowledgement never overrides a
   harder verdict.
4. `forbidden_restrictions` lets R reject episodes carrying named
   Stage-1 restrictions.
5. Manifests are deterministic: sorted by episode index, self-hashed,
   embedding profile + requirements SHA-256.
6. Profile input is a typed contract: `profile_schema.validate_profile`
   runs before any assessment on every entry point (`load_profile`,
   `inspect`, `assess`, `validate_dataset`, `validate_episode`,
   `build_manifest`, `verify`) and rejects malformed types, missing
   required fields and duplicate indices (`ProfileValidationError`,
   exit 2). Unknown extension keys are preserved as warnings, never
   interpreted as evidence. See
   `S2S_PROFILE_SCHEMA_8_2_6_2_6.md`.
7. Evidence consistency is enforced, not advisory: `validate`,
   `manifest` and per-episode `validate_episode` refuse profiles
   where declared eligibility contradicts evidence hard gates
   (`ProfileInconsistentError`). This detects *profile* inconsistency
   only — the engine still cannot verify that an adapter faithfully
   represented raw source data.
8. Requirements documents are strictly schema-validated
   (`s2s.experiment_requirements.v1`): unknown keys, wrong types and
   unsupported enum values are rejected (`RequirementsError`), never
   silently ignored.

## Verification

`verify` reports two independent result classes:

- **Integrity** — manifest self-hash, profile hash, per-record
  identity vs the profile, content-file re-hashing (when
  `content_path` is declared), conditional restriction/
  acknowledgement preservation, and admitted-list consistency.
- **Semantic decision correctness** — every recorded admission
  decision is recomputed by the engine from the supplied profile and
  the exact requirements document (matched by SHA-256 +
  `experiment_id`). Caller-supplied decision files are not accepted;
  `manifest --validation-file` was removed in 0.1.1.

`all_passed` is true only when BOTH classes pass; exit code 1
otherwise. Hashes are not signatures, and verification does not
authenticate who created a profile or prove adapter fidelity to raw
source data.

## What is NOT in this layer

- No selection/ranking policy (research-only, separately versioned).
- No physics laws applied to robot actions.
- No dataset parsing — adapters own that.
- No training, no model claims.
