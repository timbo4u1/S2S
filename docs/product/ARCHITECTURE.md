# S2S Architecture (public product view)

## Layers

```
┌─────────────────────────────────────────────────────────┐
│ Product surfaces                                          │
│  s2s-certify / s2s-refinery   s2s-admission (python -m)  │
├─────────────────────────────────────────────────────────┤
│ Admission engine  (s2s_admission/core.py)                │
│  inspect → assess → validate(R) → manifest → verify      │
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

## Verification

`verify` checks: manifest self-hash, profile hash, per-record identity
vs the profile, content-file re-hashing (when `content_path` is
declared), conditional restriction/acknowledgement preservation, and
admitted-list consistency. Exit code 1 on any failure.

## What is NOT in this layer

- No selection/ranking policy (research-only, separately versioned).
- No physics laws applied to robot actions.
- No dataset parsing — adapters own that.
- No training, no model claims.
