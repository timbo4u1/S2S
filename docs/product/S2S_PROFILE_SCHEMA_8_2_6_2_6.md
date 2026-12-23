# S2S Profile & Evidence Schema — `s2s.profile.v1` (Milestone 8.2.6.2.6)

**Status:** implemented in the `s2s-admission` 0.1.1 candidate source
(PR pending review). **Not published to PyPI** — published
`s2s-admission==0.1.0` performs only the older, weaker structural
checks described in `S2S_ADMISSION_ENGINE_HARDENING_8_2_6_2_4.md`.

This document is the field contract enforced by
`s2s_admission/profile_schema.py` (`validate_profile`,
`validate_episode_schema`, `ProfileValidationError`). It closes
residual findings R1/R2 of the independent 0.1.1 re-audit
(`~/Downloads/S2S_INDEPENDENT_REAUDIT_8_2_6_2_5.zip`): type-confused
evidence could previously bypass the consistency gate, silently
corrupt decisions, or crash with raw tracebacks.

## Validation layers (distinct, do not conflate)

1. **Profile schema** — is the JSON structurally well-formed and
   correctly typed? Violations → `profile_invalid` (exit 2).
2. **Profile consistency** — do declared eligibility verdicts
   contradict evidence hard gates? Violations →
   `profile_inconsistent` (exit 2, affected episode indices).
3. **Requirements validity** — is the experiment requirements
   document schema-correct? Violations → `requirements_invalid`
   (exit 2). See `S2S_ADMISSION_REQUIREMENTS_SCHEMA_8_2_6_2_4.md`.
4. **Admission decision correctness** — does each decision match
   recomputation from profile + exact requirements? Checked by
   `verify` (`decisions_verified`).
5. **Manifest integrity** — self-hash, profile hash, record
   identities, content re-hashes (`integrity_passed`).
6. **Adapter/raw-source fidelity** — NOT verifiable by the engine;
   remains an adapter obligation.

## Root contract

| JSON path | Type | Required | Null | Consumed by | If absent |
|---|---|---|---|---|---|
| `profile_version` | string `"s2s.profile.v1"` | yes | no | all | rejected |
| `dataset_id` | non-empty string | yes | no | inspect/assess/manifest/verify | rejected |
| `adapter_version` | string | no | no | informational | ignored |
| `identity` | object | no | no | inspect | `{}` |
| `action_contract` | object | no | no | inspect | `{}` |
| `observation_contract` | object | no | no | inspect | `{}` |
| `modalities` | object | no | no | inspect | `{}` |
| `temporal` | object | no | no | inspect | `{}` |
| `metadata` | object | no | no | inspect | `{}` |
| `known_limitations` | array of strings | no | no | inspect | `[]` |
| `episodes` | non-empty array | yes | no | everything | rejected |

## Episode contract (`episodes[]`)

| JSON path | Type | Required | Null | Consumed by | If absent |
|---|---|---|---|---|---|
| `episode_index` | integer (never bool/float/string) | yes | no | ordering, manifest, verify | rejected; duplicates rejected |
| `record_id` | non-empty string | yes | no | decisions, manifest, verify | rejected |
| `source_ref` | string | yes | no | manifest, verify | rejected |
| `n_steps` | integer or null | no | yes | informational | treated as unknown |
| `content_path` | string | paired* | no | verify re-hash | see pairing rule |
| `content_sha256` | 64-char hex string | paired* | no | verify re-hash | see pairing rule |
| `evidence` | `s2s.evidence_record.v1` object | yes | no | all decisions | rejected |
| `eligibility` | object | yes | no | all decisions | rejected |
| `selection_preference` | object | yes | no | assess/manifest sort key | rejected |

\* `content_path` and `content_sha256` must be supplied **together**;
supplying only one is `profile_invalid`.

## `eligibility` object

| Field | Type | Required | If absent |
|---|---|---|---|
| `verdict` | one of `ADMISSIBLE`, `CONDITIONAL`, `INADMISSIBLE`, `BLOCKED_NOT_ESTABLISHED` | yes | rejected |
| `reasons` | array of strings | no | treated as `[]` |
| `restrictions` | array of strings | no | treated as `[]` — a bare string like `"STALE"` is **rejected**, never iterated character-wise |

## `evidence` (`s2s.evidence_record.v1`)

`evidence_schema` must equal `"s2s.evidence_record.v1"` exactly. The
five sections below are required objects.

### `provenance`

| Field | Type | Required | Null | Consumed by |
|---|---|---|---|---|
| `verified_pair` | **strict boolean** | yes | no | consistency gate, `verified_pair`/`state_action` requirements |
| `n_steps` | integer or null | no | yes | `min_steps` requirement |
| `n_steps_rlds` | integer or null | no | yes | `min_steps` fallback |
| `n_steps_h5` | integer or null | no | yes | informational |
| `dataset_record_id` | string | no | no | informational |
| `source_package` | string | no | no | informational |

### `action_integrity`

| Field | Type | Required | Null | Consumed by |
|---|---|---|---|---|
| `all_finite` | **strict boolean** | yes | no | consistency gate |
| `dim` | integer or null | yes (key) | yes | consistency gate, `action_dim` requirement |
| `units` | string (`"UNKNOWN"` allowed) | no | no | `units_required` |
| `reference_frame` | string (`"UNKNOWN"` allowed) | no | no | `frame_required` |

### `observation_integrity`

| Field | Type | Required | Consumed by |
|---|---|---|---|
| `all_finite` | strict boolean when present | no | informational |

### `temporal`

| Field | Type | Required | Consumed by |
|---|---|---|---|
| `camera_sync` | string (`NOT_ASSESSED` etc.) | no | `camera_sync_required` |
| `images_in_bc_pipeline` | string (`EXCLUDED_UNSYNCED` etc.) | no | `modalities: ["camera"]` |
| `rlds_timestamps` | string (`ABSENT` etc.) | no | `timestamps_required` |

### `metadata`

| Field | Type | Required | Consumed by |
|---|---|---|---|
| `embodiment` | string (`"UNKNOWN"` allowed) | no | `embodiment_required` |

## `selection_preference`

Object; `key` is **optional** — may be omitted, `null`, or an empty
array when no sort key is used. When supplied it must be a JSON array
(the demo uses `[priority, score, -n_steps, index]`-style tuples).
Missing `key` never raises `KeyError`; `assess`/`manifest` emit
`null` deterministically.

## Unknown-field policy (deliberate)

- Unknown keys at **any** level are **allowed** — adapters may carry
  dataset-specific extension metadata.
- They are collected into `profile["_profile_warnings"]` (surfaced as
  `profile_warnings` in `inspect`/`assess`/`validate_dataset` output)
  and are **never interpreted as evidence**.
- Required engine fields are checked by exact name first, so a
  misspelled field (e.g. `evicence`, `all_finit`) cannot substitute
  for the real one — the real field's absence is itself an error.
- The five evidence sections and the fields above are the complete
  set the engine reads; anything else is opaque to admission.

## Requirements-vs-absent-evidence rule

When a requirement explicitly demands a property and the evidence
value is absent/`null`/an unknown-state string, the engine emits
`BLOCKED_NOT_ESTABLISHED` — never a silent pass. Established negative
values (e.g. `verified_pair:false`, `n_steps < min_steps`) remain
`INADMISSIBLE`. Schematically malformed values are rejected earlier
as `profile_invalid`.

## `verify --requirements` path override

`verify` accepts `--requirements <path>`; the explicit argument
overrides the requirements path recorded in the manifest. Semantic
identity remains bound by the requirements **SHA-256 + experiment_id**
recorded in the manifest — the recorded path is a locator, not
cryptographic proof of origin. Supplying a different document with
the same hash is impossible without a hash collision; supplying a
different document yields `requirements_identity_match:false` and
`all_passed:false`.
