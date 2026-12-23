# S2S Admission — Experiment Requirements Schema (0.1.1)

Requirements documents declare what an experiment needs from
admitted data. They can only **tighten** admission — they can never
rescue a Stage-1 `INADMISSIBLE` episode or override Stage-1
restrictions.

Schema identifier (required, exact match):

```json
"schema": "s2s.experiment_requirements.v1"
```

Since 0.1.1 the document is **strictly validated** before any
decision is produced. Unknown or misspelled keys at any level,
wrong JSON types, unsupported enum values and an incorrect `schema`
identifier are rejected with a machine-readable
`requirements_invalid` error (CLI exit 2). Nothing is silently
ignored.

## Root keys

| Key | Type | Required | Meaning |
|---|---|---|---|
| `schema` | string | yes | Must equal `s2s.experiment_requirements.v1` |
| `experiment_id` | string | no* | Recorded into manifests for identity matching |
| `experiment_version` | string | no | Free-form version label |
| `description` | string | no | Human-readable intent |
| `requires` | object | no (default `{}`) | Per-property requirements — see below |
| `acknowledge_conditional` | boolean | no | Permit CONDITIONAL episodes (with restrictions carried into the manifest) |
| `conditional_policy` | string enum | no | `allow_with_acknowledgement` (default) or `reject` |
| `forbidden_restrictions` | array of strings | no | Substrings; any match in an episode's restrictions → INADMISSIBLE |
| `notes` | array of strings | no | Free-form annotations |

\* `experiment_id` is optional for the engine but strongly
recommended: `verify` uses it (with the requirements SHA-256) to
confirm it is recomputing decisions under the exact document the
manifest was built from.

## `requires` keys

All keys optional; absent keys impose no requirement.

| Key | Type | Effect when truthy/required |
|---|---|---|
| `verified_pair` | boolean | Episode must have `provenance.verified_pair=true`, else INADMISSIBLE |
| `action_dim` | integer (not boolean) | `action_integrity.dim` must equal it, else INADMISSIBLE |
| `min_steps` | number (not boolean) | `provenance.n_steps` must be ≥ it, else INADMISSIBLE |
| `units_required` | boolean | `units="UNKNOWN"` → BLOCKED_NOT_ESTABLISHED |
| `frame_required` | boolean | `reference_frame="UNKNOWN"` → BLOCKED_NOT_ESTABLISHED |
| `timestamps_required` | boolean | `rlds_timestamps="ABSENT"` → BLOCKED_NOT_ESTABLISHED |
| `camera_sync_required` | boolean | `camera_sync` containing `NOT_ASSESSED` → BLOCKED_NOT_ESTABLISHED |
| `embodiment_required` | boolean | `metadata.embodiment="UNKNOWN"` → BLOCKED_NOT_ESTABLISHED |
| `modalities` | array of strings | Each entry must be `state_action` or `camera` (the only engine-evaluated modalities). `camera` + `images_in_bc_pipeline="EXCLUDED_UNSYNCED"` → BLOCKED; `state_action` requires a verified pair |

## Type strictness (0.1.1)

- Booleans must be JSON `true`/`false`. The string `"false"` is
  **rejected**, not coerced — in 0.1.0 it was silently truthy.
- `action_dim` must be an integer; `min_steps` a number. Booleans are
  rejected as numbers.
- `conditional_policy` must be exactly `allow_with_acknowledgement` or
  `reject` (case-sensitive). Any other value — including `"REJECT"` —
  is rejected rather than silently treated as allow.
- `modalities` entries must come from the supported set above;
  unsupported values are rejected rather than silently ignored.
- Unknown keys anywhere in the document are rejected with the field
  path, expected type/value and actual value in the error.

## Example

```json
{
  "schema": "s2s.experiment_requirements.v1",
  "experiment_id": "my_experiment_R1",
  "requires": {
    "verified_pair": true,
    "action_dim": 8,
    "min_steps": 50,
    "modalities": ["state_action"]
  },
  "acknowledge_conditional": true,
  "conditional_policy": "allow_with_acknowledgement",
  "forbidden_restrictions": []
}
```

## What requirements cannot do

- Rescue INADMISSIBLE episodes.
- Turn UNKNOWN/NOT_ASSESSED evidence into PASS — unverifiable
  requirements yield BLOCKED_NOT_ESTABLISHED.
- Authenticate the profile or prove adapter fidelity to raw data.
