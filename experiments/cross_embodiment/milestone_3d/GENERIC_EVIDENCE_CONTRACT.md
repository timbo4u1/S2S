# Milestone 3D.1 Generic Robot Evidence Contract

Version: `1.3.0` (`evidence_contract.CONTRACT_VERSION`)

The generic contract is the only input accepted by the Milestone 3D diagnostic engine. Dataset adapters translate source formats into this structure; the engine does not read HDF5/RLDS files or depend on source-specific field names, fixed joint counts, Cartesian assumptions, or relationship identifiers.

## Required top-level keys

- `contract_version`: must equal `"1.3.0"`.
- `episode_id`: non-negative integer, not boolean.
- `available`: boolean.
- `acquisition_state`: one of `AVAILABLE`, `PARTIAL`, `RAW_UNAVAILABLE`.
- `n_steps`: non-negative integer, not boolean.
- `source`: object with stable provenance. Required: non-empty `adapter`, `adapter_version`, `dataset_id`, and at least one stable locator (`path`, `uri`, or `source_id`). All required provenance strings must be non-whitespace; empty or whitespace-only values are rejected. Optional `sha256` must be a 64-character hex digest when present. Streaming/non-file sources may use `source_id` without a hash.
- `observations`, `commands`, `controller_info`, `action_eligibility`: objects of arrays/metadata.
- `timestamp_domains`: object mapping clock-domain identifier to timestamp array. Keys must be non-empty, non-whitespace strings.
- `camera_clock_domains`: list of clock identifiers that are camera clocks; entries must be non-empty, non-whitespace strings and must reference `timestamp_domains`.
- `clock_domains`: list declaring all timestamp domains when timestamps are present; entries must be non-empty, non-whitespace strings.
- `clock_roles` (optional): object mapping a declared clock-domain identifier to a non-empty string role name. Every key must reference a declared clock domain (a `timestamp_domains` key or a `clock_domains` entry); malformed role metadata raises the contract validation error rather than silently falling back to name matching.
- `field_semantics.clock_domains` (optional, inside `field_semantics`): object mapping clock-domain identifiers to metadata objects. A supplied `role` must be a non-empty string; non-object values are rejected.
- `field_semantics`: field-level meaning, units, frames, acquisition distinction, declared schema, and observed fields.
- `field_descriptors`: adapter-provided topology/role requirements.
- `relationships`: generic modality relationship metadata, including optional `sequence_compatibility` policy.
- `modality_availability`: explicit modality-to-acquisition-state mapping.
- Optional context: `expected_steps`, `locators`.

## Field descriptors

Each descriptor is keyed by a non-whitespace normalized field name and must include `role` (`observation`, `command`, `controller_info`, `action_eligibility`, or `metadata`), `required` boolean, `units`, `semantics`, and `source`; `units`, `semantics`, and `source` must be non-whitespace strings. Optional `expected_tail`, `expected_shape`, `sample_aligned`, `coordinate_frame`, `specification_source`, and `source_path` are supported.

Rules:

- The engine validates dimensions only against adapter-established descriptors, for `observations`, `commands`, `controller_info`, and `action_eligibility` payload fields alike.
- Unknown expected dimensions are not failed; fields without `expected_tail`/`expected_shape` are reported as unknown-dimension fields, and when no descriptor establishes any dimension the check returns `NOT_ASSESSED`.
- Required-observation policy comes from descriptors; a robot without a gripper or Cartesian field is not warned unless its profile requires that field.
- No fixed seven-joint or six-dimensional assumptions exist in the generic engine.

### Temporal alignment of payload fields

The contract distinguishes sample-aligned arrays, episode-level metadata, and other non-temporal values. A payload field's first dimension is checked against `n_steps` only when the descriptor establishes temporal alignment:

- `sample_aligned: true|false` is authoritative when present.
- `expected_tail` (non-null) declares a per-sample trailing dimension, so the field is sample-aligned.
- `expected_shape` declares temporal alignment only when its first element is the symbolic string `"n_steps"`; all other elements must be non-negative integers. A fixed integer `expected_shape` (e.g. `[5, 3]`) describes a constant shape and does not imply temporal alignment.
- `role: "metadata"` is never treated as temporally aligned.
- Payload roles (`observation`, `command`, `controller_info`, `action_eligibility`) are sample-aligned by default; fields without a descriptor are treated as sample-aligned only inside the `observations` and `commands` sections. Arbitrary metadata is not inferred to be temporal.

A `PARTIAL` episode with `n_steps=0` therefore rejects descriptor-declared sample-aligned arrays with nonzero rows, while legitimate episode-level metadata (e.g. a fixed-size `(5,)` vector) remains valid.

## Sequence compatibility policy

`relationships.sequence_compatibility` must contain non-whitespace `source_modality`, `target_modality`, `policy_source`, and `justification`, plus `allowed_deltas`, `verified`, and `limitations` when present. Without a verified adapter policy, sequence-length compatibility is `NOT_ASSESSED`. Length compatibility never proves sample-level alignment.

## Modality and relationship metadata

`modality_availability` maps non-whitespace source modality names to acquisition states; values must be strings drawn from the acquisition-state set (malformed lists, dicts, or other types raise the contract validation error, not a `TypeError`). `relationships` describes source-to-target correspondence and evidence; `sequence_compatibility` is excluded from correspondence verification. The assessment layer does not invent `rlds_h5_verified` for unrelated datasets.

## Acquisition consistency

- `available=False` requires `acquisition_state="RAW_UNAVAILABLE"`, `n_steps=0`, and no payload.
- `RAW_UNAVAILABLE` must not contain a purported available payload.
- Zero-sample available evidence must be `PARTIAL`.
- `PARTIAL` remains `PARTIAL`; `AVAILABLE` is not silently recomputed.
- Payload-section first dimensions must agree with `n_steps` where applicable.

## Source composition

`DatasetRecord.source_type` is derived from actual payload composition: observation-only, command-only, mixed observation/command, or no observation/command payload. It is not unconditionally mixed.

## Semantics rules

- Observations are not assumed to be direct sensor measurements; preserve measured/estimated/reported/commanded/derived semantics or `UNKNOWN`.
- Commands are command-derived and must not be treated as measured state.
- `skip_action` is action eligibility metadata, not a clock.
- Clock domains remain independent unless an explicit verified synchronization mapping is supplied.
- `ROBOT_SAMPLING_INTERVAL` remains descriptive and `NOT_ASSESSED`. Domain selection prefers explicit adapter-supplied clock-role metadata (`clock_roles[domain]` or `field_semantics.clock_domains[domain].role` in `{robot_state, control, sampling}`); domains without explicit role metadata fall back to `robot_state`/`control` identifier substrings. No quality threshold is applied.
- Missing, unsupported, or insufficient evidence produces `NOT_ASSESSED`.
