# Milestone 3D.1.2 — Final Generic Evidence Contract Validation

Validation-hardening milestone only. No new robot-quality checks, no robot certification, no universal score/tier, no production code/schema/human-adapter/adapter changes, no Milestone 3B/3C implementation changes, no original-data modification, no staging or commits.

## Resolved review findings

- **Non-whitespace required strings**: the shared `_nonempty_str` helper (empty or whitespace-only rejection) is now covered by regression tests for every required string: `source.adapter`/`adapter_version`/`dataset_id`, all three source locators (`path`/`uri`/`source_id`), sequence-policy `source_modality`/`target_modality`/`policy_source`/`justification`, descriptor `units`/`semantics`/`source`, field-descriptor names, and modality names. Non-whitespace values (including padded-but-nonempty strings) remain accepted.
- **Zero-sample shape validation**: first-dimension checks now follow explicit descriptor semantics instead of section/role inference alone. `sample_aligned` (boolean) is authoritative; `expected_tail` implies per-sample alignment; `expected_shape` implies temporal alignment only when its first element is the symbolic `"n_steps"`; `role: "metadata"` is never temporal; payload roles remain sample-aligned by default and undescribed fields are temporal only inside `observations`/`commands`. A `PARTIAL` episode with `n_steps=0` rejects descriptor-declared sample-aligned arrays with nonzero rows, while fixed-shape episode-level metadata (e.g. `(5,)` or `(5,3)`) validates at both `n_steps=0` and `n_steps>0`.
- **Strict `base_evidence()`**: rejects boolean/string/numeric-string episode IDs, non-boolean `available`, boolean/string/negative/float `n_steps`, non-dict `source`, and non-string or unknown `acquisition_state` — all as `ValueError`, never silent coercion or `TypeError`. `n_steps` is stored via `int(n_steps)` without the previous `or 0` fallback.
- **`expected_shape` consistency**: option A adopted. `"n_steps"` is an explicit symbolic first dimension, permitted only at index 0; remaining elements must be non-negative integers. The contract validator requires declared sample-aligned first dimensions to equal `n_steps`; `generic_checks.probe_schema_dimensions` resolves `"n_steps"` to the episode step count before literal shape comparison. Fixed integer `expected_shape` values describe constant shapes and carry no temporal implication. Malformed shapes (`["n_steps","n_steps"]`, `[7,"n_steps"]`, non-integer/negative/boolean entries, empty lists, bare strings) are rejected.
- **Modality state error handling**: membership tests are type-guarded throughout — `acquisition_state`, descriptor `role`, and `modality_availability` values that are lists/dicts/other non-strings now raise the contract's descriptive `ValueError` instead of Python `TypeError` (previously confirmed for unhashable `acquisition_state` and `role`).
- **Portability refinement**: `ROBOT_SAMPLING_INTERVAL` domain selection now resolves clock role per domain — explicit adapter metadata (`clock_roles[domain]` or `field_semantics.clock_domains[domain].role`) takes precedence over the legacy `robot_state`/`control` substring fallback, which applies only to domains without explicit role metadata. Non-string role values cannot raise `TypeError`. The check remains descriptive and `NOT_ASSESSED`; no quality threshold was introduced. The generic assessment canonicalizer already contains no dataset-specific metadata keys; adapter-private provenance collections (e.g. DROID `_observed_*` lists) are not in the canonical sort list, so the DROID adapter owns their ordering — verified, no change required.

## DROID regression and parity

Command: `python3 experiments/cross_embodiment/milestone_3d/run_droid_assessment.py`

Outputs: `milestone_3d/outputs/robot_assessment_summary.json` and `milestone_3d/outputs/reports/ep_000.json` … `ep_099.json` (regenerated).

Reproduced population:

- total RLDS episodes: **100**
- HDF5 acquisition files/containers evaluated: **100**
- valid HDF5: **80**
- HDF5 `RAW_UNAVAILABLE`: **20**
- verified RLDS/HDF5 pairs: **80**
- unresolved correspondence: **20**
- valid HDF5 without verified RLDS: **0**

Episode status counts preserved: **PASS=76, WARNING=4, RAW_UNAVAILABLE=20, FAIL=0**.

All eight WARNING findings preserved with identical episodes, check IDs, scopes, segment IDs, and clock domains: episodes 38, 55 (×2), 61 (×2) `ROBOT_JOINT_STATE_SEGMENT_PLATEAU` SEGMENT findings; episode 78 `ROBOT_SEQUENCE_LENGTH_COMPATIBILITY` EPISODE and two `ROBOT_CAMERA_TIMESTAMP_INTEGRITY` SEGMENT findings on `cameras/28834630_estimated_capture` and `cameras/28834630_frame_received`.

HDF5 availability, RLDS availability, and correspondence remain distinct in `modality_availability` and `metadata.correspondence.relationships`.

## Verification

- `python3 -m pytest tests/test_robot_generic_interface.py -q` → **30 passed**
- `python3 -m pytest tests/test_robot_generic_interface.py tests/test_robot_assessment.py tests/test_robot_data_testbench.py tests/test_cross_embodiment_schema.py tests/test_cross_embodiment_human_adapter.py -q` → **99 passed, 1 warning** in 9.02s
- `python3 experiments/cross_embodiment/milestone_3d/run_droid_assessment.py` → reproduced **PASS=76, WARNING=4, RAW_UNAVAILABLE=20, FAIL=0**, 8 warning findings
- `python3 -m pytest -q` → **480 passed, 14 warnings in 606.31s**
- Warnings: urllib3 LibreSSL notice plus pre-existing NumPy invalid-value/divide warnings in unrelated tests.

Regression coverage added (11 new tests): whitespace-only rejection for every required source/policy/descriptor/modality string; zero-sample `PARTIAL` rejection of nonzero-row descriptor-declared sample-aligned arrays (via `expected_tail`, explicit `sample_aligned`, and symbolic `expected_shape`); legitimate episode-level metadata at zero and nonzero samples; strict `base_evidence` input types including unhashable `acquisition_state`/`role`; `expected_shape` symbolic `"n_steps"` dimension resolution and rejection of malformed symbolic usage; invalid `modality_availability` value/key types; non-DROID clock-role metadata via both `clock_roles` and `field_semantics.clock_domains` with explicit-role precedence over name substrings.

## Modified files

- `experiments/cross_embodiment/milestone_3d/evidence_contract.py` (contract `1.2.0`)
- `experiments/cross_embodiment/milestone_3d/generic_checks.py`
- `tests/test_robot_generic_interface.py`
- `experiments/cross_embodiment/milestone_3d/GENERIC_EVIDENCE_CONTRACT.md`
- `experiments/cross_embodiment/milestone_3d/reproducibility_manifest.json`
- `experiments/cross_embodiment/MILESTONE_3D_IMPLEMENTATION_REPORT.md`
- Regenerated `experiments/cross_embodiment/milestone_3d/outputs/*`

`assessment.py` and `droid_adapter.py` required no changes; their current hashes are recorded in the manifest.

Not modified: shared `quality_schema.py`, PhysicsEngine, Human adapter, Milestone 3B/3C implementations, production APIs/CLI, historical experiments, or original DROID files.

## Decision

- **GO for DROID-specific implementation**: the DROID adapter reproduces the accepted diagnostic population and all eight warning findings exactly through the hardened generic interface.
- **GO for generic robot-interface portability at the contract level**: validation is now strict on types and whitespace, temporal-alignment semantics are explicit and descriptor-driven, `expected_shape` has one consistent contract, and clock-role selection prefers adapter metadata over name heuristics. This is contract-level portability only — it is not second-dataset validation and not robot certification readiness.
