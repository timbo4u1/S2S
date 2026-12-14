# Milestone 3E.2 — ALOHA Mobile Cabinet Adapter Implementation

Second real robot dataset adapter. Reuses the generic evidence contract v1.3.0 and generic diagnostic engine unchanged. No new diagnostics, no thresholds, no score/tier, no staging or commits.

## Scope

- Dataset: `lerobot/aloha_mobile_cabinet` @ revision `7a752b39f7e69de7e38aee485a6bab07528a061a` (Milestone 3E.1 audit).
- Source: local LeRobot parquet population under `milestone_3e1/downloads/` — `data/chunk-000/file-000.parquet` (9,040,158 B, sha256 `a3409d32…c57a`), `meta/episodes/chunk-000/file-000.parquet`, `meta/info.json`. Input hashes verified against the 3E.1 manifest before processing; source files never modified; nothing else downloaded.
- New module: `experiments/cross_embodiment/milestone_3e2/` (`aloha_adapter.py`, `run_aloha_assessment.py`, `outputs/`). Independent of DROID ingestion — no shared loader, no DROID field names, no DROID policies.

## Field mapping (actual source features → generic contract)

| Source feature | Generic location | Role | Shape/dtype | Descriptor |
|---|---|---|---|---|
| `observation.state` | `observations/joint_state` | observation, required | (1500,14) float32 | `expected_tail:14`, units UNKNOWN |
| `observation.effort` | `observations/effort` | observation | (1500,14) float32 | `expected_tail:14`, units UNKNOWN, semantics unresolved |
| `action` | `commands/action` | command | (1500,14) float32 | `expected_tail:14`, units UNKNOWN, controller semantics unverified |
| `next.done` | `action_eligibility/next_done` | action_eligibility | (1500,) bool | `expected_tail:1` |
| `timestamp` | `timestamp_domains/robot_state/episode_elapsed_s` | clock domain | (1500,) float32 | `clock_roles` → `robot_state`; seconds inferred; resets per episode |
| `frame_index`,`episode_index`,`index`,`task_index` | `field_semantics.episode_metadata` + `locators` | metadata | int64 | episode/frame locators preserved |
| `observation.images.cam_{high,left_wrist,right_wrist}` | `modality_availability.camera_*` + `field_semantics.camera_streams` | camera modality | declared, not payload | availability **PARTIAL**; independent video clock; no robot-sync mapping |

Motor ordering preserved verbatim from `meta/info.json` (14 channels: left arm indices 0–6, right arm 7–13, grippers at 6/13) in `field_semantics.motor_channel_names`. All units are `UNKNOWN`; effort is documented as physically unresolved (not assumed torque/current); action is preserved as a separate stream without assuming controller semantics.

## Acquisition and modality honesty

- `parquet_robot_state_action`: `AVAILABLE` (all 85 episodes present, verified).
- Three camera modalities: `PARTIAL` for every episode — the dataset declares them, but only 1 of 6 video files (~16 MB sample) is local and its episode coverage is unmapped. No camera availability is inferred from declarations.
- `camera_clock_domains` is empty: no per-frame video timestamps exist locally, so camera timestamp diagnostics remain absent/NOT_ASSESSED and camera↔robot alignment is never claimed (`sync_mapping_to_robot_clock: NONE_VERIFIED`).
- `relationships` is empty: no sequence-compatibility policy (DROID's 0/+1 policy not reused) and no correspondence claims.

## Timestamp semantics

Each episode's `timestamp` becomes its own `robot_state/episode_elapsed_s` domain (resets to 0.0, ends ≈29.98, strictly monotonic — measured in 3E.1). Timestamps are never concatenated across episodes. `ROBOT_SAMPLING_INTERVAL` selects the domain via explicit `clock_roles` metadata (3D.1.3 path) and remains descriptive `NOT_ASSESSED`.

## Milestone 3E.2.1 review fixes

- **Strict adapter input validation**: `normalize_aloha_evidence()` now rejects non-dict records, missing `available`/`n_steps` keys, non-boolean `available` (`"false"`, `1`, `None`, lists), non-integer/boolean/negative `n_steps`, non-dict `datasets`, available records without a datasets object, and unavailable records carrying steps or payload — all before evidence construction, with no `bool()`/`int()` coercion.
- **Camera acquisition semantics separated**: dataset-level video coverage is recorded in `field_semantics.video_acquisition_coverage` (6 declared remote files, 1 local file, `episode_mapping: UNMAPPED`, `dataset_level: PARTIAL`). Episode-level camera modalities are now `RAW_UNAVAILABLE` for all 85 episodes because no verified episode-mapped local payload exists — camera availability is never derived from Parquet availability or dataset declarations.
- **Explicit camera timestamp finding**: every report now carries an adapter-side `ROBOT_CAMERA_TIMESTAMP_INTEGRITY` `CheckResult` — `NOT_ASSESSED`, `domain=ROBOT`, `scope=EPISODE`, `clock_domain=null`, `not_assessed_reason=NO_EPISODE_MAPPED_CAMERA_TIMESTAMPS` — resolving the discrepancy between the report's NOT_ASSESSED claim and the missing check. No artificial timestamp arrays or clock domains; idempotent; JSON round-trip safe.
- **PASS qualification**: the summary now states explicitly that PASS covers only supported checks that ran; camera timestamp diagnostics, camera-to-robot synchronization, physical units, and action/effort semantics remain NOT_ASSESSED/UNKNOWN. Not ALOHA certification.
- **Source portability**: `source.path` and locator refs use the dataset-relative `data/chunk-000/file-000.parquet`; the revision-pinned HF `uri`, `sha256`, and `revision` are retained in `source` and `record.provenance`. No absolute `/Users/...` paths in evidence.

## Diagnostic outcome (actual findings, not expected)

Command: `python3 experiments/cross_embodiment/milestone_3e2/run_aloha_assessment.py`

- Episodes processed: **85** (metadata-declared 85; every episode exactly 1,500 rows; 127,500 total rows; dims 14/14/14 verified).
- Episode statuses: **PASS=85, WARNING=0, RAW_UNAVAILABLE=0, FAIL=0**; warning/fail findings: **0**.
- Per-report diagnostics honestly degrade where unsupported: `ROBOT_SEQUENCE_LENGTH_COMPATIBILITY`, `ROBOT_JOINT_CARTESIAN_CONTINUITY`, `ROBOT_JOINT_STATE_SEGMENT_PLATEAU` → `NOT_ASSESSED` (no Cartesian field, no `joint_positions`-named field, no verified policy); `ROBOT_SAMPLING_INTERVAL` → `NOT_ASSESSED` descriptive; `ROBOT_CAMERA_TIMESTAMP_INTEGRITY` → explicit adapter-side `NOT_ASSESSED` (no episode-mapped camera timestamps, no sync mapping); `ROBOT_TIMESTAMP_DOMAIN_INTEGRITY` → `PASS` on the robot clock; container/numeric-finite/schema-dimensions/state-availability → `PASS`. Each report now has 10 checks (5 PASS, 5 NOT_ASSESSED).
- Camera modalities: episode-level `RAW_UNAVAILABLE` ×3 per episode; dataset-level coverage `PARTIAL`/`UNMAPPED` recorded in field semantics.
- All 85 `AssessmentReport`s written to `outputs/reports/ep_000.json`…`ep_084.json`; summary at `outputs/aloha_assessment_summary.json`.

Uniform PASS is a real result, not an expectation: ALOHA's clean monotonic timestamps and complete dense arrays pass the supported checks, while unsupported semantics (effort meaning, action controller type, camera sync, Cartesian continuity, plateau corroboration) correctly remain NOT_ASSESSED rather than being forced.

## Verification

- `python3 -m pytest tests/test_robot_aloha_adapter.py -q` → **30 passed** (covers loading, population reconciliation, 14-dim mappings, motor ordering, obs/action separation, UNKNOWN semantics, timestamp monotonicity/reset, camera modalities and coverage, partial video, NOT_ASSESSED camera timestamps, missing-episode RAW_UNAVAILABLE, strict input validation, portable provenance, malformed descriptors, serialization round-trip, determinism, diagnostic classification, DROID adapter hash unchanged)
- Focused suites (generic interface + robot assessment + testbench + schema + Human adapter + ALOHA): **134 passed, 1 warning**
- DROID parity re-check: `run_droid_assessment.py` → **PASS=76, WARNING=4, RAW_UNAVAILABLE=20, FAIL=0**, 8 warning findings — unchanged
- `python3 -m pytest -q` → **515 passed, 14 warnings in 138.66s**

## Modified/created files

- `experiments/cross_embodiment/milestone_3e2/__init__.py`, `aloha_adapter.py`, `run_aloha_assessment.py`, `reproducibility_manifest.json`
- `experiments/cross_embodiment/milestone_3e2/outputs/*` (85 reports + summary)
- `tests/test_robot_aloha_adapter.py`
- `experiments/cross_embodiment/MILESTONE_3E2_IMPLEMENTATION_REPORT.md`

Not modified: `quality_schema.py`, `generic_checks.py`, `assessment.py`, `evidence_contract.py`, `droid_adapter.py`, Human engine/adapter, historical DROID outputs, original ALOHA data, production APIs/CLI.

## Decision

- **GO for DROID implementation**: DROID reproduction unchanged (76/4/20/0, 8 warnings).
- **CONDITIONAL GO for generic robot-interface portability**: the same unmodified contract v1.3.0 + engine successfully assessed a genuinely different robot (dual-arm 14-dim ALOHA vs single-arm 7-dim DROID) with honest degradation. Conditions: effort/action/state units remain UNKNOWN pending documentation; camera modalities are PARTIAL with no sync mapping; plateau/sequence/camera-timestamp diagnostics remain NOT_ASSESSED until adapters supply justified semantics. This is not cross-dataset validation (reserved for 3E.3) and not robot certification.
