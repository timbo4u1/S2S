# Milestone 3E.1 — ALOHA Mobile Cabinet Second-Dataset Evidence Audit

Read-only audit. No adapter implemented, no contract/engine changes, no corruption injection, no staging or commits.

## 1. Dataset identity

- Repository: `lerobot/aloha_mobile_cabinet` (Hugging Face, public, ungated)
- **Revision inspected: `7a752b39f7e69de7e38aee485a6bab07528a061a`** (API `sha`, `lastModified` 2025-10-23T14:03:34Z)
- License: apache-2.0; `codebase_version: v3.0`; `robot_type: aloha`
- Remote tree: 25 entries, ~1.7416 GB total (metadata API, `recursive=true`)

## 2. Remote inventory (verified via HF tree API)

| Path | Size (bytes) | Notes |
|---|---|---|
| `README.md` | 5,905 | dataset card, embeds info.json |
| `.gitattributes` | 2,419 | LFS rules |
| `meta/info.json` | 5,416 | features/schema |
| `meta/stats.json` | 11,676 | per-feature min/max/mean/std/count |
| `meta/tasks.parquet` | 2,391 | 1 task row |
| `meta/episodes/chunk-000/file-000.parquet` | 163,588 | 85 episode records, 81 columns |
| `data/chunk-000/file-000.parquet` | 9,040,158 | all 127,500 rows, 1 row group |
| `videos/observation.images.cam_high/chunk-000/file-000.mp4` | 522,399,460 | |
| `videos/observation.images.cam_high/chunk-000/file-001.mp4` | 119,913,364 | |
| `videos/observation.images.cam_left_wrist/chunk-000/file-000.mp4` | 521,516,957 | |
| `videos/observation.images.cam_left_wrist/chunk-000/file-001.mp4` | 16,235,223 | sampled, see §5 |
| `videos/observation.images.cam_right_wrist/chunk-000/file-000.mp4` | 520,132,778 | |
| `videos/observation.images.cam_right_wrist/chunk-000/file-001.mp4` | 32,218,476 | |

Video total ≈ **1.731 GB** across 3 cameras × 2 files. Parquet+meta total ≈ **9.36 MB**.

**Metadata inconsistencies recorded:**
- `info.json` declares `data_files_size_in_mb: 100` — actual data parquet is 9.04 MB.
- `info.json` declares `video_files_size_in_mb: 500` — actual videos total ≈ 1,731 MB (~3.5× claim).
- Dataset card homepage/paper/citation are "More Information Needed" — no provenance documentation beyond LeRobot boilerplate.
- `meta/stats.json` `timestamp` stats are dataset-global aggregates (min 0.0, max 29.98, count 127,500) that mask per-episode reset behaviour; per-episode stats columns in the episodes parquet carry the same 0→29.98 range for every episode.

## 3. Published-baseline verification (all claims checked against data)

| Claim | Verified | Evidence |
|---|---|---|
| 85 episodes | ✅ | `episode_index` 0–84, 85 unique, episodes parquet 85 rows |
| 127,500 frames | ✅ | parquet `num_rows=127,500`; `index` 0–127,499 monotonic |
| 50 FPS | ✅ (nominal) | `fps:50` in info.json; measured dt ≈ 0.020 s (see §5) |
| Three cameras | ✅ | `cam_high`, `cam_left_wrist`, `cam_right_wrist` video features |
| 640×480 video | ✅ | ffprobe on sampled file: 640×480, yuv420p |
| 14-dim `observation.state` | ✅ | list→(127500,14) float32 |
| 14-dim `action` | ✅ | (127500,14) float32 |
| 14-dim `observation.effort` | ✅ | (127500,14) float32 |

Additional verified facts: every episode has exactly **1,500 frames** (85×1500=127,500); `task_index` is always 0; `next.done` is true on exactly one row per episode; `frame_index` is contiguous 0–1499 within every episode; `index` is a contiguous global row counter.

Sampled video verification (`cam_left_wrist/.../file-001.mp4`, 16,235,223 B, sha256 `0d0b696e…4316`): codec **av1** (not h264), 640×480, `r_frame_rate=50/1`, 4,500 frames, 90.0 s duration — consistent with info.json `video_info` (av1/yuv420p/50 fps).

## 4. Robot and field semantics

`info.json` `features` + motor names (identical ordering for `observation.state`, `observation.effort`, `action`):

`left_waist, left_shoulder, left_elbow, left_forearm_roll, left_wrist_angle, left_wrist_rotate, left_gripper, right_waist, right_shoulder, right_elbow, right_forearm_roll, right_wrist_angle, right_wrist_rotate, right_gripper`

Dual-arm ALOHA: 6 arm joints + 1 gripper per side, waist shared-named per side. Gripper channels are indices 6 and 13.

| Source feature | Generic role | Shape | Dtype | Units | Physical semantics | Clock domain | Provenance |
|---|---|---|---|---|---|---|---|
| `observation.state` | observation | (1500,14)/ep | float32 | UNKNOWN (per-channel likely mixed; grippers ≈[0,1]) | reported joint/state vector; direct-sensor status NOT documented | robot episode clock | `data/chunk-000/file-000.parquet` |
| `observation.effort` | observation | (1500,14)/ep | float32 | UNKNOWN (magnitudes ±5,471) | motor effort/current-like signal; torque vs effort UNRESOLVED | robot episode clock | same |
| `action` | command | (1500,14)/ep | float32 | UNKNOWN | 14-dim action vector; controller semantics undocumented | robot episode clock | same |
| `timestamp` | metadata→clock | (1500,1)/ep | float32 | seconds (inferred, see §5) | elapsed episode time, resets per episode | `robot_state/episode_elapsed` candidate | same |
| `frame_index` | metadata | (1500,1)/ep | int64 | index units | 0–1499 contiguous per episode | — | same |
| `episode_index` | metadata | scalar/ep | int64 | index units | 0–84 | — | same + episodes parquet |
| `index` | metadata | (1500,1)/ep | int64 | index units | global row 0–127,499 | — | same |
| `task_index` | metadata | scalar | int64 | index units | always 0 | — | same + tasks.parquet |
| `next.done` | action_eligibility/metadata | (1500,1)/ep | bool | — | terminal flag, 1/episode | — | same |
| `observation.images.cam_high` | camera | 640×480×3 @50fps | video av1 | — | third-person camera stream | independent video clock | `videos/.../cam_high/*.mp4` |
| `observation.images.cam_left_wrist` | camera | 640×480×3 @50fps | video av1 | — | left wrist camera | independent video clock | `videos/.../cam_left_wrist/*.mp4` |
| `observation.images.cam_right_wrist` | camera | 640×480×3 @50fps | video av1 | — | right wrist camera | independent video clock | `videos/.../cam_right_wrist/*.mp4` |

Semantics cautions (verified, not assumed):
- `action` is **not** a copy of `observation.state`: mean |action−state| = 0.0364, max 1.065, zero identical rows. Lag-1 alignment is not exact either (mean |a[t]−s[t+1]| = 0.0326). It is a distinct commanded/target-like vector, but whether it is executed joint-position targets, policy outputs, or mixed per-channel commands is **undocumented**.
- Gripper channels behave like positions: state grippers ∈ [−0.02, 1.0]; action grippers ∈ [−0.22, 1.14] — slightly overshooting [0,1], consistent with position targets but not proof.
- `observation.effort` is never all-zero (per-channel zero fractions 0.7%–41%); channel 12 is zero 41% of the time. Whether it is torque, current, or motor effort is **unresolved** — preserve UNKNOWN.
- `observation.state` ranges [−2.005, 2.362]; all 14 channels have std > 0.24 (no constant channels). Radians vs normalized units are undocumented.

## 5. Timestamps and episode structure (measured on all 127,500 rows)

- `timestamp` is float32, **resets to 0.0 at the start of every episode**, ends at 29.98 for all 85 episodes.
- Strictly monotonic within every episode: min Δt = 0.01999855 s, max Δt = 0.02000046 s across all episodes; **0 non-monotonic episodes, 0 duplicate transitions** (float32 quantization visible at ~1e-6 s level but ordering preserved).
- 1,500 frames × ~0.02 s ≈ 30 s per episode — consistent with nominal 50 FPS, but this is descriptive only; float32 timestamps cannot prove capture-rate correctness.
- `frame_index` contiguous 0–1499 in all 85 episodes; `index` contiguous globally.
- Timestamp **units**: seconds is inferred (0→29.98 over 1500 frames at declared 50 fps); not explicitly documented — record as inferred-seconds, confidence medium.
- **Camera/robot synchronization**: episodes parquet carries per-camera `videos/.../from_timestamp`/`to_timestamp` ranges that **diverge across cameras and episodes** (e.g., cam_high reaches ~1980 s, wrists ~2460 s dataset-wide) — these are video-stream clock values, not episode-relative. There is **no published sync mapping** between robot `timestamp` and video frame times. Camera timestamp integrity beyond per-stream monotonicity is NOT verifiable without decoding video PTS; treat all three cameras as independent clock domains.
- Sampled video file-001: 4,500 frames @50 fps = 90 s — consistent with ~3 episodes of video per file-001 (exact episode↔file mapping not stated in metadata; `data/file_index` exists but video chunk assignment is implicit — flag for adapter milestone).

## 6. Generic contract v1.3.0 compatibility

Mapping (no contract changes made or needed):

- `observation.state`/`effort`/`action` → `observations`/`commands` payloads as (n,14) float32 arrays; descriptors `expected_tail: 14`, `sample_aligned` implicit via payload role; `role: observation|command`; `units: "UNKNOWN"`; `semantics` strings must preserve uncertainty (e.g. `reported_or_estimated_joint_state_unverified_units`, `motor_effort_semantics_unresolved`, `action_vector_controller_semantics_unverified`).
- Motor ordering (14 names, left-arm block then right-arm block, grippers at 6/13) → `field_semantics` channel-name metadata; the engine has no per-channel-name requirement.
- `timestamp` → `timestamp_domains`, e.g. `{"robot_state/episode_elapsed_s": array}`; declare `clock_roles`/`field_semantics.clock_domains[].role = "robot_state"` or `"sampling"` so `ROBOT_SAMPLING_INTERVAL` selects it via explicit role metadata (validated contract path from 3D.1.3).
- `frame_index`, `episode_index`, `index`, `task_index`, `next.done` → episode/sample metadata or `action_eligibility` (`next.done`); per-step scalars would need `sample_aligned` descriptor honesty — prefer episode-level metadata semantics where they are not payload.
- Cameras → provenance only for this milestone; `camera_clock_domains` cannot be honestly populated without per-frame video timestamps (NOT_ASSESSED path exists).
- Provenance: `source = {adapter: "lerobot_aloha_parquet", adapter_version, dataset_id: "aloha_mobile_cabinet", path/uri/source_id, sha256}` — parquet sha256 recorded in manifest; HF resolve URL available as `uri`; `source_kind` can mark parquet+mp4 multimodal provenance.
- Partial acquisition: contract supports `PARTIAL`/`RAW_UNAVAILABLE`; all 85 episodes are complete, so no partial population exists natively — missing-episode handling would be adapter-synthesized only.
- 14-dim dual-arm topology differs from DROID 7-joint single arm — good portability test; no fixed joint counts in engine.

## 7. Diagnostic applicability classification

| Diagnostic | Classification | Basis |
|---|---|---|
| ROBOT_CONTAINER_INTEGRITY | DIRECTLY_SUPPORTED | parquet episode = container; RAW_UNAVAILABLE path exists |
| ROBOT_NUMERIC_FINITE | DIRECTLY_SUPPORTED | all float fields verified finite (state/effort/action) |
| ROBOT_SCHEMA_DIMENSIONS | SUPPORTED_WITH_ADAPTER_MAPPING | needs descriptors w/ expected_tail=14; "n_steps" symbolic shapes optional |
| ROBOT_SEQUENCE_LENGTH_COMPATIBILITY | NOT_APPLICABLE | single-source dataset; no cross-modal pair, no expected_steps; DROID 0/+1 policy must NOT be reused |
| ROBOT_STATE_AVAILABILITY | SUPPORTED_WITH_ADAPTER_MAPPING | required-observation descriptors define policy |
| ROBOT_TIMESTAMP_DOMAIN_INTEGRITY | DIRECTLY_SUPPORTED (robot clock) | measured monotonic, no duplicates/reversals in all 85 eps |
| ROBOT_CAMERA_TIMESTAMP_INTEGRITY | NOT_ASSESSED | no per-frame video timestamps without decode; only episode-level stream ranges exist |
| ROBOT_SAMPLING_INTERVAL | SUPPORTED_WITH_ADAPTER_MAPPING | explicit clock-role metadata selects domain; remains descriptive NOT_ASSESSED |
| ROBOT_JOINT_CARTESIAN_CONTINUITY | NOT_APPLICABLE→NOT_ASSESSED | no Cartesian field; probe already returns NOT_ASSESSED |
| ROBOT_JOINT_STATE_SEGMENT_PLATEAU | SUPPORTED_WITH_ADAPTER_MAPPING | needs `joint_positions`-named (n,14) observation + optional command fields; DROID corroboration assumptions must not be reused — independent-channel corroboration will rest on `observation.effort`→`joint_torques`-style mapping only if semantics justify it (currently unresolved → likely command-changes-only corroboration) |

No diagnostic requires contract or engine changes.

## 8. Minimal local acquisition plan (this Mac)

Already acquired for this audit (~25.5 MB total, all hashes in manifest):
- `meta/info.json`, `meta/stats.json`, `meta/tasks.parquet`, `meta/episodes/chunk-000/file-000.parquet`, `README.md` — remote metadata.
- `data/chunk-000/file-000.parquet` (9.04 MB) — **complete frame population**; required for any episode-level audit/adapter dev. Already downloaded; no further data download needed for 3E.2 adapter development.
- One bounded video: `cam_left_wrist/.../file-001.mp4` (16.2 MB) — codec/resolution/fps verification only.

Recommended for 3E.2+: reuse the downloaded parquet set; **do not** download the remaining ~1.715 GB of video unless a camera-frame experiment specifically requires it (state that requirement and byte cost before doing so). `ffprobe`/`ffmpeg` already installed for any bounded video checks.

Environment: python 3.9.6, `huggingface_hub 0.36.2`, `pyarrow 21.0.0`, `pandas 2.3.3`, `numpy 1.26.4` — all present; **no installs required**, no conflict with the S2S production environment (downloads are plain HTTPS via `hf_hub_download`, not `datasets`/`lerobot` pipelines).

## 9. Experimental opportunities (for later milestones, no corruption now)

- Different topology: 14-dim dual-arm vs DROID 7-dim single arm — descriptor-driven dimension checks.
- Observation vs action separation: genuinely distinct fields (verified non-identical) — exercises `observations`/`commands` roles and `ROBOT_STATE_AVAILABILITY`.
- Timestamp integrity: clean monotonic float32 clock — baseline PASS expectations; per-episode reset handling.
- Episode boundaries: uniform 1500-frame episodes, `next.done`, contiguous indices — boundary/locator tests.
- Multi-camera metadata: three streams with independent clocks and no sync mapping — honest `camera_clock_domains` absence / NOT_ASSESSED paths.
- Effort semantics uncertainty: exercises UNKNOWN-units handling without inventing physics.
- Serialization/provenance: parquet+MP4 mixed provenance, HF revision pinning, sha256 locators.
- Partial/missing modality: only via adapter-synthesized cases (no native partial population).

## 10. Unresolved questions

1. Units and physical meaning of `observation.state` per channel (radians vs normalized; grippers appear [0,1]-ish while arm channels span ±2).
2. Whether `observation.effort` is torque, current, or motor effort; units unknown (±5,471 magnitudes).
3. Controller semantics of `action` (executed targets vs policy outputs; per-channel heterogeneity possible).
4. Whether video frame timestamps can be aligned to robot `timestamp` at all (no published mapping; video PTS clocks diverge dataset-wide).
5. Exact episode→video-file assignment rule (file-000/file-001 split not documented in metadata).
6. Whether `timestamp` is sensor clock or host clock — undocumented.

## 11. Decision

**CONDITIONAL GO** — suitable for Milestone 3E.2 adapter development.

Verified facts: complete 85×1500 frame population in a single 9 MB parquet; clean monotonic per-episode timestamps; distinct observation/action/effort fields; three-camera video metadata; contract v1.3.0 accommodates all of it without engine changes.

Conditions/limitations: field units and effort/action semantics are undocumented and must be carried as UNKNOWN in descriptors; camera clocks are independent with no sync mapping (camera timestamp diagnostics will be NOT_ASSESSED unless video is decoded later); video population (~1.73 GB) intentionally not downloaded; sequence-compatibility and plateau-corroboration policies must be defined fresh for ALOHA, not inherited from DROID.
