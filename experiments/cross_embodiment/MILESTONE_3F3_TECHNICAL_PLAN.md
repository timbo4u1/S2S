# Milestone 3F.3 — Technical Plan

**Status:** PLAN ONLY — no implementation authorized.
**Scope:** 3F.3A (MM-Fit w19 human multimodal utility experiments) and 3F.3B (human/DROID/ALOHA task-representation readiness).
**Governing constraint:** a successful 3F.3A result does **not** establish human-to-robot transfer. 3F.3A and 3F.3B are separate objectives with separate gates.

This document is the sole deliverable of the planning task. It changes no code, tests, schemas, adapters, or generated assessment outputs.

---

## 1. Stage boundaries

| Stage | Question answered | Permitted claims | Forbidden claims |
|---|---|---|---|
| **3F.3A** | Do the bounded MM-Fit w19 modality combinations provide measurable utility for set-level activity understanding and frame-index-conditioned cross-modal correspondence under the verified uncertainty bounds? | Descriptive and grouped-split experimental results on w19 only | Participant generalization, sample-exact synchronization, learned clock sync, universal multimodal readiness, robot-training improvement |
| **3F.3B** | Which fields of a candidate embodiment-independent task representation are actually available, verified, and semantically compatible across human (MM-Fit w19), DROID, and ALOHA evidence? | A reviewed semantic mapping table with per-field compatibility decisions | A common representation implementation before field definitions are reviewed; equating human joint angles with robot joint angles; invented fields or unit conversions |

3F.3A feeds 3F.3B only as *evidence about modality utility on one human session*. It does not feed any robot-policy claim.

---

## 2. Evidence inventory

### 2.1 Repository state (audited)

- `main` HEAD contains the merged 3F.2B work (merge commit `60f4834033a2d31ce10b71df75b4112003ad989b`, PR #34). The working branch `feat/cross-embodiment-mmfit-3f2b` is at `07bf577fa`, equal to the merged head.
- **Merged into `main`:** `milestone_3f2b/` adapter + runner + 7 generated w19 outputs + manifest + report; `milestone_3f2a/` verification artifacts incl. `training_readiness_matrix.json`, `label_audit.json`, PTS export; `quality_schema.py`, `human_adapter.py`; tests `test_mmfit_adapter.py`, `test_cross_embodiment_schema.py`, `test_cross_embodiment_human_adapter.py`; 3F.1/3F.2A/3F.2B reports.
- **Local-only, untracked, NOT part of `main`:** `milestone_3b/`, `milestone_3c/`, `milestone_3d/`, `milestone_3e1/`, `milestone_3e2/`, `milestone_3e3/` trees and their tests (`test_robot_data_testbench.py`, `test_robot_assessment.py`, `test_robot_generic_interface.py`, `test_robot_aloha_adapter.py`, `test_cross_dataset_robot.py` — 115 tests). These are inspected read-only for 3F.3B planning and must not be staged, committed, or assumed merged.

### 2.2 MM-Fit w19 (3F.3A primary source)

External data root: `~/S2S_data/mmfit_3f2/` (configurable via `S2S_MMFIT_DATA_ROOT`; never committed).

| Artifact | Path | SHA-256 |
|---|---|---|
| sw_l accelerometer | `mm-fit/w19/w19_sw_l_acc.npy` | `203f557cfe2fa07b3a8fff101f1c535c0e274525d3d45d4217153d2fd1c8762b` |
| sw_l gyroscope | `mm-fit/w19/w19_sw_l_gyr.npy` | `2f2ee05696fe197cc76909335cb8b640d7fd6af55a9bc875538fe38f422139fa` |
| sw_l derived HR | `mm-fit/w19/w19_sw_l_hr.npy` | `5e236b0b6f989f9e352bcc76ea2ed93214780faa6b536591d89829213eab73b4` |
| sw_r accelerometer | `mm-fit/w19/w19_sw_r_acc.npy` | `a85847b33156af55640e0f95c1361df494fd3b92042edb000932db97c9c7523a` |
| sw_r gyroscope | `mm-fit/w19/w19_sw_r_gyr.npy` | `a8f858e13e8d71b20c7f2b00a3434c0a99c386529eda8583537d0b91722f5647` |
| sp_r accelerometer | `mm-fit/w19/w19_sp_r_acc.npy` | `a825145d3774e533b716c889fdafef2c2da3b2af19a02768ec093ff23a41c93b` |
| sp_r gyroscope | `mm-fit/w19/w19_sp_r_gyr.npy` | `dbd7fad75b4fcdc04bb8a4e2adde4f9de4adecc2bf528ccea6c7f79cfd4beb02` |
| sp_r magnetometer | `mm-fit/w19/w19_sp_r_mag.npy` | `04e02556b19128340c837db1c793463e06fbc146c81480e1f75c001d932161a2` |
| eb_l accelerometer | `mm-fit/w19/w19_eb_l_acc.npy` | `19e3a32cb2ab5d582e4b479eafb4bd1fd2445b9cad03fc94026ba4b377d78df3` |
| eb_l gyroscope | `mm-fit/w19/w19_eb_l_gyr.npy` | `90bb65fe465c3d3c8cb292a55f85e44b37ee4943bd2754f553adb09f8b7bf1ee` |
| Set-level labels | `mm-fit/w19/w19_labels.csv` | `b3e4467df3aaaa2349a0fdfc6bad8fb86e09858bbf3af3fa0bdeb5001ae60887` |
| RGB video | `video/w19_rgb.mp4` | `8f387910a830757ce91df0301ed4d8b607c589d355ba3158917185823635fd36` |
| Canonical PTS export (committed) | `milestone_3f2a/verification/w19_rgb_frame_timestamps.csv` | `1b76b8926ce59a3882132fbfa37fee9f246ced45b7ed7885f2fc553d8d934c0d` |

Verified properties (3F.2A/3F.2B, unchanged):

- **Wearable streams:** 10 NPY = 4 accelerometer + 4 gyroscope + 1 magnetometer + 1 derived-HR. Per-device streams (`sw_l`, `sw_r`, `sp_r`, `eb_l`) remain distinct; no cross-device merging.
- **Wearable clock:** shared epoch-ms representation; wearable↔wearable epoch-ms alignment verified. Per-sample timestamp quality **DEGRADED** on high-rate streams (mixed quantization/held-batch duplication); HR comparatively clean; no negative reversals.
- **Video:** one session, h264 1280×720 @ 30 fps, **52,561 frames**, relative PTS only — **no absolute video clock**.
- **Association:** wearable `Frame` column ↔ camera frame index, **±1 frame (~33 ms) boundary uncertainty**; zero/one-based indexing unresolved. This is a *frame-index-conditioned* association, not proof of sample-exact synchronization.
- **Units:** UNKNOWN for inertial/mag streams. **Depth:** RAW_UNAVAILABLE. **Pose 2D/3D:** PARTIAL. **HR:** derived BPM, **not raw PPG**.
- **Labels:** set-level only (not frame-level, not repetition-level). 26 sets / 258 reps / 9 activities, frames 1014–52560, non-overlapping, sorted.
- **Assessment state:** 56 checks = 22 PASS / 10 WARNING / 24 NOT_ASSESSED; adapter `3f.2b.2`; PhysicsEngine laws NOT_ASSESSED; sample-exact synchronization NOT_ASSESSED.

### 2.3 DROID (3F.3B source, local-only)

- Local pilot: `/Users/timbo/droid_raw_pilot/episode_*/trajectory.h5` plus per-session `metadata_*.json`.
- Prior audit: 79 readable episodes, 61 success / 18 failure, 32 distinct `current_task` strings.
- `trajectory.h5` per-episode fields (verified by direct HDF5 inspection):
  - `action/`: `cartesian_position` (6), `cartesian_velocity` (6), `gripper_position`, `gripper_velocity`, `joint_position` (7), `joint_velocity` (7), `robot_state/*` (state snapshot incl. `joint_positions`, `joint_velocities`, `cartesian_position`, `gripper_position`, `motor_torques_measured`, `joint_torques_computed`, `prev_joint_torques_computed[_safened]`, `prev_command_successful`, `prev_controller_latency_ms`), `target_cartesian_position` (6), `target_gripper_position`.
  - `observation/robot_state/`: same state families as above.
  - `observation/controller_info/`: `controller_on`, `movement_enabled`, `success`, `failure` (per-step booleans).
  - `observation/camera_extrinsics/`: per-camera 6-dof extrinsics incl. `*_gripper_offset` variants; `observation/camera_type/` per-camera int64.
  - `observation/timestamp/`: **four timestamp domains** — `cameras/<id>_{estimated_capture,frame_received,read_start,read_end}` (epoch-ms int64 ~1.686e12), `control/{control_start,policy_start,sleep_start,step_start,step_end}`, `robot_state/{read_start,read_end,robot_timestamp_nanos,robot_timestamp_seconds}`, `skip_action`.
- Metadata JSON per session: `uuid`, `lab`, `user`, `user_id`, `date`, `building`, `scene_id`, `success` (episode-level), `current_task` (task string), `trajectory_length`, camera serials, camera extrinsics, MP4/SVO recording paths.
- **Absent:** object-identity fields, contact sensors, explicit task-phase labels, per-repetition annotations.

### 2.4 ALOHA (3F.3B source, local-only)

- Dataset: `lerobot/aloha_mobile_cabinet`, revision `7a752b39f7e69de7e38aee485a6bab07528a061a` (3E.1 manifest).
- Local copy: `experiments/cross_embodiment/milestone_3e1/downloads/` (untracked; contains `data/chunk-000/file-000.parquet` sha256 `a3409d32…c57a`, `meta/episodes/...` sha256 `e83d58c9…f852`, `meta/info.json` sha256 `871e09f1…83f3`).
- Verified fields (direct parquet inspection):
  - `observation.state` (14-dim float32), `observation.effort` (14-dim float32), `action` (14-dim float32) — **units UNKNOWN**, action controller semantics UNKNOWN.
  - `timestamp` (float32 seconds, **resets per episode**), `frame_index`, `episode_index`, `index`, `task_index`, `next.done`.
  - Episode metadata: `tasks` (single task string: *"Open the top cabinet, store the pot inside it then close the cabinet."*), per-episode video `from_timestamp`/`to_timestamp` and chunk/file indices for 3 camera streams.
  - 3 camera streams declared (av1 640×480); only `cam_left_wrist` MP4 present locally; **no verified episode-mapped camera payload → camera modalities RAW_UNAVAILABLE at episode level**; video clock independent, no robot↔video sync mapping.
- Motor channel order documented (waist→gripper, L/R) in 3E.2 adapter.
- **Absent:** explicit success/failure label (`next.done` is a termination flag only), object fields, contact events, task-phase labels, verified state/action units.

### 2.5 Generic evidence contract

`milestone_3d/GENERIC_EVIDENCE_CONTRACT.md` v1.3.0 governs 3F.3B field semantics: `field_descriptors` carry units/semantics/source per field; `timestamp_domains`/`clock_roles`; `modality_availability`; `sequence_compatibility` policy; acquisition-state consistency rules. 3F.3B mapping decisions must be expressed in contract terms.

---

## 3. Readiness matrix reconciliation (Task 2 — DONE)

`milestone_3f2a/verification/training_readiness_matrix.json` has been corrected (uncommitted working-tree change) to state: 4 acc + 4 gyr + 1 mag + 1 derived-HR = 10 wearable NPY streams; 26 sets / 258 reps / 9 activities; epoch-ms wearable clock with DEGRADED per-sample timestamp quality; relative video PTS with no absolute clock; ±1-frame association uncertainty; sample-exact synchronization NOT_ASSESSED. Generated 3F.2B outputs are untouched. This correction must be reviewed and committed separately from any 3F.3 code.

---

## 4. 3F.3A — Human multimodal utility experiments (MM-Fit w19 only)

### 4.1 Label support audit (gate for all classification work)

Per-activity label-set counts from `w19_labels.csv` (verified directly):

| Activity | Sets | Reps | Frames (approx.) |
|---|---:|---:|---:|
| bicep_curls | 4 | 40 | ~6,9xx |
| dumbbell_rows | 3 | 30 | ~5,2xx |
| dumbbell_shoulder_press | 3 | 30 | ~7,4xx |
| lunges | 3 | 30 | ~7,4xx |
| pushups | 3 | 21 | ~7,4xx |
| situps | 3 | 30 | ~8,1xx |
| squats | 3 | 30 | ~3,9xx |
| tricep_extensions | 3 | 32 | ~6,7xx |
| **lateral_shoulder_raises** | **1** | **9** | **427** |
| **Total** | **26** | **258** | |

**Verified counts (re-checked against `w19_labels.csv`, which has no header row — 26 data rows):** 26 acquired label sets total; **25 classification-eligible sets** after excluding the single-set activity `lateral_shoulder_raises` (its 1 set / 9 reps / 427 frames is retained for descriptive reporting and E2 use only, never classification). Retained classification activities = **8**, with set counts: bicep_curls 4; dumbbell_rows, dumbbell_shoulder_press, lunges, pushups, situps, squats, tricep_extensions 3 each (4 + 7×3 = 25).

Consequences:

1. **Every window from one label set stays entirely in one split.** Sets are the atomic groups; adjacent windows within a set may not cross the train/test boundary.
2. **`lateral_shoulder_raises` has exactly one independent group and is excluded from classification entirely.** Its single set is **not placed in any classification fold** — it cannot appear in both train and test, so no fold assignment can give it class-level coverage. It is retained for descriptive reporting and E2 retrieval only, with an explicit NOT_ASSESSED class-level verdict.
3. **The 25 classification-eligible sets support deterministic stratified 3-fold CV.** Each retained activity has ≥3 sets, so its sets can be dealt one-per-fold (bicep_curls: 2/1/1) such that every fold holds out ≥1 set of every retained activity while train retains ≥2 sets per activity. Verified feasible — exact allocation in §4.3 and Appendix B.
4. **Feasibility gate:** if the frozen folds yield degenerate per-class support or metrics are dominated by single-set variance, results are restricted to **descriptive/feasibility reporting** — no comparative modality-superiority claims. The decision rule is fixed *before* running experiments (see §4.3.5).
5. **Participant-level evaluation is NOT_FEASIBLE on the acquired data.** Verified from existing evidence only: the MM-Fit dataset has 10 participants, but the w19↔participant mapping is undocumented (`verify_mmfit_w19.py`, `stream_inventory.csv`, `label_audit.json`, `mmfit_adapter.py` all record `participant_id: UNKNOWN`); only **one session (w19)** was acquired. There is exactly one participant-equivalent group, so leave-one-participant-out (LOSO-participant) evaluation cannot be constructed — no second participant exists to hold out. Set-blocked evaluation is **not** a substitute for participant-independent evaluation and must never be labeled as such. **All 3F.3A results are within-participant, within-session, and are explicitly exploratory** with no generalization claim of any kind.
6. Window-level inheritance of set labels is **weak supervision**: every window inside a set inherits the set's activity label, including rests/adjustments within the frame range. This bias is documented, not corrected (no finer labels exist).

### 4.2 Modality configurations

All configurations share: w19 only; identical eligible held-out groups across configs; identical seeds; identical evaluation code path; missing-modality behavior defined per config; outputs deterministic given `S2S_MMFIT_DATA_ROOT`.

**Feature-leakage prohibition (applies to every config A–E and to E2):** the following values are **unavailable as inputs to any learned or classical content-model feature** — they may be used only for grouping, split construction, target generation, scoring, and separately reported temporal baselines/priors:

- `Frame` and any transformation or encoding of it (including its per-sample values, deltas, or binned forms).
- Video frame index and target offset.
- Sample ordinal and within-set position.
- Label-set `start_frame`/`end_frame` metadata.
- Timestamp or acquisition metadata used to reconstruct the frame mapping.

Content-model inputs are restricted to declared modality features only: sensor-derived features for IMU (acc/gyr/mag), RGB-derived features for video, and explicitly identified derived-HR features for config E (always tagged "derived BPM, not raw PPG"). Any feature pipeline that cannot demonstrate exclusion of the above list is disqualified for utility claims.

| | **A — IMU only** | **B — RGB video only** | **C — IMU + video** | **D — C + sparse mag** | **E — IMU + derived HR** |
|---|---|---|---|---|---|
| Required sources | 8 acc/gyr NPY (4 devices × acc+gyr) | `w19_rgb.mp4` + PTS export | All of A + B | All of C + `w19_sp_r_mag.npy` | All of A + `w19_sw_l_hr.npy` |
| Missing-modality behavior | N/A (single modality) | N/A | If video undecodable → config C marked NOT_ASSESSED, fall back to reporting A and B separately; never silently drop frames | Mag covers one device at one location only; treated as an additional per-device channel, not fused spatially | HR is derived BPM at low rate; resampled to window level only, never interpolated to frame level |
| Feature extraction | Per-device, per-stream statistical + spectral summaries over windows (mean, std, RMS, jerk-proxy diffs, dominant-frequency band powers). **No cross-device feature merging.** Units UNKNOWN → features are scale-dependent; scaling sensitivity reported (§4.6), no unit-invariance claim | Per-frame or short-clip descriptors: color histogram, spatial gradients/HOG, optional frame-difference motion energy. Classical only — no neural net in first pass | Early/late fusion specified a priori: (i) concatenated classical features, (ii) per-modality scores averaged. Both reported; no post-hoc fusion search | Mag features added only for `sp_r` device windows; other devices get zero-filled channel with explicit mask flag | Window-level mean/std of derived BPM + slope; explicit "derived, not raw PPG" provenance tag carried into every output record |
| Temporal windows | Fixed-length windows (e.g., 1 s / 32-frame-equivalent) fully inside label-set frame ranges; stride < window (e.g., 50 %) **within the same set only**; edge windows truncated, never set | Same frame ranges as A, expressed in video frame indices | Windows defined in frame-index domain; wearable samples selected by frame-index association with ±1-frame tolerance band recorded per window | Same as C | Same as A |
| Per-device vs aggregate | Strictly per-device features; device identity is a feature-group key, not merged | Single camera → single stream | Per-device wearable features + video features kept as separate blocks until the declared fusion point | Per-device; mag only under `sp_r` | Per-device IMU + single HR channel |
| Splits | Identical frozen 3-fold set-grouped stratified CV (§4.3); per-fold train-only fitting | Identical folds | Identical folds | Identical folds | Identical folds |
| Metrics | Macro-F1, per-class F1/recall, balanced accuracy, confusion matrix; majority-class + classical baselines (§4.4); set-level uncertainty via set-blocked bootstrap/CV where statistically feasible | Same | Same + modality-delta vs A and B on **comparable subsets** (§4.3.4) | Same | Same; every record carries explicit "derived BPM, not raw PPG" provenance |
| Known uncertainty / limitations | UNKNOWN units; DEGRADED per-sample timestamps (mitigated by window-level aggregation, not eliminated); weak supervision; single session; participant unmapped | Relative PTS only; no absolute clock; ±1-frame association; single viewpoint; weak supervision | Association uncertainty ±1 frame (~33 ms) propagates into every fused window; no sample-exact sync claim | Mag sparsity (1 device) limits D's advantage claim to "does sparse mag help at all" | Derived HR lag/ smoothing unknown; cannot support cardiac-response timing claims |

**Hash pinning:** every experiment manifest records the SHA-256 values in §2.2. Any file whose hash differs aborts the run (fail-closed), matching the 3F.2B loader contract.

### 4.3 Split and leakage protocol (frozen before any model run)

**Participant-level feasibility (verified, see §4.1.5):** participant-independent evaluation is **NOT_FEASIBLE** — one acquired session, undocumented participant mapping. All splits below are **set-blocked within-participant** splits and all results are exploratory.

**Population arithmetic (explicit):** 26 acquired label sets = 25 classification-eligible sets (8 retained activities) + 1 excluded set (`lateral_shoulder_raises`, descriptive/E2 only). The classification split operates on the 25 eligible sets only; the excluded set is never a fold member.

1. **Grouping unit:** the label set. Every window derived from a set inherits that set's group ID; all windows of a set are confined to exactly one fold. Adjacent windows may never cross a fold boundary.
2. **Frozen deterministic 3-fold stratified CV** over the 25 eligible sets:
   - **Algorithm (fixed, deterministic, no seed needed):** within each retained activity, sort its sets by `start_frame` ascending; deal them round-robin to folds F0, F1, F2 in that order. For 3-set activities this yields exactly one held-out set per fold; for bicep_curls (4 sets) it yields 2/1/1.
   - **Result (verified against `w19_labels.csv`):** F0 holds out 9 sets, F1 holds out 8, F2 holds out 8 (25 total). Every retained activity has ≥1 held-out set in **every** fold and ≥2 sets remaining in that fold's train partition. Exact set IDs per fold are frozen in Appendix B and must be persisted verbatim in the experiment manifest before any model run.
   - **No validation partition is manufactured.** A train/val/test three-way split at set level would leave ~1 set per class for training in the inner split — infeasible without silently relaxing class coverage. Instead: each fold's held-out sets are the test partition; the other two folds' sets are train. Normalization, feature selection, and the pre-registered model are fit on that fold's train data only. Model family and hyperparameters are fixed in the spec — **no tuning, no search, no post-hoc changes**.
   - **Metric aggregation:** per-fold metrics on held-out sets are computed first, then macro-averaged across the 3 folds; per-fold and per-set results are both persisted (no pooled-only numbers).
3. **Identical folds across A–E:** the same frozen fold assignment and window indices feed every config. Where modality availability differs (config D's mag covers only `sp_r`; config E's HR is a single low-rate channel), the affected groups/windows are **documented explicitly**, and direct modality-vs-modality comparisons are computed on the **comparable subset** — the intersection of windows usable by both configs being compared. Comparisons are never made on silently different denominators.
4. **Per-fold fitting discipline:** within each fold, all normalization statistics, feature selection, and classifier fitting use **that fold's train sets only**. The held-out fold's data never influences any fitted quantity.
5. **Pre-registered decision rule (feasibility vs. comparative):**
   - Per-class per-fold test support is computed and published (each retained class has exactly 1 held-out set per fold under this scheme; bicep_curls has 2 in F0). If any retained class ends up with zero test sets in any fold, or if fold-level metric variance is dominated by single-set outliers (pre-defined: top-2 sets contribute >50 % of variance), downgrade all comparative modality claims to descriptive.
   - This rule is fixed in the experiment spec **before** any model run.
6. **Leakage controls:**
   - Train-only normalization/feature selection/model fitting (per fold, per above).
   - One pre-registered classical model family (regularized logistic regression / gradient-boosted trees on the declared feature set) with fixed hyperparameters — no search.
   - E2 retrieval uses only same-set candidate pools for held-out sets (§4.5); no held-out-set examples enter training or feature selection.
   - Memorization control: shuffle-label negative control must collapse metrics to chance; reported alongside real results.
   - **No post-hoc split modification:** folds are frozen; if a result looks bad, the fold assignment is not re-drawn. No silent relaxation of class coverage under any circumstance.
7. **Classes absent from a fold:** cannot occur for retained classes under the enforced allocation (verified §4.3.2); `lateral_shoulder_raises` is `NOT_ASSESSED` for classification everywhere and is never silently dropped from reports — it appears in descriptive tables explicitly labeled as such.

### 4.4 Baselines (mandatory, run first)

1. **Majority-class baseline** computed on each fold's train partition (predict the modal training class) — the floor every config must beat to claim utility; evaluated on that fold's held-out sets.
2. **Classical single-modality baselines** per config: per-device IMU summary features + linear/GBM classifier; video-only color/gradient descriptors + linear classifier. Same frozen folds, same metrics, same comparable-subset rule as the main configs.
3. **Set-level uncertainty estimation:** report fold-to-fold spread (3 folds) and, where statistically feasible, bootstrap-over-sets confidence intervals (resample sets, not windows) — never window-level bootstrap, which would leak within-set correlation.
4. Only if a classical baseline shows non-trivial skill **and** §4.3.5 feasibility gate passes may a small temporal model (e.g., 1-D CNN or GRU on IMU windows) be proposed as a *separate, later* experiment — not in 3F.3 scope.

### 4.5 E2 — Cross-modal correspondence experiment

**Terminology (mandatory):** *"frame-index-conditioned cross-modal correspondence under bounded association uncertainty."* E2 tests **retrieval of index-associated frames under the documented ±1-frame association uncertainty** — whether wearable-window content corroborates the frame-index pairing within the declared bound. It does **not** establish independent physical synchronization or sample-exact multimodal alignment; results must never be described as learned clock synchronization.

**Evaluation unit:** each held-out (test-fold) label set is evaluated independently; metrics are macro-averaged across held-out sets, never pooled-only. No held-out-set example enters model training or feature selection — all feature extractors and normalization are fit on the fold's train sets only.

**Query definition:** eligible IMU windows from the held-out set — windows fully inside the set's frame range with valid anchor resolution (rules below), non-overlapping or stride-capped (stride ≥ window length), with the exact query list persisted. All exclusions are **counted and reported by reason** — difficult cases are never silently discarded.

**Positive anchor rule (deterministic):** each wearable NPY row carries a `Frame` column (col 0) — the camera frame counter shared across streams (verified range 898–52561, monotonic nondecreasing, 0 reversals in `frame_correspondence.csv`). For a window of N samples in file order, the **positive anchor is the `Frame` value of the center sample** (row index `floor((N−1)/2)` — lower median for even N). This is supported directly by the data structure: every sample has its own `Frame`. The anchor is then mapped to a video frame index under each indexing convention (0-based identity `idx = Frame`; 1-based `idx = Frame − 1`) — both evaluated, **worse case headline**. The positive candidate set = gallery frames within ±1 of the mapped anchor (clipped to gallery).

**Anchor data-quality rules (each violation → exclusion counted by reason):**
- `Frame` NaN/missing at the center sample → exclude (`missing_frame_index`).
- Duplicate `Frame` values within the window → **allowed and expected** (high-rate streams hold many samples per frame; verified: e.g., sw_l_acc has 177,577 samples over 51,664 unique frames) — recorded as `frame_dup_count`, not an error.
- Non-monotonic `Frame` within the window → exclude (`non_monotonic_frame_index`); none observed in acquisition, but the check is mandatory.
- Window spans multiple `Frame` values → **normal**; the span (max−min `Frame`) is recorded per query for stratified analysis.
- Mapped positive outside the eligible gallery → exclude (`positive_outside_gallery`), counted.

**Candidate gallery:** all eligible video frame indices within the held-out set's `[start_frame, end_frame]` range — **the positive candidate set remains in the gallery** (within-set temporal retrieval, not cross-set identification). Gallery size G = |set frame range| minus non-positive frames within ±2 of set boundaries (boundary frames are excluded as candidates **unless** they belong to some query's positive set). The exact pool and G are recorded per set.

**Baselines and controls (all use the identical candidate pool per query):**

1. **Random/uniform baseline:** content-independent ranking. Chance Recall@k is computed from the **actual** per-query gallery size G and accepted-positive count P (|positive candidate set|, typically 2–3 under the ±1 rule): `P(top-k contains a positive) = 1 − C(G−P, k)/C(G, k)`, also verified empirically with fixed-seed random rankings. Chance offset distribution ~uniform over gallery.
2. **Shuffle baseline:** query→positive pairings within the held-out set randomly permuted (fixed seed), content features unchanged — must collapse to the random baseline.
3. **Set-boundary-conditioned temporal prior — TARGET-INFORMED DIAGNOSTIC, not an independent baseline.** Two variants are defined and must not be conflated:
   - *Oracle variant:* `f_nominal` = the query's own `Frame` value (either indexing convention). Since `Frame` **is** the target-defining field of the positive match, this is an oracle association diagnostic — it measures the indexing convention itself and can never support a learned- or content-utility claim.
   - *Prior variant (reported, with disclosed dependency):* `f_nominal` = frame index predicted from the query window's ordinal position within the held-out set's sample sequence via a linear position→frame-index transform whose parameters are estimated **exclusively on the fold's train sets**. **Inference-time inputs:** (a) the query's ordinal position among the set's wearable samples (sample order only — no `Frame` value, no timestamp), (b) the label set's `start_frame`/`end_frame` boundary fields. **Provenance disclosure:** the boundary fields are annotation metadata expressed in the *same camera frame-index domain* as the target — they are independently recorded (not computed from per-sample `Frame` values), but they share the target's index space, so this prior is **target-domain-informed**: it does not use the query's `Frame` or any held-out target value, yet it is not fully independent of temporal metadata. It is therefore classified as a **set-boundary-conditioned temporal prior / target-informed diagnostic**, not an independent baseline. Because wearable sampling is dense and roughly uniform in time, it is expected to be strong — a near-saturated prior is reported as a **limitation on E2's ability to measure content contribution** (ceiling-limited evaluation), not as a benchmark to beat. Content-vs-prior outcomes are classified per the four-outcome protocol below; beating random/shuffle alone yields at most *above-chance retrieval*, never incremental content contribution.
4. **Content-based method:** classical cross-modal descriptors (wearable: motion-energy/jerk summaries; video: gradient/color/motion descriptors) with similarity ranking — no learned cross-modal embedding in 3F.3.

**Scoring (per query, identical for every method):**
- Gallery size G and accepted-positive set (±1 tolerance around mapped anchor) recorded.
- Raw index-offset error = |top-1 retrieved index − mapped anchor index| in frames.
- Tolerance-adjusted success = raw offset ≤ 1 frame.
- Recall@1/@5/@10 = fraction of queries whose top-k contains ≥1 accepted positive.
- Median and p95 of raw offset error across queries, reported per set then macro-averaged; tolerance-adjusted (`max(0, raw−1)`) variant also reported.

**Negative controls (explicit):**

- *Temporal-shift control:* for each Δ ∈ {±2, ±5, ±10, ±30} frames, the declared positive anchor is shifted to `anchor + Δ` (queries whose shifted positive leaves the gallery are excluded **for that Δ only**, counted). Metrics recomputed against the shifted target; performance must degrade as |Δ| grows beyond the ±1-frame bound. Flat performance indicates set-level statistics or index-position keying rather than fine correspondence.
- *Repetitive-movement control:* metrics stratified by position-in-set tercile (early/mid/late) — repetitive activities make neighboring frames similar; local-smoothness exploitation must show degraded offset error.
- *Boundary control:* queries anchored in the outer 10 % of set frames reported separately.
- *Indexing-convention control:* 0-based vs 1-based `Frame`→video-index mapping evaluated separately; worse case headline.

**Overlap prevention:** query windows do not overlap beyond the capped stride; the gallery contains only the held-out set's own frames; held-out sets never appear in the fold's train data used for fitting or for estimating the temporal-prior transform.

**Leakage/memorization controls:** identical candidate pool for all baselines, controls, and the content method; train-only fitting; shuffle control must match random baseline; per-set results persisted so no pooled metric hides a failed set.

**Interpretation and acceptance language (mandatory — four distinct outcomes):**

1. **No above-chance retrieval** — the content method does not beat the random and shuffle baselines on the primary metric within the ±1-frame bound.
2. **Above-chance retrieval only** — the content method beats random and shuffle but does **not** beat the set-boundary-conditioned temporal prior on the same queries and gallery. Incremental content contribution is **not** demonstrated.
3. **Incremental content contribution** — the content method **exceeds the temporal prior** on the same query set and candidate gallery, under the comparison protocol below.
4. **Ceiling-limited / inconclusive** — the temporal prior is near-saturated, preventing a meaningful test of incremental content contribution; reported as a limitation on E2's measurement ability, not as failure or success of content utility.

A prior that is merely *not* near-saturated does **not** by itself count as evidence of content utility — only outcome 3 qualifies, and only via the paired comparison below.

**Content-vs-prior comparison protocol (pre-registered):**
- **One primary metric** is fixed in the spec for the content-vs-prior comparison (default: per-query tolerance-adjusted hit indicator at k=1, i.e., top-1 within ±1 of the declared positive; macro-averaged per set then across sets).
- Both methods are evaluated on **identical queries and identical candidate galleries** — same pool, same positives, same indexing convention (worse-case reported).
- Comparison uses **paired per-query results** (content hit − prior hit per query), aggregated and resampled **at the set level** — windows are never treated as independent bootstrap units (they share set-level correlation).
- Report the **paired effect size** (e.g., mean per-query difference macro-averaged over sets) and **set-level uncertainty** (set-level bootstrap CI over the 3-fold held-out sets).
- The prior's numerical performance **against chance** is always reported alongside (prior Recall@1 vs. the analytic chance value from actual G,P).
- A slightly higher content point estimate is **not** sufficient: if set-level uncertainty does not support a positive incremental effect, the result is classified as **inconclusive** (outcome 4) or **no demonstrated incremental contribution** (outcome 2), as appropriate.
- The oracle `Frame`-valued variant remains a diagnostic only and is never used in this comparison.
- E2 never demonstrates independent physical synchronization, sample-exact alignment, a verified common clock, or general multimodal correspondence beyond this acquisition.

### 4.6 Robustness experiments

1. **Timestamp duplication sensitivity:** re-run config A features on (a) raw timestamps, (b) deduplicated timestamps, (c) jittered timestamps (±1 ms). Report metric deltas; DEGRADED quality means deltas are expected — report sensitivity, not correctness.
2. **Frame-index ±1 jitter:** re-run config C/E2 with associations shifted by −1, 0, +1 frame; report metric spread. A result that only holds at exactly 0 is reported as such.
3. **Missing-modality masking:** for C/D/E, randomly mask (a) entire modality, (b) random 10 %/30 % of windows per modality, (c) one device entirely. Report graceful-degradation curves vs. config A floor.
4. **Scaling sensitivity:** apply per-stream affine scalings (×0.5, ×2, sign-flip where physically meaningless-but-mathematically-allowed) to UNKNOWN-unit signals. Report sensitivity magnitudes. **Explicitly forbidden:** labeling results "unit-invariant" or claiming physical correctness; no calibration or unit invention.

### 4.7 3F.3A acceptance criteria

- Reproducible from `reproducibility_manifest.json` + `S2S_MMFIT_DATA_ROOT`; hash-pinned inputs; deterministic seeds; no wall-clock fields in canonical outputs.
- Frozen deterministic 3-fold set-grouped stratified CV: exact set IDs and fold assignments (Appendix B) persisted in the manifest before any model run; per-fold activity/set counts published; no post-hoc split changes; no manufactured validation partition.
- Grouped folds only; per-class support table published per fold; absent-class handling explicit (`NOT_ASSESSED`, never silently dropped); `lateral_shoulder_raises` excluded from classification, retained for descriptive/E2 reporting; leakage controls demonstrated (shuffle control ≈ chance).
- All normalization, feature selection, and model fitting use each fold's train sets only; pre-registered model family/parameters, no tuning; held-out fold metrics computed per fold then macro-averaged.
- Every modality comparison uses identical group assignments and reports comparable-subset denominators where modality availability differs.
- Per-class metrics (F1, recall) + confusion matrix reported; majority-class and classical baselines reported first; set-level uncertainty reported where feasible.
- Modality-specific limitations restated in every result record (units UNKNOWN, ±1-frame association, derived HR — never raw PPG, single session, weak supervision, undocumented participant).
- All results labeled **exploratory, within-participant**; participant-independent evaluation marked NOT_FEASIBLE.
- E2 results classified into the four mandatory outcomes (no above-chance / above-chance only / incremental contribution / ceiling-limited-inconclusive) using the pre-registered paired set-level comparison; temporal prior labeled target-informed diagnostic; oracle variant diagnostic-only; no sync/alignment/common-clock claims.
- No universal human multimodal readiness claim; per-config verdict ∈ {GO, CONDITIONAL, NOT_ASSESSED, NEEDS_EVIDENCE}.
- No raw NPY/MP4/source labels committed; CI passes without the external dataset (integration tests skip cleanly).
- No PhysicsEngine, schema, 3F.2B adapter, or threshold changes.

---

## 5. 3F.3B — Human/DROID/ALOHA task-representation readiness

### 5.1 Candidate embodiment-independent representation (proposal only — NOT implemented)

Fields proposed for the common task representation, deliberately separate from embodiment-specific controls/action decoders:

1. `task_identity` — categorical/natural-language task label.
2. `task_phase` — position within task (requires phase annotations or verified derivation).
3. `object_identity` — which objects participate.
4. `object_state` — discrete/continuous object configuration.
5. `object_relative_trajectory` — end-effector/tool trajectory expressed relative to object frame.
6. `contact_events` — make/break contact intervals.
7. `temporal_ordering` — within-episode ordering and duration structure.
8. `outcome` — success/failure/termination.
9. `provenance` — per-field source, hash, adapter version, contract version.
10. `uncertainty` — per-field confidence/missing-data state.

**Explicit non-goal:** human joint angles ≠ robot joint angles. Any shared field must be defined at a semantic level (e.g., "gripper aperture", "end-effector displacement") with per-embodiment adapters, never raw joint-space equality.

### 5.2 Semantic mapping table (planning deliverable; implementation gated on review)

| Common field | Human (MM-Fit w19) | DROID (local pilot) | ALOHA (lerobot cabinet) | Compatibility decision |
|---|---|---|---|---|
| `task_identity` | Set-level activity label, 9 classes (weak supervision) | `metadata_*.json: current_task`, 32 distinct strings; episode-level | `task_index` → `tasks.parquet`, **single task only** | **PARTIAL** — all three have *some* task label, but granularity/coverage differ wildly; shared field = normalized task string/id, semantics differ (activity vs. instruction vs. single task). Compatible as categorical-with-provenance, not as aligned label space. |
| `task_phase` | None — set-level labels only; rep boundaries unlabeled | None explicit; derivable only via gripper/contact heuristics (unverified) | None explicit; `next.done` marks termination only | **NOT_ASSESSED** for all three — no verified phase source anywhere. |
| `object_identity` | None (no object annotations; video could in principle support detection but unverified) | None — `scene_id` is a scene, not object identity | None — task string names objects narratively ("pot", "cabinet") but no per-frame object fields | **UNAVAILABLE/NOT_ASSESSED** across all three. |
| `object_state` | None | None | None | **NOT_ASSESSED** across all three. |
| `object_relative_trajectory` | Video-only 2D pose possible but pose_2d/3D PARTIAL → not verified | `camera_extrinsics` + gripper pose (`cartesian_position`, `target_cartesian_position`) give end-effector trajectory; **object frame absent** → end-effector trajectory YES, object-relative NO | `observation.state` 14-dim joint-space; forward kinematics/unit semantics UNKNOWN → cannot verify end-effector or object-relative trajectory | **PARTIAL→NOT_ASSESSED**: end-effector trajectory COMPATIBLE for DROID only; object-relative form NOT_ASSESSED everywhere (no object frame in any source). |
| `contact_events` | None | No contact sensor; `gripper_position` closure + `prev_command_successful` are proxies, semantics unverified | `observation.effort` (motor effort/torque proxy) may correlate with interaction; semantics UNKNOWN | **NOT_ASSESSED** everywhere; effort/gripper proxies may be studied as *embodiment-specific* signals, not shared contact truth. |
| `temporal_ordering` | Frame index domain shared by labels, wearable `Frame`, video frames | Multiple timestamp domains (camera/control/robot_state epoch-ms + robot ns clock) — ordering within domain verified, cross-domain NOT_ASSESSED | `frame_index` + per-episode-reset float `timestamp`; video has independent clock | **PARTIAL** — within-episode ordering COMPATIBLE per domain; cross-modal/cross-embodiment time alignment NOT_ASSESSED everywhere. |
| `outcome` | Not annotated (set completion implied by label boundaries — weak) | `controller_info.success/failure` per-step + episode `success` in metadata | `next.done` termination flag only; no explicit success label | **PARTIAL** — DROID COMPATIBLE (explicit); ALOHA PARTIAL (termination ≠ success); human NOT_ASSESSED. |
| `provenance` | NPY hashes, labels hash, PTS export, adapter `3f.2b.2`, contract-based reports | Per-episode HDF5 + metadata JSON, 3D/3E manifests, contract v1.3.0 | Parquet sha256s, HF revision pin, 3E.1/3E.2 manifests | **COMPATIBLE** — all three have hash-pinned provenance; this is the strongest shared field. |
| `uncertainty` / missing-data | modality_availability, NOT_ASSESSED fields, DEGRADED timestamp quality | timestamp domains, UNKNOWN units, camera coverage gaps | UNKNOWN units/semantics, camera RAW_UNAVAILABLE at episode level, video clock unmapped | **COMPATIBLE** — contract v1.3.0 `modality_availability` + field-level unknown states provide a common *representation of uncertainty* even where values are missing. |

### 5.3 Representation v0 (conditional scope)

If the mapping table is approved, the **only** fields eligible for a v0 common representation are those rated COMPATIBLE or PARTIAL-with-provenance:

- `task_identity` (as provenance-tagged categorical, not aligned semantics)
- `temporal_ordering` (within-domain only)
- `outcome` (DROID-verified; others flagged)
- `provenance`
- `uncertainty` / missing-data state

Fields rated NOT_ASSESSED (`task_phase`, `object_identity`, `object_state`, `object_relative_trajectory`, `contact_events`) are **excluded from v0** and listed as evidence gaps requiring new acquisition or annotation — not invented.

**Semantic safeguards (mandatory):**

- The three sources' labels/outcomes are **not equivalent** and must never be conflated: MM-Fit set-level *activity* labels (weak supervision, no outcome), DROID *task strings* + explicit success/failure signals (instruction-level, episode outcomes), ALOHA *task indexes* (single task) + `next.done` termination flags (no success semantics). `task_identity` in v0 is a provenance-tagged categorical per source — the label spaces are deliberately **not aligned** across embodiments.
- `outcome` semantics differ per source (DROID explicit success/failure; ALOHA termination only; human unannotated) — v0 carries outcome as a per-source typed field, not a shared boolean.
- Representation v0 is a **schema/readiness artifact only**. It does **not** establish cross-embodiment learning utility, transferability, or any training benefit; that would require experiments explicitly out of 3F.3 scope.
- Object identity, object state, contact events, task phase, and cross-domain time alignment remain UNAVAILABLE/NOT_ASSESSED until source evidence supports them — no proxy fields may be promoted to shared status without review.

### 5.4 3F.3B acceptance criteria

- Explicit human/DROID/ALOHA semantic mapping table (this document's §5.2 is the draft; reviewed version becomes the deliverable).
- Field-level provenance and uncertainty for every row.
- No invented common fields, no unit conversions, no cross-embodiment joint-angle equating.
- Embodiment-specific action representations remain in embodiment-specific adapters (DROID `action/*`, ALOHA `action`, human wearable/video features).
- A compatibility decision (COMPATIBLE / PARTIAL / NOT_ASSESSED / UNAVAILABLE) for **every** proposed shared field — no blank cells.
- Explicit statement that the three sources' task labels and outcome signals are **not equivalent** and are not aligned in v0.
- Explicit statement that representation v0 does **not** establish cross-embodiment learning utility.
- Common-representation implementation does not begin until the mapping table and field definitions pass review.

---

## 6. Metrics summary

| Experiment | Primary metrics | Guardrail metrics |
|---|---|---|
| 3F.3A classification (A–E) | Macro-F1, per-class F1 + recall, balanced accuracy, confusion matrix | Majority-class + classical baselines, set-level bootstrap/CV uncertainty, per-class support, comparable-subset denominators |
| E2 correspondence | Recall@{1,5,10} (±1-frame tolerance), median + p95 offset error raw & tolerance-adjusted | Random + shuffle baselines (chance from actual G,P), oracle diagnostic + set-boundary-conditioned temporal prior (target-informed), temporal-shift/repetitive-movement/boundary/indexing-convention controls |
| Robustness | Metric deltas under each perturbation | Graceful-degradation monotonicity; no invariance claims |
| 3F.3B | Mapping-table completeness: % fields with explicit decision | NOT_ASSESSED fields enumerated as gaps; contract-version consistency |

---

## 7. Risk register

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | Set-level weak supervision dominates results (windows include rests/transitions) | High | Medium | Report per-set metrics; boundary-excluded sensitivity analysis; document as limitation in every output |
| R2 | `lateral_shoulder_raises` single set makes 9-class claims impossible | Certain | High | Exclude from classification metrics pre-registered; descriptive/E2-only use |
| R3 | Thin per-class test support (few sets/class/partition) → high variance | High | High | Pre-registered feasibility gate (§4.3.5); frozen partition + set-blocked CV; no comparative claims if gate fails |
| R3b | Post-hoc split tuning temptation after seeing results | Medium | High | Frozen deterministic partition; persisted group IDs; explicit prohibition (§4.3.2, §4.3.6) |
| R4 | ±1-frame association uncertainty flips E2 results | Medium | Medium | Both indexing conventions, worse case reported; ±1 jitter robustness; offset-error distribution (median/p95) not just Recall@k; neighboring-frame ambiguity control |
| R5 | UNKNOWN units → features are scale-dependent | Certain | Medium | Scaling-sensitivity experiment; no unit-invariance or physics claims |
| R6 | DEGRADED timestamp quality on high-rate streams | Certain | Low-Medium | Window-level aggregation; duplication-sensitivity experiment; epoch-ms wearable clock only where verified |
| R7 | Single session / undocumented participant → overfitting & false generalization | Certain | High | Participant LOSO **NOT_FEASIBLE** (§4.1.5); all results labeled exploratory/within-participant; set-blocked splits only, never called participant-independent |
| R8 | Video decode cost / privacy | Medium | Low | Bounded w19 only; derived features cached locally, never committed; hashes only in repo |
| R9 | DROID/ALOHA unmerged local work diverges or is lost | Medium | Medium | 3F.3B uses manifest-pinned revisions/paths; treat local trees as read-only inputs; decisions recorded in plan, not code |
| R10 | Scope creep toward common-representation implementation before review | Medium | High | Hard gate §5.4; v0 field whitelist; NOT_ASSESSED fields excluded |
| R11 | Depth/pose absence tempts acquisition without approval | Low | Medium | Explicit restriction: no depth/pose acquisition without separate approval; full-multimodal config F stays NEEDS_EVIDENCE |
| R12 | CI without raw data masks integration regressions | Medium | Medium | Synthetic loader tests + skip-guarded integration tests (pattern proven in 3F.2B); real-data tests run locally via `S2S_MMFIT_DATA_ROOT` |

---

## 8. Dependencies on 3B–3E robot work

| Dependency | Status | 3F.3 use |
|---|---|---|
| 3B robot data testbench | Local-only, unmerged | Testbench patterns inform 3F.3B robustness probes; no code dependency |
| 3C robot assessment | Local-only, unmerged | Assessment-check vocabulary reused conceptually for 3F.3B compatibility decisions |
| 3D generic evidence contract v1.3.0 + DROID adapter (`3d.droid.1`) | Local-only, unmerged | **Hard dependency for 3F.3B** — field_semantics/timestamp_domains/modality_availability vocabulary; DROID field inventory already inspected directly |
| 3E.1 dataset selection audit | Local-only, unmerged | ALOHA revision pin + license/provenance basis |
| 3E.2 ALOHA adapter (`3e.aloha.1`) | Local-only, unmerged | ALOHA field inventory, channel order, camera-availability semantics (episode-level RAW_UNAVAILABLE) |
| 3E.3 cross-dataset report | Local-only, unmerged | Prior human/robot comparison framing; no direct reuse |
| 3F.1/3F.2A/3F.2B (MM-Fit audit + adapter) | **Merged in `main`** | Primary 3F.3A evidence base; loaders reusable read-only |

**Rule:** 3F.3B consumes 3B–3E *evidence and contracts*, not their code. If any 3B–3E artifact is revised before 3F.3B implementation, the mapping table must be re-validated against the new revision.

---

## 9. GO / CONDITIONAL / NOT_ASSESSED gates

### 9.1 3F.3A modality configs (pre-registered, from corrected readiness matrix)

| Config | Gate | Condition |
|---|---|---|
| A — IMU only | **CONDITIONAL_GO** | Permitted for bounded utility experiments; NOT_ASSESSED for law-level physics claims (UNKNOWN units) |
| B — RGB video only | **CONDITIONAL_GO** | Single verified session only; no multi-session/population claims |
| C — IMU + video | **CONDITIONAL_GO** | Only under frame-index-conditioned association with ±1-frame uncertainty stated; sample-exact sync NOT_ASSESSED |
| D — C + sparse mag | **CONDITIONAL_GO** | Sparse (1 device) — claims limited to "does sparse mag add utility" |
| E — IMU + derived HR | **CONDITIONAL_GO** | Derived BPM only; no raw-PPG or cardiac-timing claims |
| F — full multimodal (incl. depth/pose) | **NEEDS_EVIDENCE** | Depth RAW_UNAVAILABLE, pose PARTIAL; requires separately approved acquisition + reassessment |

### 9.2 3F.3A experiment-level gates

| Gate | Verdict | Basis |
|---|---|---|
| Classification experiments (any config) | **CONDITIONAL** | Frozen 3-fold set-grouped stratified CV (§4.3) + §4.3.5 feasibility gate must pass; else descriptive-only; results exploratory/within-participant |
| Participant-independent (LOSO-participant) evaluation | **NOT_FEASIBLE** | One acquired session; w19↔participant mapping undocumented — cannot be constructed from existing evidence |
| Set-blocked within-participant evaluation (3-fold CV) | **CONDITIONAL_GO** | Feasible and frozen; must never be reported as participant-independent |
| E2 correspondence | **CONDITIONAL_GO** | Bounded design specified; results valid only as frame-index-conditioned correspondence under bounded uncertainty — never proof of sample-exact sync |
| Robustness experiments | **GO** (as sensitivity reporting) | No invariance claims permitted |
| Participant generalization / LOSO-participant | **NOT_FEASIBLE** | Single session; participant mapping undocumented — permanently gated off for w19 |
| Sample-exact synchronization | **NOT_ASSESSED** | No absolute video clock; ±1-frame bound only |
| PhysicsEngine law-level claims on w19 streams | **NOT_ASSESSED** | UNKNOWN units |

### 9.3 3F.3B field-level gates (summary of §5.2)

| Verdict | Fields |
|---|---|
| COMPATIBLE | `provenance`, `uncertainty`/missing-data; `temporal_ordering` within-domain; `outcome` (DROID-verified only) |
| PARTIAL | `task_identity` (uneven granularity); `outcome` (ALOHA termination-only, human unannotated); `object_relative_trajectory` (DROID end-effector only, no object frame) |
| NOT_ASSESSED | `task_phase`, `object_identity`, `object_state`, `contact_events` (all embodiments); cross-domain/cross-embodiment time alignment |
| UNAVAILABLE | Object-identity/state fields in all three sources |

**3F.3B overall gate: CONDITIONAL** — proceed to reviewed mapping table + representation v0 whitelist; implementation blocked until review.

---

## 10. Out of scope / restrictions compliance

- No PhysicsEngine, shared-schema, 3F.2B-adapter, or threshold changes.
- No MM-Fit population download; no depth/pose acquisition without explicit approval.
- No foundation-model training; classical baselines first.
- No staging, committing, pushing, or PR creation for this planning task.
- No robot-training-improvement claims from MM-Fit results.
- Raw research data (NPY, MP4, parquet, HDF5, source label CSVs) remains external to Git; only hashes, manifests, metrics, and docs may be committed in any future implementation.

---

## Appendix A — Evidence hash inventory

See §2.2 (MM-Fit w19) for SHA-256 values. DROID pilot and ALOHA parquet hashes are pinned in `milestone_3e1/reproducibility_manifest.json` and `milestone_3e2/reproducibility_manifest.json` (`input_sha256_verified_against_3e1_manifest`). The canonical committed PTS export is `milestone_3f2a/verification/w19_rgb_frame_timestamps.csv` (sha256 `1b76b892…934c0d`); it is a normalized derivative of the external raw export and is the authoritative in-repo copy.

## Appendix B — Verified label-set table and frozen 3-fold assignment

`w19_labels.csv` has **no header row**: 26 data rows, each `start_frame,end_frame,reps,activity`. Sets are non-overlapping, sorted by start frame, spanning frames 1014–52560 within the 52,561-frame video.

**Population:** 26 acquired sets = 25 classification-eligible (8 retained activities) + 1 excluded (`lateral_shoulder_raises` [52134,52560], descriptive/E2 only).

**Frozen fold algorithm:** per retained activity, sort sets by `start_frame`; deal round-robin to F0/F1/F2. Verified allocation:

| Fold | Held-out sets | Activities covered | Train sets (other folds) |
|---|---:|---|---:|
| F0 | 9 | all 8 retained activities (bicep_curls ×2, others ×1) | 16 |
| F1 | 8 | all 8 retained activities (1 each) | 17 |
| F2 | 8 | all 8 retained activities (1 each) | 17 |

**Exact held-out set IDs** (`start_frame–end_frame`, activity):

- **F0:** squats 1014–1510; pushups 5420–6088; dumbbell_shoulder_press 14571–15366; lunges 19930–20954; dumbbell_rows 25843–26283; situps 31640–32443; tricep_extensions 37836–38433; bicep_curls 43830–44509 and 49214–49838.
- **F1:** squats 2469–2955; pushups 7845–8730; dumbbell_shoulder_press 16246–16988; lunges 21726–22551; dumbbell_rows 26980–27460; situps 33443–34240; tricep_extensions 40513–41132; bicep_curls 45120–45761.
- **F2:** squats 3869–4343; pushups 11910–12654; dumbbell_shoulder_press 17778–18635; lunges 23396–24170; dumbbell_rows 29220–29671; situps 34859–35658; tricep_extensions 42365–42950; bicep_curls 48102–48685.

Every retained activity has ≥1 held-out set per fold and ≥2 sets in each fold's train partition. The excluded `lateral_shoulder_raises` set [52134,52560] is not a fold member.
