# Milestone 3G.0 — Certification Utility Dataset Feasibility Audit

**Type:** read-only feasibility/design audit. No model training, no engine
changes, no downloads, no generated artifacts.
**Engine audited:** `s2s_standard_v1_3/s2s_physics_v1_3.py` at branch
`feat/cross-embodiment-mmfit-3f2b` @ `07bf577fa` (scoring v2: failed laws
contribute 0; GOLD requires no failed law).
**Legend:** [V] verified fact · [H] historical result (older engine — not
validation of current engine) · [P] proposal.

---

## 1. Dataset comparison matrix

| Dataset | Local raw path | Subjects | Modality / rate | Labels | Units provenance | Law coverage (est.) | Tier variation evidence | Verdict |
|---|---|---|---|---|---|---|---|---|
| **PAMAP2** | `~/S2S_data/pamap2/subject10{1..9}.dat` | 9 (s109 ~1.4 min) | hand+chest+ankle IMU acc+gyro+mag, ~100 Hz; HR ~9 Hz | activityID per row (18 acts) | **Explicit** (official UCI spec: acc m/s², gyro rad/s, mag µT) [V] | ~12/16 assessed (powerline, newton, bcg, joule NA) | [H] SILVER 65% / BRONZE 17% / REJECTED 17% (v1.8.0 engine) | **CONDITIONAL GO — recommended** |
| **NinaPro DB5** | `~/ninapro_db5/s*/…/*.mat` (30 files) | 10 | EMG 16ch + acc 3ch, 200 Hz; no gyro | stimulus/exercise per trial | acc ≈ g-force (\|a\|≈1.0) — needs documented ×9.81 → **unverified in repo** | ~13–14/16 (newton YES via EMG; consistency NA no gyro) | none local | CONDITIONAL (secondary) |
| **WISDM** | `~/S2S_data/wisdm/raw/{phone,watch}/{accel,gyro}/` | 51 | acc+gyro, ~20 Hz, per-row labels (18 acts) | per-row activity code | **Unverified** (acc looks m/s²; gyro units unknown — deg/s vs rad/s is a 57× error class) | ~11/16 (resonance, powerline NA) | none local | CONDITIONAL |
| **c-mhad** | `~/S2S_data/c-mhad/raw/subjects/` (120 trials) | 12 | waist IMU acc+gyro, 50 Hz | **none aligned to inertial trials** (video annotations external) | **Explicit** (CSV header: m/(s²), deg/s) [V] | ~10–11/16 (resonance, powerline, newton, bcg, joule NA) | [H] GOLD 51.5% / SILVER 48.5%, **zero REJECTED** (pre-v2 scoring) | **NO-GO** (no labels) |
| **WESAD** | **absent** (`~/wesad_data/WESAD` missing; `S2S_data/wesad_certified/` empty) | 15 (S2–S17) | chest 700 Hz acc; wrist 32 Hz acc + 64 Hz BVP | affect labels (baseline/stress/…) | adapter documents g→m/s² chest, int8 wrist | n/a — no raw data | [H] `results_wesad_f1.json` only | **NO-GO** (data absent; affect labels weak for motor classification) |
| **UCI HAR** | `~/S2S_data/uci_har/UCI HAR Dataset/` | 30 | **precomputed feature vectors only** | yes | n/a | 0 — no raw signals | n/a | **NO-GO** |
| OPPORTUNITY | `~/S2S_data/OpportunityUCIDataset/dataset/*.dat` | ~12 | acc+gyro+mag+temp, multiple placements | yes (ADL) | unverified | unverified | none | UNRESOLVED — needs format audit; defer |
| ptt_ppg / physionet | `~/S2S_data/…` | — | PPG only | — | — | 0 IMU laws | — | NO-GO |
| s2s_dataset, mmfit_3f2, training_*.npy | `~/S2S_data/` | derived / n=1 | derived artifacts | — | — | — | — | NO-GO (derived or single-subject) |

## 2. Raw-data availability and provenance

- **PAMAP2** [V]: 9 `.dat` files, 54 space-separated columns/row, ~100 Hz
  (official real rates 99.6–99.9 Hz per IMU). Row counts: s101 223k,
  s102 447k, s103 253k, s104 330k, s105 375k, s106 362k, s107 314k,
  s108 408k, **s109 only 8.5k (~1.4 min — effectively unusable)**.
  Column layout confirmed against official UCI spec and independently
  re-verified: hand IMU = cols 4–20 (temp, acc±16g, acc±6g, gyro, mag,
  orientation); prior project scripts use `acc=[4,5,6]`, `gyro=[10,11,12]`
  which matches the spec exactly. Empirical check: acc16g |a| ≈ 9.82 m/s²
  at rest → consistent with m/s². **Data-quality notes:** NaN values in
  IMU columns (~1,197 in s101 hand block); s101 has one malformed 44-col
  trailing row (dropped by strict 54-col parse). Some activities partially
  missing per subject (official known issue). Local copy also exists at
  `~/S2S_Project/pamap2_final/PAMAP2_Dataset/Protocol/` (5 subjects,
  appears to be protocol sessions).
- **NinaPro DB5** [V]: `.mat` per subject/exercise/attempt; fields `emg`
  (16ch), `acc` (3ch), `stimulus`, `glove`, plus subject metadata;
  `frequency`=200 Hz. Only **30 files** present locally — completeness
  vs. full DB5 release unverified. acc |a| ≈ 1.0 → g-force units (needs
  documented conversion, not magnitude inference).
- **WISDM** [V]: `raw/{phone,watch}/{accel,gyro}/data_*.txt`, 51 users;
  row format `user;activity;timestamp;x;y;z` — per-row labels. Sample row
  magnitudes ≈ 9–11 → consistent with m/s² but **not documented**.
- **c-mhad** [V]: 12 subjects × 10 trials; CSV/XLS pairs; header row gives
  explicit units; `trial_audit.csv` documents per-trial step (~20 ms →
  50 Hz), gaps, resting |a| ≈ 11.4 m/s² (gravity offset anomaly, kept as
  recorded). Adapter `experiments/cmhad_adapter.py` + protocol
  `docs/cmhad_protocol.md` already exist and are rigorous.
- **WESAD** [V]: raw absent. Only `wesad_adapter.py` + historical
  `results_wesad_f1.json` remain.
- **UCI HAR** [V]: `UCI HAR Dataset/` contains `train/`, `test/` feature
  matrices + labels — no raw time series.

## 3. Current PhysicsEngine law applicability

`certify(imu_raw, …)` accepts `imu_raw={timestamps_ns, accel, gyro?}`;
EMG/PPG/thermal certs unlock additional laws. Per-dataset assessment
(structural, before any run):

| Law group | PAMAP2 hand | NinaPro DB5 | WISDM | c-mhad |
|---|---|---|---|---|
| 13 IMU laws (continuity, resonance, rigid-body, jerk, consistency, cohesion, pointwise, spectral, autocorr, freeze, powerline, splice, kurtosis) | 12 assessed; **powerline NA** (100 Hz < 125 Hz floor) | ~11 assessed (no gyro → consistency NA; resonance+powerline OK at 200 Hz) | ~11 assessed (resonance NA <40 Hz, powerline NA <125 Hz) | ~10 assessed (resonance NA waist-uncalibrated, powerline NA 50 Hz) |
| `newton_second_law` (needs EMG) | NA | **assessed** (16ch EMG present) | NA | NA |
| `ballistocardiography` (needs PPG cert) | NA | NA | NA | NA |
| `joule_heating` (needs EMG+thermal certs) | NA | NA | NA | NA |
| **Total assessed / 16** | **12** | **~12–13** | **~11** | **~10–11** |

- All datasets leave ≥3 laws structurally NOT_ASSESSED (no EMG/PPG/thermal
  except NinaPro's EMG). This caps assessed coverage at ~69–81 % —
  consistent with c-mhad Part A's observed 0.6875 coverage. Acceptable for
  a bounded utility study; must be disclosed.
- Segment calibration matters: `SEGMENT_PARAMS` = forearm/finger/hand/
  upper_arm/head/walking only. PAMAP2 hand → `segment="hand"` valid;
  NinaPro finger/hand valid; c-mhad waist → uncalibrated (resonance NA);
  WISDM phone/watch → no calibrated segment (would need "hand" proxy —
  a methodological caveat, not an engine change).
- Units: engine expects accel in **m/s²**, gyro in **rad/s** (jerk
  thresholds, gravity, tremor bands are unit-dependent). PAMAP2 spec
  units match natively; c-mhad adapter converts gyro deg/s→rad/s;
  WISDM/NinaPro require verified conversion before use.
- Gaps/invalid detection: engine has `sensor_freeze`, `intra_window_splice`,
  `inter_window_continuity`, `powerline_interference`, timestamp-based
  checks; dataset-side gap accounting exists for c-mhad (`trial_audit.csv`)
  and must be built for PAMAP2/WISDM/NinaPro.
- Label independence: all laws are signal-only; no law consumes activity
  labels [V].

## 4. Sensor/unit/channel audit

- **PAMAP2** [V]: acc ±16 g & ±6 g dual streams (m/s²), gyro ±2000 °/s
  (rad/s), mag ±1.3 G (µT), temp °C, HR ~9 Hz. Prior project mapping
  (cols 4–6 acc16g, 10–12 gyro) verified against official spec. **Caveat:**
  prior experiment comment "already in m/s²" is now backed by the official
  UCI readme — provenance upgraded from assumption to documented.
  acc6g stream saturates on high-impact activities (official warning) —
  use acc16g only.
- **NinaPro DB5** [V]: EMG 16ch, acc 3ch @200 Hz, glove 22ch, stimulus
  labels. acc units **not documented in repo**; |a|≈1.0 indicates g-force.
- **WISDM** [V]: phone+watch acc+gyro @~20 Hz. Units undocumented; a
  deg/s-vs-rad/s gyro error is a documented real-world failure mode in
  this project (cmhad protocol Amendment 1.3) — must be verified before
  any run.
- **c-mhad** [V]: accel m/s² as recorded (resting |a| ≈ 11.4 — offset from
  9.81, disclosed), gyro deg/s→rad/s converted by adapter, 50 Hz, waist
  placement.

## 5. Quality-status and retention distributions (existing evidence only)

- **PAMAP2** [H, engine ≠ current]: independent-window certification of
  3,753 windows (8 subjects, 256-sample non-overlap, hand IMU):
  SILVER 2,448 (65.3 %), BRONZE 653 (17.4 %), REJECTED 652 (17.4 %).
  Meaningful three-way variation; ~82.6 % retention under a
  "exclude REJECTED" policy. **Must be regenerated under current engine
  (scoring v2 changed tier boundaries).**
- **c-mhad** [H, engine commit 25453b3c — ancestor of HEAD but physics
  file changed since: `dbce6c2` scoring v2, `f6f8558` provenance]:
  Part A non-overlap windows: GOLD 1,421 (51.5 %), SILVER 1,339 (48.5 %),
  **zero BRONZE/REJECTED**; all PARTIAL assessment; gap windows flag at
  ~23.5 % vs lower non-gap rate. Under scoring v2 (failed law → 0 pts,
  GOLD requires zero failures) the distribution would shift — rerun
  required before any design reliance.
- **WISDM / NinaPro / OPPORTUNITY**: no local certification evidence.
- **Interpretation risk:** c-mhad's clean natural data produced no
  REJECTED windows — real-world IMU data may be "too clean" for tiered
  selection. PAMAP2's historical REJECTED fraction (17 %) is the only
  evidence of meaningful rejection mass; it must be confirmed on the
  current engine before committing to the design.

## 6. Subject-independent evaluation feasibility

- **PAMAP2**: feasible — 8 usable subjects (s109 too short) supports
  leave-one-subject-out; precedent exists (v1.8.0 experiment, 8-fold LOSO,
  identical test windows across arms, subject-level paired stats).
- **NinaPro DB5**: 10 subjects → LOSO feasible in principle; file
  completeness must be verified first.
- **WISDM**: 51 users → strongest subject-independent design; phone vs.
  watch are distinct devices — must be kept as separate streams/arms,
  not pooled silently.
- **c-mhad**: 12 subjects feasible, but moot without labels.
- No dataset requires window-level random splits; all support
  subject-grouped separation. Preprocessing (scaler, feature selection)
  must be fit on train subjects only — standard, already the project
  pattern.

## 7. Data-selection experimental design [P]

For the recommended dataset (PAMAP2), pre-register before any downstream
run:

- **Arms:** A = all eligible train windows; B = S2S-selected (policy fixed
  a priori, e.g. tier ∈ {GOLD, SILVER, BRONZE} i.e. exclude REJECTED —
  final threshold set after certification distribution is known but
  **before** any downstream metric is inspected); C = size-matched random
  subset of A with |C| = |B| (≥5 seeds); D = subject/activity-matched
  random control matching B's per-subject and per-class counts.
- **Selection legality:** policy uses only certification outputs (law
  statuses/tiers) — never activity labels, never test outcomes.
- **Evaluation:** identical held-out subject(s), identical test windows
  (natural distribution, **not** tier-filtered) across all arms; same
  model family/hyperparameters; subject-level bootstrap for uncertainty.
- **Secondary analysis:** test performance stratified by quality tier
  (descriptive only).
- **Leakage controls:** certification is per-window and label-free;
  window construction must not straddle subject boundaries; fold
  assignment frozen before certification review.

## 8. Proposed primary metrics and baselines

- Primary: macro-F1 (or balanced accuracy) on held-out subjects,
  B-vs-C paired difference with subject-level bootstrap CI — same
  estimand discipline as 3F.3 (set/subject-level resampling, never
  window-level).
- Baselines: majority class; random-matched (C/D above); optionally
  a "corruption-detection-only" diagnostic if tier variation is thin.
- GO requires the comparison to be **paired and size-matched**; an
  unfiltered-vs-filtered comparison confounds quantity with quality.

## 9. Risks and unresolved issues

1. **Prior null result** [H]: the v1.8.0 PAMAP2 experiment already found
   no B-vs-C benefit (p = 0.93, permutation). Re-running on the current
   engine is justified (engine changed; corrected independent-window
   certification) but expectations should be calibrated — a second null
   is a plausible outcome and still informative.
2. **Engine drift:** all historical tier distributions predate scoring
   v2 (`dbce6c2`) — every candidate needs a fresh certification pass
   before GO/NO-GO on variation.
3. **PAMAP2 data quality:** NaNs in IMU columns, malformed rows,
   uneven per-subject activity coverage, s109 near-empty — window
   eligibility rules must be pre-registered.
4. **Unit provenance:** WISDM gyro units and NinaPro acc units are
   unverified; a units error silently corrupts every physics law
   (documented failure mode in this project).
5. **c-mhad labels:** activity labels are not aligned to inertial
   trials in the local release — assumed absent, unverified.
6. **Coverage ceiling:** no candidate assesses newton/bcg/joule except
   NinaPro (newton only) — results support only an IMU-quality claim,
   not whole-engine certification utility.
7. **Single-session/participant limits do not apply here** (multi-subject
  datasets) — this is the first experiment class where subject-independent
  claims are feasible.

## 10. GO / CONDITIONAL GO / NO-GO per dataset

| Dataset | Verdict | Conditions |
|---|---|---|
| **PAMAP2** | **CONDITIONAL GO** | (a) fresh certification under current engine confirms tier variation incl. REJECTED mass; (b) pre-registered selection policy + window eligibility; (c) s109 excluded or handled explicitly; (d) acknowledge prior null result |
| **NinaPro DB5** | CONDITIONAL | verify local file completeness; document acc g→m/s² conversion; confirm gyro absence acceptable (consistency NA); 200 Hz gives best law coverage incl. EMG→newton |
| **WISDM** | CONDITIONAL | verify gyro/acc units; fresh certification for tier variation; decide phone-vs-watch stream policy; 20 Hz caps resonance/powerline |
| **c-mhad** | **NO-GO** for selection→classification (no aligned activity labels); usable only for detection diagnostics |
| **WESAD** | **NO-GO** (raw data absent; downloads prohibited) |
| **UCI HAR** | **NO-GO** (no raw signals) |
| **OPPORTUNITY** | UNRESOLVED — defer pending format/unit audit |
| others | NO-GO | — |

## 11. Recommended first dataset: **PAMAP2**

Reasons: only candidate combining (a) **documented unit provenance**
matching engine expectations natively, (b) per-row activity labels,
(c) 8+ independent subjects with an existing LOSO precedent, (d) the
only local evidence of meaningful REJECTED-tier mass (17 %), and (e) an
existing experiment scaffold (`pamap2_s2s_training_utility_v180*.py`)
whose A/B/C(+matched-random) design maps directly onto the 3G question —
while its null result appropriately tempers expectations. The immediate
next step is a **certification-only pass** under the current engine to
verify tier variation survives scoring v2; only then commit to the
selection experiment.

*NinaPro DB5 is the designated fallback* if PAMAP2's re-certification
shows degenerate tiers — it offers the highest law coverage (EMG unlocks
newton_second_law) at 200 Hz, pending unit documentation and a file-
completeness check.
