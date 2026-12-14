# HOLDOUT_PROTOCOL_6B5 — locked before detector freeze / evaluation

Status: **LOCKED** prior to any detector outcome being examined on
this source. Written after detector code existed but before the
DSADS holdout evaluation was executed; no DSADS signal has been
passed through any detector revision at the time of locking.

## 1. Holdout source

**DSADS — UCI Machine Learning Repository dataset 256**
("Daily and Sports Activities"), https://archive.ics.uci.edu/dataset/256

- Local archive: `/Users/timbo/S2S_data/dsads/data.zip`
  SHA-256 `f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e`
- Extracted tree hash (9120 `p*/s*.txt` files under
  `extracted/data/`): aggregate SHA-256
  `7908fdc61185fd37ba71ae0f4c20abdf3cfe0ff01392ab12a4cd1643106c898a`
- 19 activities (a01–a19) × 8 subjects (p1–p8) × 60 consecutive
  5-second segments (s01–s60) = 9120 files, 125 rows × 45 cols each.
- Sensors: 5 Xsens MTx units (torso T, right arm RA, left arm LA,
  right leg RL, left leg LL); per unit 9 channels = accel xyz,
  gyro xyz, mag xyz. Verified empirically: per-unit cols 0–2 have
  |mean| ≈ 9.8 m/s² (gravity) → accelerometer in **m/s²**; cols 3–5
  near-zero at rest → gyroscope in **rad/s**; cols 6–8 magnetometer
  (unused).
- Sampling rate: **25 Hz** fixed (documented by dataset authors;
  no timestamps in files — synthetic uniform timestamps
  `t_i = i/25` are generated and documented as an assumption).
- Activity labels exist per file (a01–a19) and are used ONLY for
  diagnostic stratification — never as detector inputs.

### Exposure classification

DSADS has **no prior exposure** in this project: not in the 6A
exposure inventory, not in 6B/6B.2/6B.3/6B.4 development or
evaluation. It is the designated independent holdout for 6B.5.
After this evaluation it becomes consumed for revision 6b.4.

Development-exposed (permitted for tuning): PAMAP2, NinaPro,
C-MHAD, WISDM (post-6B.3), Opportunity (post-6B.4), MM-Fit w19.

## 2. Session and window construction (locked)

- A **session** = one (subject, activity) pair: the 60 segment
  files `s01..s60` concatenated in order → 7500 samples ≈ 300 s of
  continuous recording. Segment boundaries are intra-session
  (same activity, contiguous in time) — not treated as session
  breaks.
- **Unit under test**: torso accelerometer (cols 0–2) + torso
  gyroscope (cols 3–5) of the T unit. Segment label `"torso"`.
- **Valid window**: non-overlapping `WIN = 105` samples (4.2 s at
  25 Hz — matching the 6B.4 window duration), finite accel/gyro,
  no all-zero gyro substitution needed (gyro present natively).
  All windows are eligible; no activity-label filtering for the
  FRR denominator (all 19 activities are natural ADL/sport
  motion; labels used only for stratification).
- Expected scale: 152 sessions × ~71 windows ≈ ~10,800 windows.

## 3. Evaluation arms (locked)

Arms mirror `HOLDOUT_PROTOCOL_6B4.md`:

- **Arm A — natural valid-data FRR**: every valid window certified
  under frozen v1.3 (`PhysicsEngine`) and candidate 6b.4
  (`PhysicsEngineV143`), fresh engine instance per window
  (6B harness semantics — no `_last_terminal_state` leakage).
  Deterioration = tier-rank drop vs v1.3 OR any new law FAIL vs
  v1.3 (6B-identical definition).
- **Arm B — controlled fault injection**: per session, up to
  `MAX_FAULT_WINDOWS_PER_SESSION = 12` randomly chosen valid
  windows (seed below), each tested with:
  `spike50` (+50 m/s² single sample, C1), `spike20` (+20),
  `step5` (+5 m/s² sustained, C4a), `step2` (+2, C4b),
  `freeze32` (C2), `freeze16` (C3), `donor_splice` (second half
  replaced by second half of a randomly chosen different-session
  window — C4c locked-style fault), `regime_splice` (6B.4-style
  mean/variance replacement, diagnostic), `jitter` (σ=3 ms
  timestamp jitter, diagnostic). Injection RNG:
  `np.random.default_rng(20260716)`, session windows shuffled with
  the same generator.
- **Arm C — C11 determinism**: 200 sham re-certifications of one
  fixed window must reproduce identical results.

## 4. Statistics (locked)

- C8: subject-mean FRR = mean over the 8 subjects of
  (deteriorated windows / valid windows); subject-cluster bootstrap
  10,000 replicates, seed `20260716`, percentile 95% CI.
  Gate: FRR ≤ 5% AND upper CI ≤ 10%. Four-subject limitation from
  6B.4 is improved to 8 subjects; cluster count remains small —
  disclosed in the report.
- Recall criteria use eligible-window denominators exactly as in
  prior milestones; FN:FR sensitivity reported at 1:1, 3:1, 5:1.
- Per-subject and per-session FRR reported; per-activity
  stratification diagnostic only.

## 5. Prohibitions

- No detector/adapter/threshold modification after this protocol
  is locked and before the single evaluation run.
- No use of DSADS for development, threshold selection, or law
  design before this run.
- No reuse of Opportunity, WISDM, C-MHAD, MM-Fit w19 as holdouts.
- No git operations.

## 6. Stated limitations (locked disclosure)

- DSADS has no hardware timestamps; uniform 25 Hz timestamps are
  synthesized. If the true clock drifted, timestamp-integrity and
  rate-aware laws see idealized timing — disclosed, not hidden.
- 5-second source segments concatenated into 300 s pseudo-sessions;
  segment seams are contiguous same-activity data, but a seam every
  125 samples could interact with window boundaries — windows are
  aligned to the concatenated stream, seams land at deterministic
  positions; disclosed.
- Only the torso unit is evaluated (single placement), limiting
  placement diversity vs Opportunity's back IMU.
- Activities include vigorous sport (basketball, rope-jumping-adjacent
  a18 jumping); high-dynamics valid data is intentionally included —
  this is the stress test for the splice trajectory gate.
