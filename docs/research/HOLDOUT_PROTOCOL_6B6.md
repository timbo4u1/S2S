# HOLDOUT_PROTOCOL_6B6 — locked before detector development/evaluation

Status: **LOCKED** at Milestone 6B.6 close. No detector code has
been run on REALDISP data; only public metadata/format
documentation was inspected. Archive acquisition is in progress;
SHA-256 hashes will be recorded below at acquisition completion,
still before any detector execution.

## 1. Holdout source

**REALDISP Activity Recognition Dataset** — UCI ML Repository
dataset 305 (Banos et al., Sensors 2014, doi:10.3390/s140609995).

- Archive: `https://archive.ics.uci.edu/static/public/305/realdisp+activity+recognition+dataset.zip`
- Local copy: `/Users/timbo/S2S_data/realdisp/realdisp_uci305.zip`
- Archive SHA-256: _PENDING — recorded at acquisition completion_
- Per-file SHA-256 inventory: _PENDING — recorded post-extraction_

## 2. Scenario and subject selection (locked)

- **Scenario: ideal-placement only.** All 17 subjects recorded
  this scenario.
- **Excluded**: self-placement (placement variability confounds
  the valid-data definition) and induced-displacement (only 3
  subjects). Exclusion rationale documented; files remain
  untouched on disk.
- Subjects: s01–s17 as named in the archive (`subjectN_ideal.log`).
- Sensor under test: **BACK unit (S5)** — accelerometer xyz +
  gyroscope xyz (cols per UCI variable table: timestamp s, timestamp
  µs, then 9 sensor blocks of 14 channels; BACK = 5th block,
  accel = its first 3 channels, gyro = next 3). Exact column
  indices verified at format-inspection time and recorded in the
  eval script header before the run.
- Segment label: `"back"`.

## 3. Signal contract (locked, pending format verification)

- Timestamps: real hardware timestamps (col 1 s + col 2 µs) →
  `timestamps_ns`. Sample-interval integrity will be verified
  (expected ~20 ms); irregular intervals are data, not errors.
- Accel: Xsens MTx native units — expected m/s²; empirical
  verification (|static mean| ≈ 9.8 on still activities) required
  and recorded before evaluation. If verification fails, the
  holdout is declared unusable rather than guessed.
- Gyro: expected rad/s; same verification requirement.
- Rate: nominal 50 Hz; actual per-session rate computed from
  timestamps and reported.

## 4. Session and window definition (locked)

- Session = one `subjectN_ideal.log` file (one continuous
  recording containing all 33 activities + Null/transitions,
  ~15–20 min).
- Valid window: non-overlapping **WIN = 210 samples (4.2 s at
  50 Hz)**, finite accel+gyro, timestamp-monotone. Activity-label
  filtering: windows whose label column is constant and in the
  33-activity set are "labeled-valid"; Null/transition windows are
  excluded from the FRR denominator but counted and reported.
- Window count estimate: ~17 sessions × ~180–240 windows.

## 5. Evaluation arms (locked)

Identical structure to HOLDOUT_PROTOCOL_6B5:

- **Arm A**: every valid window certified under frozen v1.3 and
  the then-current candidate (hashes recorded at freeze time),
  fresh engine per window. Deterioration = locked 6B definition.
  Subject-mean FRR + 10,000-replicate subject-cluster bootstrap,
  seed `20261212`.
- **Arm B**: fault injection on ≤12 randomly chosen clean windows
  per session (seed `20261212`): spike50, spike20, step5, step2,
  freeze32, freeze16, donor_splice (cross-session donor),
  regime_splice, jitter σ3 ms — same constructions as 6B.5.
- **Arm C**: C11 sham re-certification, N=200.

## 6. Acceptance gates (unchanged)

C1 ≥0.80/lower-CI≥0.60; C2 ≥0.90; C3 ≥0.60 prov.; C4a ≥0.70;
C4b ≥0.40 prov.; C4c ≥0.40 prov.; C8 ≤5%/CI≤10%; C9; C10; C11 100%.
C5/C6/C7 per locked preregistration.

## 7. Prohibitions

- No detector run on REALDISP before the candidate freeze and
  this protocol's hash completion.
- No threshold/law tuning against REALDISP outcomes.
- If REALDISP is used for development, it is consumed.
- No git operations.

## 8. Known limitations (locked disclosure)

- Xsens MTx units must be verified empirically; if accel is not
  m/s² or gyro not rad/s, conversion is applied once and
  documented, or the holdout is declared unusable.
- Label column includes transition/Null segments; only
  constant-label windows enter denominators.
- 17 subjects is the best available cluster count; bootstrap
  remains cluster-limited.
- Activities are scripted gym/floor exercises, not free-living —
  vigorous but structured.
