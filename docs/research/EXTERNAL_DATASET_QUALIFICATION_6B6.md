# EXTERNAL_DATASET_QUALIFICATION_6B6 — Milestone 6B.6

Purpose: identify a genuinely untouched holdout for the next
detector revision. Prior-exposure check performed against
`DATASET_EXPOSURE_INVENTORY_6A.json`,
`experiments/detector_validity_6b3/DATASET_EXPOSURE_INVENTORY_6B3.json`,
all milestone reports, and a repository-wide content search
(`realdisp|realworld|unimib` → zero matches anywhere in the repo).

## 1. Exposure reclassification (locked)

| dataset | new classification | basis |
|---|---|---|
| WISDM | development-exposed (was holdout in 6B.3) | consumed |
| Opportunity UCIDataset | development-exposed (was holdout in 6B.4) | consumed |
| DSADS UCI-256 | development-exposed (was holdout in 6B.5) | consumed |
| PAMAP2, NinaPro DB5, C-MHAD | development-exposed | unchanged |
| MM-Fit w19 | previously-evaluated | unchanged |
| UCI HAR | exposed-non-detector → **development-exposed for detector work** | adapter + multiple experiments + 6B.3 inventory |
| WEAR, HuGaDB, PTT-PPG, EMG_*, RoboTurk/Open-X, DROID/ALOHA | ineligible/excluded | unchanged per 6B.3 inventory |

None of the above may serve as an independent holdout again.

## 2. Candidate evaluation

### 2.1 REALDISP Activity Recognition Dataset — **QUALIFIES**

| field | value |
|---|---|
| version | UCI ML Repository dataset 305; donated 2014-07-24 |
| source | https://archive.ics.uci.edu/dataset/305 + `static/public/305/realdisp+activity+recognition+dataset.zip` |
| publication | Banos et al., "Dealing with the Effects of Sensor Displacement in Wearable Activity Recognition", Sensors 2014, 14, 9995–10023, doi:10.3390/s140609995 |
| license | UCI open-access donation; citation requested (no explicit license file — flag) |
| size | zip ≈ 3.5 GB (per-file .log ~200–235 MB each; ~40+ files incl. 3 scenarios) |
| subjects | **17** (7F/10M, 22–37 y) |
| sessions | 17 ideal-placement + self-placement (17) + induced-displacement (3 subjects) |
| sensors | 9 Xsens MTx units (LC, LT, RC, RT, BACK, LLA, LUA, RLA, RUA); per unit accel xyz + gyro xyz + mag xyz + quaternion 4D |
| rate | **50 Hz** (documented); sampled every 20 ms |
| timestamps | **real hardware timestamps — col 1 seconds + col 2 microseconds** (best-in-class; no synthesis needed) |
| units | Xsens MTx native: accel m/s², gyro rad/s (to be verified empirically at acquisition — protocol requires recording verified conversion) |
| activities | 33 incl. walking, jogging, **running, jump up, jump front&back, jump sideways, jump leg/arms, jump rope**, rows, elliptical, cycling — exactly the vigorous regime where 6b.4 fails |
| labels | col 120 activity label incl. Null/transition class — usable for stratification only |
| prior exposure | **none** (zero repo matches) |
| verdict | **QUALIFIED — selected holdout** |

Scenario policy: use **ideal-placement only** (all 17 subjects).
Self-placement adds placement variability (interesting but
confounds valid-data definition); induced-displacement has only
3 subjects. Both excluded — documented in protocol.

### 2.2 RealWorld HAR — **QUALIFIES (backup)**

| field | value |
|---|---|
| version | University of Mannheim DWS dataset page, 2016 |
| source | https://www.uni-mannheim.de/dws/research/projects/activity-recognition/dataset/dataset-realworld/ (per-subject CSV+sqlite downloads) |
| publication | Sztyler & Stuckenschmidt, "On-body Localization of Wearable Devices", IEEE PerCom 2016 |
| license | not stated; citation requested — flag before redistribution |
| size | ~3.5 GB total; per-subject/activity downloads allow subset acquisition |
| subjects | **15** (8M/7F) |
| sessions | 8 activities × ~10 min each per subject (jumping ~1.7 min) |
| sensors | accel + gyro + GPS + light + mag + sound; 7 body positions (chest, forearm, head, shin, thigh, upper arm, waist) recorded simultaneously |
| rate | ~50 Hz reported in secondary sources — **must verify from raw files at acquisition** |
| timestamps | per-position device clocks differ — alignment required; format inspection needed before locking |
| activities | stairs up/down, jumping, lying, sitting, standing, walking, running/jogging |
| annotations | video recordings exist per activity |
| prior exposure | none |
| verdict | **QUALIFIED as fallback** if REALDISP acquisition fails; weaker on timestamp guarantees and unit documentation |

### 2.3 UniMiB SHAR — **DISQUALIFIED**

30 subjects, 17 classes, but data ships **only as pre-segmented
151-sample (3 s @ 50 Hz) windows** produced by event-based peak
detection. No continuous records, no timestamps, accelerometer
only (no gyro), no session structure. Cannot support
timestamp-gap, splice-position, or transition-continuity
evaluation. Rejected per task's own criterion.

### 2.4 Other candidates considered

- **UCI HAR**: heavily used in-repo (adapter, experiments,
  6B.3 inventory) → exposed.
- **PAMAP2 / NinaPro / C-MHAD / MM-Fit / WISDM / Opportunity /
  DSADS**: all consumed or dev-exposed (see §1).
- **WEAR, HuGaDB**: marked ineligible in 6B.3 inventory
  (insufficient channels/rate for this detector).
- No other public dataset met ≥15 subjects + continuous raw
  accel+gyro + trustworthy timestamps + vigorous activities
  without prior exposure.

## 3. Decision

**REALDISP ideal-placement is the qualified holdout** for the
next detector revision. Acquisition of the UCI-305 archive zip
(`realdisp_uci305.zip`, downloading to
`/Users/timbo/S2S_data/realdisp/`) is required to record the
archive SHA-256 and per-file hashes before any detector run.
No detector has been or will be run on REALDISP during 6B.6 —
metadata/format inspection only.

`docs/research/HOLDOUT_PROTOCOL_6B6.md` locks subject/session
selection, signal contract, valid-data definition, fault
injection, statistics and seeds. Per-file hashes are recorded at
acquisition completion, still before any detector execution.
