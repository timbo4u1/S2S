# Dataset Qualification — Milestone 7A.3 Replication Source

## Exposure check

RealWorld HAR 2016: **zero prior S2S exposure** — confirmed by
repo-wide search (`realworld` → no matches in code, docs, or
experiment outputs before this milestone) and by
`DATASET_EXPOSURE_INVENTORY_6A.json` / `EXTERNAL_DATASET_QUALIFICATION_6B6.md`,
which classified it QUALIFIED (backup) with no detector or ML
use. It was never used for thresholds, rules, or selection.

Excluded per task: PAMAP2, WISDM, Opportunity, DSADS, C-MHAD,
NinaPro, MM-Fit (all exposed), REALDISP (reserved for locked
6B.7 holdout), UCI HAR (exposed via `uci_har_*` experiments).

## Dataset facts (verified at acquisition)

| field | value |
|---|---|
| version | RealWorld HAR, University of Mannheim DWS, 2016 |
| source | `https://www.uni-mannheim.de/dws/research/projects/activity-recognition/dataset/dataset-realworld/` per-subject pages; per-(subject,activity,modality) CSV zips under `/media/Einrichtungen/dws/Files_Research/Projects/sensor/realworld/s{N}/data/` |
| publication | Sztyler & Stuckenschmidt, "On-body Localization of Wearable Devices: An Investigation of Position-Aware Activity Recognition", IEEE PerCom 2016 |
| license | not stated on dataset page; citation requested — **flagged, no redistribution** |
| subjects | 15 (s1–s15; 8M/7F, age 31.9±12.4) |
| sessions | 8 activities × ~10 min per subject (jumping ~1.7 min); activity-dedicated recordings, video-recorded |
| activities | walking, running, sitting, standing, lying, jumping, climbingup, climbingdown |
| positions | chest, forearm, head, shin, thigh, upperarm, waist (7 recorded simultaneously) |
| used positions | **chest, forearm, shin** (pre-registered subset; mirrors PAMAP2 arm/torso/leg structure, bounds compute) |
| rate | ~49.9–50.0 Hz per-file readMe headers; timestamps `attr_time` epoch-ms, per-position clocks |
| units | accel: m/s² (empirically ~9.8 at rest — corroboration); gyro: **undocumented, used as recorded** (carried as caveat in passports) |
| format | CSV `id,attr_time,attr_x,attr_y,attr_z`; acc files `acc_{act}_{pos}.csv`, gyro `Gyroscope_{act}_{pos}.csv` inside per-(subject,activity) zips |
| sync | acc/gyro nearest-neighbor clock offset median ~1 ms, max ~19 ms (measured s1 walking waist) |

## Suitability for the replication question

- Same research question as PAMAP2: supervised human activity
  recognition from wearable IMU, subject-disjoint LOSO.
- 15 independent subjects → 15 folds (vs PAMAP2's 8).
- 8 activity classes, all sessions protocol-labeled + video.
- Raw accel+gyro available per position; timestamps real
  (device clocks, not synthesized).
- Frozen use-case profile `human_activity_learning` applies
  unchanged (human_wearable scope, mandatory
  provenance/temporal_integrity/physical_validity/
  semantic_observability).

## Structural differences handled by the adapter (documented)

1. **Session structure**: PAMAP2 = one continuous file per
   subject; RealWorld = 8 activity-dedicated sessions per
   subject. Windows never cross sessions; `window_index` is a
   per-subject running counter across sessions so the frozen
   (participant, window_index) temporal grouping stays correct.
2. **Multi-file streams**: acc and gyro are separate CSVs per
   position with independent clocks. A deterministic merge
   (nearest attr_time, |dt| ≤ 30 ms) produces the canonical
   merged acc+gyro CSV artifact — the package's hashed source
   unit, with zip provenance recorded.
3. **Per-position clocks**: multi-device association evidence is
   WARNING (injected into the frozen selection module at view
   build time; selection rules unmodified).
4. **Rate**: ~50 Hz → 128-sample windows ≈ 2.56 s, matching the
   PAMAP2 256@100 Hz window duration.

## Prior S2S pipeline compatibility

- Passports: same 3g.1.0→3g.2.0 schema via rw-adapted builders.
- Selection: frozen `selection.py` v3.2.2 unmodified; only the
  dataset-provenance constant `ASSOCIATION_EVIDENCE` is injected
  at call time.
- Package: new contract `3g.4.7-realworld` (per-stream source
  pointers + row maps) consumed by
  `consumer_realworld.RealWorldPackage` — a successor of the
  3G.4.7 row-bounds-fixed consumer. Frozen 3G.4.6 and the 3G.4.7
  PAMAP2 contract are untouched.
