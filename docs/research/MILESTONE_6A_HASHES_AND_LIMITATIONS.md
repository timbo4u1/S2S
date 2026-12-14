# Milestone 6A — Source & Artifact Hashes + Limitations

Repo: `/Users/timbo/S2S`, branch `feat/cross-embodiment-mmfit-3f2b`,
HEAD `07bf577fade79a94757ec174fa145ac6bb444f3c`.
Python 3.9.6, pytest 8.4.2, macOS arm64. No staging/commit/push.

## Detector under test (frozen)

| artifact | SHA-256 |
|---|---|
| `s2s_standard_v1_3/s2s_physics_v1_3.py` (scoring_version 2) | `5f4539de4493f320ca0bd9bfc843d970b762835b11c40c2a8b1e670c61c8ddc2` |
| Historical Part B engine pin (pre-v2) | commit `25453b3c47780ea502a12d23abaeaff9400e9c64` |

## Milestone artifacts

| file | SHA-256 |
|---|---|
| `experiments/detector_baseline_6a.py` | `39fa1f14be2c6d2ee7fc215af43f9d47d986f912857bcbc410a60062c5cb0607` |
| `benchmarks/latency_benchmark.py` | `7a516f1254ff3ef926663ede1cd12022031f71c806613cb4bf49028b86e4748e` |
| `export_selection_manifest_6a.py` | `fc69ea4f7ef469075900f4898e60879b6926c1abc049dfccd7d5716463994109` |
| `results_detector_baseline_6a.json` | `f1f198161495f297f4b979369b7d7e2b70bce723055b072258a4c5fa5c312fcf` |
| `results_latency_benchmark_6a.json` | `c8941c9c958e33f4b8bde130c503268bbfcea772800e6d8f1ad84695a1dff507` |
| `selection_manifest_v1.csv` (477,765 rows) | `82407b45f7624b4b1c6cf3b51694a1074aa0645949018871f95fa91a3229ee94` |
| `corpus_views_v3_2_2.json` (source artifact) | `f63dc2b12bde6f69968160fb0dc75b3dcc1db3f7092733ed6566ab20d8c51f2b` |

Protocol docs (see `docs/research/`): `DETECTOR_BASELINE_6A_REPORT.md`
`f65723f9…`, `FAULT_INJECTION_PROTOCOL_V1.md` `cc2bcffa…`,
`DETECTOR_VALIDITY_PREREGISTRATION_V1.md` `8db3ffdf…`,
`DATASET_EXPOSURE_INVENTORY_6A.json` `ce932ac5…`,
`ML_EXPERIMENT_PROTOCOL_V1.md` `4e3802ca…`, `CI_DESIGN_6A.md`
`fa19397f…`, `SELECTION_MANIFEST_V1.md` `187dd51a…`,
`GITHUB_ABOUT_PROPOSAL.md` `2665070a…` (prefixes truncated; full
values reproducible via `shasum -a 256 docs/research/*`).

## Execution log

- `experiments/detector_baseline_6a.py --synthetic` → 21 cases,
  seed 20261207, deterministic.
- `experiments/detector_baseline_6a.py --cmhad-subset 400
  --conditions freeze_k8,freeze_k16,freeze_k32,spike_5ms2,
  spike_20ms2,jitter_sigma3ms,gap_delete_3,scale_x2p0,
  accel_divide_9p81,gyro_deg_s_as_rad_s,splice_other_subject`
  → deterministic every-400th subset of the frozen 5,299-pair pool.
- `benchmarks/latency_benchmark.py` → 3 runs × (30 warmup + 300
  measured); median 2.24–2.27 ms, P95 2.63–2.71 ms vs 5 ms budget.
- `export_selection_manifest_6a.py` → 477,765 rows; 200-key/1,000-
  comparison agreement check vs consumer: 0 mismatches.

## Limitations

1. C-MHAD subset is 400/5,299 pairs — screening-grade; full-pair
   rerun needed before any corrected-detector claim.
2. Synthetic battery is 256×100 Hz IMU-only; does not cover EMG/PPG/
   thermal laws or multi-window/session context.
3. "Valid stillness 96% rejection" Part B figure NOT reproduced in
   magnitude (noisy rest → BRONZE, exact rest → REJECTED); reported
   as discrepancy, fixture not adjusted.
4. Single-window runs leave `inter_window_continuity` NOT_ASSESSED —
   timestamp faults are structurally under-covered, not detector
   failures per se.
5. Latency benchmark is macOS arm64 / Python 3.9.6 — CI runners will
   differ; budget evidence is machine-specific.
6. MM-Fit blind-holdout status is CONDITIONAL on axis-unit
   verification; not yet executed.
7. Four-arm ML experiment and blind evaluation are designed but NOT
   run (stop conditions honored).
8. No detector/threshold/law changes; PhysicsEngine untouched.
