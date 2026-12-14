# S2S_DATA_FOUNDATION_BENCHMARK_7A

Milestone 7A Phase 7 — reproducibility benchmark of the frozen
foundation package `3G.4.6` + selection policy
`3g.2.selection.v3.2.2`, exercised read-only through
`consumer.py` and package artifacts. Machine-readable output:
`experiments/ml_selection_7a/foundation_benchmark_7a.json`.

## Sample (frozen in prereg §10)

Fold test_subject = subject101; training subjects 102–108.
- Arm D sample: **all 354 CONDITIONAL windows** × 3 device
  passports = 1,062 segment audits.
- Arm A sample: first 20 label-valid windows of subject102
  × 3 = 60 segment audits.
- Total **1,122 segment audits**; every sampled window's three
  device passports inspected.

## Package integrity

`FoundationPackage.open()` + `verify_integrity()`: **VERIFIED**,
15/15 manifest artifacts re-hashed OK. No package file modified.

## Measurable — PASS

Every passport exposes: dimension statuses
(provenance / temporal_integrity / physical_validity /
semantic_observability / compositional_evidence /
uncertainty_missingness), per-modality units and column maps
(accel m/s², gyro rad/s, mag uT, temp °C, HR bpm, acc6g
saturation note), engine provenance (`s2s_physics_v1_3`,
scoring_version 2), law-level detail (n_laws_assessed,
laws_failed, laws_not_assessed with reasons), explicit
`limitations`, and use-case verdicts with reason codes.
Unknown information is explicit (e.g. HR "session-level stream;
not part of per-window IMU assessment"; orientation "invalid for
this collection").

## Continuable — PASS (with one policy caveat)

- Parsed-row tiling verified across **all** consecutive passport
  windows of the sampled subjects' three device streams:
  **29,118/29,118 adjacent pairs contiguous, 0 breaks**;
  inter-window timestamp gap ≈ 10 ms (one sample at 100 Hz).
- Passport `continuity` blocks record role, skipped windows and
  elapsed gaps; retrieved rows carry `source_row_index`,
  `parsed_row_index`, `timestamp_s` — ordering is recoverable
  without inventing observations.
- **Caveat**: consumer exact-row retrieval is denied for every
  record (see Traceability); continuity above was verified via
  package artifacts, not via `retrieve_segment`.

## Describable — PASS (bounded)

Structured description exists per segment: segment kind
(`window`), modality/stream (`acc16g+gyro`), placement
(`dominant_wrist` etc.), session (`protocol`), units, sample
count, time interval, engine verdicts, reason codes. Activity
annotations are **not** in passports — `semantic_observability`
is WARNING (`PROTOCOL_LABEL_UNVERIFIED`) precisely because
labels live only in the source `activityID` column; the
benchmark does not invent semantics. This is the correct
honest behavior: describable ≠ labeled.

## Modifiable — PASS

Demonstrated transform: per-channel z-normalization on
acc16g+gyro columns [4,5,6,10,11,12] — the same transform family
used by the experiment's feature pipeline.

- 168/168 sampled reconstructions: `derived_sha256` recorded,
  `rebuild_identical: true` on deterministic rebuild, params
  (mean/std) recorded, `source_sha256` lineage attached.
- Source files verified **unchanged**: each subject `.dat`
  re-hashed and matched BOTH `SOURCE_POINTERS.json`
  `artifact_sha256` and `source_row_maps_v1.json`
  `source_sha256` (9/9 subjects).

## Traceability — PASS, with a real infrastructure finding

Per-example manifest (`selection_manifests.jsonl`, 122,003
records): subject, window_index, row range, time interval,
label, HAL verdict, conventional-pass flag, per-device
`segment_id` / `record_key` / `passport_ordinal` /
`content_hash` / `exported_record_sha256`, fold, arm, draw.
**Manifest join: 354/354 Arm-D fold-0 windows resolve.**

### Finding F1 — exact-row consumer retrieval is denied corpus-wide

`retrieve_record()`/`retrieve_segment()` under contract 3g.4.6
return typed `RETRIEVAL_ERROR / ROW_BOUNDS_UNAVAILABLE` for
**all 1,086** verdict-retrievable segments (and
`VERDICT_INADMISSIBLE` for the 36 inadmissible Arm-A segments;
12 further `GROUP_NOT_SELECTED` at member-authorization level).
Root cause: coverage `row_bounds_state` is `"present"` for every
PAMAP2 record; the strict gate requires literal `"valid"`.
`permitted_training_member()` authorizes 1,074 members
(incl. CONDITIONAL with acknowledgement) and reports
`exact_row_retrievable: false` — consistent, fail-closed.

**Consequence**: the claim "retrieve and reconstruct training
data through the existing package consumer" is only partially
supported — the consumer authorizes, describes, and gates, but
does not release exact rows for this corpus. Reconstruction was
demonstrated through the package's own provenance artifacts
(`SOURCE_POINTERS.json` + `source_row_maps_v1.json` +
`rowmaps.extract_segment_rows`, the same code path the consumer
uses internally) after independent SHA-256 verification:
**168/168 reconstructions OK** — row counts match
`n_samples`, timestamps strictly increasing, parsed-row bounds
match passport `row_start`/`row_end_exclusive` exactly.

This is an honest infrastructure gap to carry forward: either
row-bounds validation needs to reach `"valid"` state in a future
package revision, or consumers must be told that exact-row
recovery for v3.2.2-era records is artifact-level, not
consumer-level. No package code was modified to work around it.

## Verdict on the S2S proposition

| property | result |
|---|---|
| measurable | PASS — rich structured evidence incl. explicit unknowns |
| continuable | PASS — perfect row tiling; ordering recoverable |
| describable | PASS (bounded) — structured + honest unverified-label status |
| modifiable | PASS — deterministic, hashed, lineage-preserving transforms |
| traceable | PASS — manifests + record keys + verdict enforcement |
| consumer exact-row retrieval | **GAP** — fail-closed denial (F1) |

S2S demonstrably turns PAMAP2 into a reproducible,
traceable, modifiable experiment dataset **at the provenance
and selection-contract level**; the missing piece is
consumer-mediated exact-row release for this record vintage.
