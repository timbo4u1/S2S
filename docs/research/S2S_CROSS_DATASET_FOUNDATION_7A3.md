# S2S Cross-Dataset Foundation — Milestone 7A.3

Second-dataset demonstration of the S2S data foundation on
**RealWorld HAR 2016**, independent of the frozen PAMAP2 package
3G.4.6 and consumer contract 3G.4.7. Selection policy
`3g.2.selection.v3.2.2` is unmodified; only dataset-provenance
constants are injected at view-build time.

## Pipeline

```
raw per-(subject,activity,modality) CSVs inside distribution zips
  -> deterministic merge (nearest attr_time, |dt| <= 30 ms)
  -> merged acc+gyro CSV per (subject, session, position)
  -> realworld.py adapter -> 3g.1.0 passports
  -> runner2_rw hardening -> 3g.2.0 passports_v2
  -> frozen selection.build_corpus_views_v3_2_2
       (ASSOCIATION_EVIDENCE injected; rules byte-identical)
  -> package s2s_foundation_package_realworld (contract
       3g.4.7-realworld)
  -> consumer_realworld.RealWorldPackage
       (3G.4.7 row-bounds fix + per-stream source layer)
  -> training manifests (experiments/ml_selection_7a3)
```

## Capability assessment

| capability | status | evidence |
|---|---|---|
| Measurable | PASS | per-stream source_row_index provenance, sha256 per merged CSV, timestamp audits (dt stats, id sequences), units provenance recorded (acc m/s² corroborated; gyro undocumented → carried as caveat) |
| Describable | PASS | 69,941 passports, schema 3g.2.0; scope carries dataset/participant/session/device/placement/stream/segment_kind; activity labels remain session metadata, never selection inputs |
| Continuable | PASS | original attr_time ordering preserved; windows non-overlapping, chronological; per-position clocks documented as WARNING association evidence |
| Modifiable | PASS | deterministic documented transformations with hashes: zip→per-modality CSV extraction, acc+gyro nearest-neighbor merge (spec_rw records rule + container zips), windowing (128 samples), featurization (54-dim, versioned in build_dataset_7a3) |
| Traceable | PASS | passport → segment_id → record_key (index v2 with exported_record_sha256) → SOURCE_POINTERS stream → merged CSV sha256 → container zips; selection manifests link every training window to segment_ids |
| Consumer-retrievable | PASS* | see retrieval proof below |

## Package facts

- `s2s_foundation_package_realworld/`, contract
  `3g.4.7-realworld`, package_id
  `realworld2016-foundation-3g4v7rw`.
- 69,941 passports (15 subjects × up to 8 sessions × 3 positions
  × ~230 windows); 326 source streams.
- Artifacts: sanitized passports_v2.jsonl.gz, corpus_views_v2.json,
  corpus_views_v3_2_2.json, passport_record_index_v2,
  SOURCE_POINTERS.json (per-stream), source_row_maps_rw.json,
  manifests, reports — all sha256-pinned in manifest.json.
- SOURCE_POINTERS uses the frozen `subjects` list shape required
  by `export.validate_source_pointers`; each entry is one
  (participant:session:device) stream with `subject_id` =
  stream_key.

## Dataset-specific contract differences (documented, not forced)

1. **Source unit**: PAMAP2 pointers are per-subject `.dat` files;
   RealWorld pointers are per-stream merged CSVs derived
   deterministically from distribution zips (provenance recorded
   in `container`).
2. **Row-map convention**: `source_row_index` = merged-CSV file
   line number; header occupies index 0 and is listed in
   `dropped_source_row_indices` (frozen rowmaps helpers treat all
   listed indices as non-parsed). Passport `source_row_start`
   already uses the same convention.
3. **Coverage**: v3.2.2 `sample_coverage` is computed by the
   frozen selection module from passport segment fields; rw
   passports carry row_start/row_end_exclusive/n_samples →
   `coverage_basis = sample_count_and_row_span`,
   `row_bounds_state = present` → accepted under the 3G.4.7
   successor gate (`present`/`valid` only, all other literal
   checks unchanged).
4. **Multi-device association**: per-position device clocks →
   WARNING injected via `spec_rw.ASSOCIATION_EVIDENCE`; selection
   rules unmodified.

## Retrieval / reconstruction proof

`experiments/ml_selection_7a3/retrieval_proof_7a3.py` →
`retrieval_proof_7a3.json`: N conditional-window retrievals across
all subjects/sessions/devices, independent CSV re-parse
comparison, determinism re-retrieval, boundary checks, plus
denial fixtures (INADMISSIBLE, BLOCKED, CONDITIONAL without
acknowledgement, missing source dir, sha256-mismatched source).

RESULTS (`retrieval_proof_7a3.json`):

- **216/216** sampled CONDITIONAL windows retrieved successfully —
  up to 2 per (subject, session) across all 15 subjects, all
  sessions and all three positions.
- Every retrieval: source sha256 verified, exact row boundaries
  vs passport, strict timestamp ordering, field-for-field
  equality with an independent re-parse of the merged CSV,
  deterministic second retrieval identical.
- Denials all enforced: INADMISSIBLE → `VERDICT_INADMISSIBLE`
  RestrictionError; CONDITIONAL without acknowledgement →
  `RESTRICTION_REQUIRED`; missing source dir →
  `SOURCE_UNAVAILABLE`; sha256-mismatched source →
  `SOURCE_HASH_MISMATCH`. Fail-closed behavior preserved.
- One producer-side defect was found and fixed during bring-up:
  the row map initially omitted the header's
  `source_row_index 0`, causing an off-by-one (silent for
  non-zero starts, `SOURCE_ROW_MALFORMED` at start 0). Fixed in
  `builder_rw.py` by listing index 0 among non-parsed source
  indices; package rebuilt and proof re-run clean.

## Known limitations

- Gyroscope units undocumented by dataset authors; used
  as-recorded, uncertainty carried in passports.
- Per-position clocks are not synchronized; window alignment is
  by session ordinal, not shared timestamps.
- `physical_validity` REJECTED on a substantial minority of
  windows (IMU internal-consistency law; near-zero/negative
  accel–gyro variance correlation on some windows) — recorded,
  not repaired.
- Activity labels are protocol/session annotations; semantic
  content is unverified beyond session dedication.
- 3g.3 sequence graphs not generated for this package.
- Merged CSVs are derived artifacts; the distribution zips are
  the canonical source (hashes recorded).
