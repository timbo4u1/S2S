# S2S Data Foundation Benchmark — 7A.2 Update

Supersedes the capability table in
`S2S_DATA_FOUNDATION_BENCHMARK_7A1.md` for the
**consumer-retrievable** dimension only; all other findings
carry forward unchanged. Evidence base: frozen package 3G.4.6 +
views v3.2.2, consumer contract 3G.4.7
(`consumer_3g4_7.py`), PAMAP2 source corpus.

| capability | status | evidence | limitation |
|---|---|---|---|
| Measurable | PASS | 1,122 segment audits; 29,118/29,118 contiguous row pairs; per-record sample counts verified | development-exposed corpus only |
| Describable | PASS | passports, views, manifests, per-record provenance; 31851 passports / 10617 temporal groups | — |
| Continuable | PASS | temporal windows, bundles, sequences all traversable via index + views | — |
| Modifiable | PASS | membership/verdict model supports CONDITIONAL acknowledgement flows; restrictions enforced | — |
| Traceable | PASS | record keys → passports → source files → SHA-256 → row bounds; manifest join 354/354; package integrity VERIFIED | — |
| **Consumer-retrievable** | **PASS (3G.4.7)** | 303/303 exact-row retrievals verified field-for-field through `FoundationPackageRowBoundsFix`; 159,255/159,255 coverage records pass the structural gate; deterministic; all denials enforced | requires opt-in consumer revision; proven for PAMAP2/v3.2.2 + human_activity_learning slice (other use cases structurally identical coverage) |

## What changed vs 7A/7A.1

- 7A: exact-row retrieval through the consumer **failed for all
  records** (`ROW_BOUNDS_UNAVAILABLE`) — external provenance
  reconstruction only.
- 7A.1: root cause proven (producer `present` vs consumer
  `valid` vocabulary mismatch); prototype fix + 303/303 proof.
- 7A.2: fix promoted to documented contract 3G.4.7 with
  exhaustive structural validation (159,255 records) and
  expanded fail-closed tests (32/32). Exact-row retrieval is
  now a **supported, reproducible consumer capability** under
  the successor contract.

## Reproduction

```
python3 experiments/ml_selection_7a1/structural_validation_3g47.py
python3 experiments/ml_selection_7a1/retrieval_proof_7a1.py
python3 -m pytest tests/test_3g47_row_bounds.py -q
```

## Distinctions preserved

- **Consumer retrieval** (this benchmark): rows returned by
  `retrieve_record`/`retrieve_training_record` after all gates.
- **External provenance reconstruction**: applying
  `rowmaps.extract_segment_rows` outside the consumer — still
  valid, but no longer the only path.
- **Model-ready manifest reproduction**: `windows_index.jsonl`
  + `selection_manifests.jsonl` remain the experiment-layer
  artifacts; they are not themselves a consumer output.
