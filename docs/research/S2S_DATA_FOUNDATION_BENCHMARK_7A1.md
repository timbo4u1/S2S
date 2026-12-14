# S2S_DATA_FOUNDATION_BENCHMARK_7A1 — updated capability assessment

Supersedes the capability table in
`S2S_DATA_FOUNDATION_BENCHMARK_7A.md` (which remains preserved
unchanged). Changes since 7A: root cause of the retrieval gap
proven (`CONSUMER_ROW_BOUNDS_AUDIT_7A1.md`) and an opt-in
remediated consumer demonstrated
(`consumer_3g4_7.py`, revision `3g.4.7-rowbounds-fix`).
Original-consumer behavior on 3G.4.6 is unchanged.

| capability | 7A status | 7A.1 status | evidence |
|---|---|---|---|
| measurable | PASS | **PASS** | passports: dims, units, law detail, explicit unknowns (unchanged) |
| continuable | PASS | **PASS** | 29,118/29,118 contiguous row pairs; ordering recoverable |
| describable | PASS (bounded) | **PASS (bounded)** | structured descriptions; labels honestly unverified |
| modifiable | PASS | **PASS** | deterministic hashed transforms, lineage preserved |
| traceable | PASS | **PASS** | manifests, record keys, verdict enforcement |
| consumer-retrievable | GAP | **PASS via remediated consumer** | see below |

## Consumer-retrievable — now demonstrated, with explicit scope

**Original consumer (`consumer.py`, contract 3g.4.6)**: still
denies exact-row retrieval for every record
(`ROW_BOUNDS_UNAVAILABLE`) — behavior preserved byte-for-byte.
This is now a *documented contract defect*, not an unexplained
failure.

**Remediated consumer (`consumer_3g4_7.py`)**: opt-in subclass;
accepts the producer's real validated state `"present"` while
keeping every other literal check. Demonstrated:

- `tests/test_3g47_row_bounds.py`: 29/29 pass — gate unit tests
  + e2e (all 3 devices, ack enforcement, INADMISSIBLE/BLOCKED
  denial, training-record authorization, original consumer
  still denies).
- `retrieval_proof_7a1.json`: **303/303 records verified**
  through the consumer path across 8 subjects × 3 devices ×
  8 activity classes — source SHA-256 enforced, row bounds ==
  passport, timestamps strictly increasing, field-for-field
  equality with independent row-map extraction, 303/303
  deterministic re-retrievals. All prohibition cases denied
  (VERDICT_INADMISSIBLE, VERDICT_BLOCKED,
  RESTRICTION_REQUIRED).

## Honest distinctions (required by task §7)

1. **Package-artifact reconstruction** (7A benchmark): rows
   recovered via SOURCE_POINTERS + source_row_maps +
   rowmaps.extract_segment_rows *outside* the consumer — still
   valid as provenance evidence, now superseded for retrieval
   claims by the consumer path.
2. **Public consumer retrieval**: works ONLY through the new
   opt-in `consumer_3g4_7` revision. The frozen consumer still
   cannot retrieve — callers must choose the revision
   explicitly; there is no silent behavior change.
3. **Model-ready manifest reproduction**: `windows_index.jsonl`
   + `selection_manifests.jsonl` reproduce the exact training
   sets per fold/arm/draw (verified by construction and by the
   354/354 manifest join); feature NPZs are deterministic
   rebuilds of source rows.

## Reproduction commands

```
# remediated consumer retrieval
python3 -c "import sys; sys.path.insert(0,'experiments/cross_embodiment/milestone_3g/milestone_3g4'); \
from consumer_3g4_7 import open_rowbounds_fixed as o; \
p=o('experiments/cross_embodiment/milestone_3g/milestone_3g4/s2s_foundation_package_3g4_6'); \
print(p.retrieve_record('<record_key>','human_activity_learning',source_dirs=['/Users/timbo/S2S_data/pamap2'],acknowledge_conditional=True)['sample_count'])"

# tests
python3 -m pytest tests/test_3g47_row_bounds.py -x -q

# end-to-end proof
python3 experiments/ml_selection_7a1/retrieval_proof_7a1.py
```

## Remaining limitations

- Remediation covers records whose coverage evidence is
  complete; genuinely absent/invalid bounds still fail closed
  (by design).
- The enum mismatch exists in the FROZEN views artifact; a
  future package revision could alternatively emit "valid" —
  either path requires a new versioned artifact set; neither
  was applied to 3G.4.6.
- `row_bounds_state="present"` acceptance relies on the
  producer semantics documented in selection.py; if a future
  producer reuses "present" with weaker checks, the gate's
  other literal fields still protect retrieval.
