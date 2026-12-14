# Foundation Package 3G.4.7 — Consumer Contract Completion

Milestone 7A.2, Workstream A. Promotes the 7A.1 row-bounds
compatibility fix into a versioned, documented, backward-
compatible consumer contract. Selection policy v3.2.2 and
package 3G.4.6 are unmodified.

## 1. What changed

| artifact | status |
|---|---|
| `consumer_3g4_7.py` | extended: `PACKAGE_CONTRACT_SUCCESSOR`, documented state-semantics table, `ACCEPTED_BOUNDS_STATES` constant; gate logic unchanged from the 7A.1-tested version |
| `consumer.py` (3G.4.6 consumer) | **unmodified** (sha256 `b04d47d5…`) |
| `s2s_foundation_package_3g4_6/` | **unmodified** (manifest sha256 `f724a1dc…`) |
| `selection.py` v3.2.2 | **unmodified** (sha256 `f42cd6c9…`) |
| `tests/test_3g47_row_bounds.py` | 29 → **32 tests**, all pass |

The successor is opt-in (`open_rowbounds_fixed`); the default
`FoundationPackage.open()` dispatch is byte-identical in
behavior.

## 2. Verification summary

- **Structural**: 159,255/159,255 coverage records across all
  5 use cases pass the remediated gate with a single uniform
  validated signature — the producer emits complete row-bound
  evidence corpus-wide.
- **Retrieval**: 303/303 records (8 subjects × 3 devices ×
  8 classes) retrieved through the consumer; bounds ==
  passport, timestamps strictly increasing, field-for-field
  equality vs independent `rowmaps.extract_segment_rows`,
  303/303 deterministic re-retrieval.
- **Denials**: INADMISSIBLE (`VERDICT_INADMISSIBLE`),
  BLOCKED (`VERDICT_BLOCKED`), restriction-required
  (`RESTRICTION_REQUIRED`), CONDITIONAL without acknowledgement
  (`RestrictionError`), missing source (`SOURCE_UNAVAILABLE`),
  corrupted source (`SOURCE_HASH_MISMATCH` via pointer
  diagnostic), no source dirs — all fail closed.
- **Regression**: original consumer still denies the same
  records (`ROW_BOUNDS_UNAVAILABLE`); all 32 versioned tests
  pass; 98 pre-existing consumer tests unaffected.

## 3. Reproduction

```
python3 experiments/ml_selection_7a1/structural_validation_3g47.py
python3 experiments/ml_selection_7a1/retrieval_proof_7a1.py
python3 -m pytest tests/test_3g47_row_bounds.py -q
```

## 4. Limitations

- Consumer-level contract completion only; not a full package
  audit.
- Acceptance of `"present"` is scoped to the v3.2.2 producer
  contract; other producer versions need their own dispatch.
- Exact-row retrieval is proven for the human-activity-learning
  use case on PAMAP2; the same gate applies to the other four
  use cases structurally (identical coverage records) but
  row-level proofs were run on the activity-learning slice.
