# CONSUMER_ROW_BOUNDS_AUDIT_7A1

Root-cause audit of the exact-row retrieval failure reported in
`S2S_DATA_FOUNDATION_BENCHMARK_7A.md` (1,086
`ROW_BOUNDS_UNAVAILABLE` denials). No frozen artifact was
modified; remediation is a NEW opt-in consumer module.

## 1. Contract trace

```
PAMAP2 .dat rows
  → source_row_maps_v1.json  (parsed↔source row bijection + drops)
  → passports_v2.jsonl.gz    (segment.row_start/row_end_exclusive,
                              n_samples, row_index_basis)
  → selection.py v3.2.2      (_sample_coverage_v3_2_2 →
                              bundle member_diagnostics.
                              sample_coverage)
  → corpus_views_v3_2_2.json (the coverage dicts above, embedded
                              per member per use-case view)
  → builder_3g4_6.py         (packages views+passports+index;
                              SEMANTICS['coverage_gate'] documents
                              the intended contract)
  → consumer.py              (_coverage_for_record →
                              _coverage_retrieval_gate_strict →
                              _retrieve_rows → rowmaps.
                              extract_segment_rows)
```

## 2. Root cause — PROVEN producer/consumer enum mismatch

**Producer** (`selection.py`, `_sample_coverage_v3_2_2`, the
frozen v3.2.2 policy — also `_v3_2_1` identical):
`row_bounds_state ∈ {absent, null, partial, present, invalid}`.
`"present"` is assigned when both bounds exist; consistency
checks (integer, non-negative, end>start, span==n_samples) then
run — failures append `problems` and set `coverage_ok=False`,
which independently forces `coverage_basis="invalid"`.

**Consumer** (`consumer.py`, `_coverage_retrieval_gate_strict`,
active for contracts 3g.4.3–3g.4.6): requires literal
`row_bounds_state == "valid"` — a value **no v3.2.x producer
ever emits** (v3.2.2 is the latest policy; no "valid" appears
in any producer code path).

**Why tests missed it**: producer-side tests
(`test_3g_correction3a2.py`) assert `row_bounds_state ==
"present"` as the validated state; consumer-side tests
(`test_3g4_correction4*.py`, `milestone_3g5/validate.py`)
inject synthetic coverage with `"valid"`. No test ever passed
real producer output through the strict gate — disjoint
assumptions, both green.

**Semantic equivalence**: for a record to reach the
row_bounds_state check, the gate has already required
`coverage_basis=="sample_count_and_row_span"` AND
`coverage_ok is True` AND `row_bounds_valid is True` AND
`row_index_basis=="parsed_row_index"` AND
`row_index_basis_valid is True`. `coverage_ok=True` means zero
problems — i.e., bounds are present, integral, ordered,
non-negative and span-consistent. Under the producer's enum
that state is called `"present"`; the consumer's `"valid"`
labels the same evidence. **The row-bound evidence itself is
complete and correct** — verified independently: 168/168
artifact-level reconstructions matched passport bounds exactly,
and source SHA-256 matched both SOURCE_POINTERS and the row
map for all 9 subjects.

This is task-option 1/4 hybrid: a **representation/integration
mismatch** — correct evidence, wrong enum expectation — not
missing evidence and not a schema-version problem (the
consumer's own builder docs describe the intended semantics;
the producer was never updated to the label).

## 3. Remediation — opt-in successor consumer

New module `milestone_3g4/consumer_3g4_7.py`
(`FoundationPackageRowBoundsFix`, revision
`3g.4.7-rowbounds-fix`):

- Subclasses `FoundationPackage`; overrides ONLY
  `_coverage_retrieval_gate_strict`.
- Accepts `row_bounds_state ∈ {"present", "valid"}` — the
  producer's real validated state plus forward compatibility.
- **Every other check identical and still literal**:
  coverage_basis, coverage_ok, row_bounds_valid,
  row_index_basis, row_index_basis_valid must all be the exact
  required values; absent/null/partial/invalid/unknown states,
  missing fields, None and truthy non-Booleans still deny with
  the same typed error codes.
- Verdict gates, member authorization, restrictions,
  acknowledgement, integrity verification, source-hash
  verification and row extraction are inherited unchanged.
- `exact_row_retrievable` in `permitted_training_member`
  automatically reflects the corrected gate (same code path).
- **Dispatch preserved**: `FoundationPackage.open()` on 3G.4.6
  still yields the original consumer and still denies
  (verified by test). Opt-in only via
  `open_rowbounds_fixed()`.

Not weakened: the gate now validates the evidence fields the
producer actually emits, plus the state label — strictly more
field-level checking than a bare label rename.

## 4. Verification

- `tests/test_3g47_row_bounds.py`: **29 tests pass** —
  gate unit tests (all states/flags/bases) + e2e on the real
  package (CONDITIONAL retrieval all 3 devices, ack required,
  INADMISSIBLE/BLOCKED denied, original consumer still denies,
  `retrieve_training_record` authorized path).
- `experiments/ml_selection_7a1/retrieval_proof_7a1.py` →
  `retrieval_proof_7a1.json`: consumer-path retrieval across
  subjects 101–108, all 3 devices, multiple activity classes;
  field-for-field equality vs independent row-map extraction;
  determinism double-retrieval; prohibition enforcement.
  (Results summarized in the decision report; see JSON for
  per-record checks.)

## 5. What remains true / what changed

- 3G.4.6 artifacts: byte-for-byte unchanged (hashes in
  `SHA256_INVENTORY_7A1.json`).
- Selection policy v3.2.2: unchanged.
- The ORIGINAL consumer's denial behavior on 3G.4.6 is
  preserved and now explained, not patched over.
- Exact-row retrieval is reproducible through a versioned
  consumer for records whose coverage evidence is complete;
  records with genuinely absent/invalid bounds still fail
  closed.
