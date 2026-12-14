# Row-Bounds State Compatibility — Contract 3G.4.7

Milestone 7A.2, Workstream A. Companion to
`CONSUMER_ROW_BOUNDS_AUDIT_7A1.md` (root cause) and
`FOUNDATION_PACKAGE_3G4_7_REPORT.md` (verification evidence).

## 1. The defect

Producer `3g.2.selection.v3.2.2` (`selection.py`,
`_sample_coverage_v3_2_2`) emits `row_bounds_state` from the
vocabulary:

```
{absent, null, partial, present, invalid}
```

Consumer `consumer.py` from 3G.4.3 onward required the literal
string `"valid"` — a value **no v3.2.x producer ever emits**.
Result: the strict coverage gate denied exact-row retrieval for
**every record in every v3.2.2-based package** since 3G.4.3,
with `ROW_BOUNDS_UNAVAILABLE`, despite complete and correct
row-bound evidence.

This is a producer↔consumer vocabulary mismatch, not missing
evidence. Producer tests assert `"present"`; consumer tests
inject synthetic `"valid"` fixtures. Both suites were green;
the integration was never exercised end-to-end.

## 2. State semantics (authoritative)

`row_bounds_state` describes the *shape and validity* of the
`row_bounds` evidence object emitted by the producer:

| state      | meaning                                                        | retrievable? |
|------------|----------------------------------------------------------------|--------------|
| `absent`   | neither `row_start` nor `row_end_exclusive` present            | NO           |
| `null`     | both bound keys present with explicit null values              | NO           |
| `partial`  | exactly one bound present                                      | NO           |
| `present`  | both bounds present; producer-side consistency checks passed*  | YES (3G.4.7) |
| `invalid`  | bounds present but malformed (null / non-integer / bad order)  | NO           |
| `valid`    | forward-compatible alias for the same validated evidence;      | YES (3G.4.7) |
|            | no v3.2.x producer emits it                                    |              |

\* `present` may coexist with `coverage_ok=False` (problems
recorded elsewhere); the consumer gate requires
`coverage_ok=True` **and** `row_bounds_valid=True` **and**
`coverage_basis="sample_count_and_row_span"` **and**
`row_index_basis="parsed_row_index"` **and**
`row_index_basis_valid=True`, all literal `True`. The state
literal alone is never sufficient.

## 3. The 3G.4.7 contract

`consumer_3g4_7.py` — `FoundationPackageRowBoundsFix`,
`CONSUMER_REVISION = "3g.4.7-rowbounds-fix"`,
`PACKAGE_CONTRACT_SUCCESSOR = "3g.4.7"`,
`ACCEPTED_BOUNDS_STATES = ("present", "valid")`.

The remediated `_coverage_retrieval_gate_strict` accepts
`row_bounds_state ∈ {"present", "valid"}` **only** when every
other literal check passes. All other behavior is inherited
unchanged from `consumer.py` (3G.4.6 dispatch):

- verdict gates (ADMISSIBLE / CONDITIONAL+ack / INADMISSIBLE /
  BLOCKED / RESTRICTION_REQUIRED) — unchanged, enforced before
  any row is read;
- identity checks (record key ↔ passport ↔ segment ↔ member
  label ↔ device) — unchanged;
- source identity: `SOURCE_POINTERS.json` per-subject artifact
  name + expected SHA-256 — unchanged;
- source SHA-256 verification before row extraction — unchanged;
- temporal ordering and row-span consistency
  (`end_exclusive − start == sample_count`) — unchanged;
- fail-closed: any missing/inconsistent field → typed
  `RETRIEVAL_ERROR`, never partial data.

`"present"` is accepted **only** under the v3.2.2 producer
contract. A hypothetical future producer emitting different
state semantics must be dispatched to a new consumer revision —
this module does not generalize the vocabulary.

## 4. Compatibility guarantees

- 3G.4.6 package bytes: untouched (manifest sha256
  `f724a1dc…` re-verified).
- `consumer.py` (original): untouched; still denies all
  v3.2.2 records (`test_original_consumer_still_denies`).
- `consumer_3g4_7.py` is opt-in via `open_rowbounds_fixed()`;
  `FoundationPackage.open()` behavior is unchanged.
- Older package versions dispatch through the original
  consumer paths; no dispatch table was modified.

## 5. Evidence

- `structural_validation_3g47.json`: the remediated gate was
  applied to **all 159,255** producer-emitted
  `sample_coverage` records in `corpus_views_v3_2_2.json`
  (31,851 records × 5 use cases). Every record presents the
  uniform validated signature
  `(present, sample_count_and_row_span, coverage_ok=True,
  row_bounds_valid=True)` → **159,255/159,255 PASS**.
- `retrieval_proof_7a1.json` (re-run under the final module):
  **303/303** records retrieved through the consumer and
  verified field-for-field against independently extracted
  source rows; 303/303 deterministic; all prohibition cases
  denied. Coverage: 8 subjects × 3 devices × 8 classes.
- `tests/test_3g47_row_bounds.py`: **32/32 pass**, including
  gate unit tests (every non-validated state and every
  non-literal flag denied), acknowledgement enforcement,
  INADMISSIBLE/BLOCKED denials, original-consumer denial,
  `SOURCE_UNAVAILABLE`, `SOURCE_HASH_MISMATCH` (pointer
  diagnostic verified), and no-source-dirs denial.
- Regression: 98 pre-existing consumer tests pass unchanged
  (verified in 7A.1; consumer.py hash unchanged since).

## 6. What this does NOT claim

- The package as a whole has not been independently audited;
  only the row-bounds contract surface was exercised.
- `"present"` acceptance is justified by the producer's own
  consistency checks plus the consumer's independent
  verification of source SHA-256, row span, sample count and
  temporal ordering at retrieval time — the state literal is
  not trusted on its own.
- Reconstruction through the consumer is now demonstrated for
  PAMAP2 v3.2.2 records; other corpora using different
  producer versions require their own contract verification.
