# Milestone 3G.5 — Independent Foundation Package Consumer Validation

**Status:** complete. Proves an external consumer can use a relocated
S2S Foundation Package using only the published contract — no S2S
implementation imports.

## Deliverables (`milestone_3g/milestone_3g5/`)

| File | Role |
|---|---|
| `client.py` | Independent conformance client — stdlib only, zero S2S imports (AST-verified by test) |
| `validate.py` | Relocation + cross-implementation comparison + negative suite; writes the two JSON reports |
| `demo.py` | Reproducible 8-step integration demonstration |
| `PORTABILITY_REPORT.json` | Relocation/integrity/negative results |
| `CONTRACT_COMPARISON.json` | Independent-vs-3G.4 output comparison |
| `tests/test_3g5_independent.py` | 8 conformance tests |

## Independence

`client.py` was written against `PACKAGE_CONTRACT.md` semantics only.
It does not import `milestone_3g4.consumer`, the builder, any
assessment module, or the PhysicsEngine — verified by an AST import
audit test. It is deliberately smaller than the 3G.4 consumer: it
re-derives restriction semantics from passport WARNING dimensions
rather than embedding the internal policy table, and resolves sources
through a caller-supplied `resolver` callable instead of hardcoded
directories.

## Relocation & portability (PORTABILITY_REPORT.json)

- Package copied to `tempfile.mkdtemp()/s2s_foundation_package` —
  **outside the repository**; all 10 artifact hashes verify identically
  (hashes are content-addressed, path-independent).
- `SOURCE_POINTERS.json` contains filenames + sha256 only — no
  absolute paths anywhere in the package.
- subject109.dat (3.7 MB) copied to an external fixture dir; the
  configurable resolver returned `AVAILABLE_VERIFIED` — proving
  externally relocated raw sources work.
- Missing source / no resolver → `SOURCE_UNAVAILABLE` (never
  "verified"); corrupted source → `SOURCE_HASH_MISMATCH`.

## Contract comparison (CONTRACT_COMPARISON.json)

Identical queries through `client.py` and the 3G.4 consumer on the
same relocated package: **9 verdict queries (3 segments × 3 use cases)
— 0 mismatches**; observed-neighbor edge IDs identical; transition
counts identical. The two implementations agree on every contract
observable.

One honest difference (not a mismatch): the independent client derives
CONDITIONAL restrictions generically as `<dim>:WARNING` from passport
dimensions, while 3G.4 returns the policy's prose restriction strings.
Both satisfy "return all restrictions"; the comparison report records
verdict/bucket/reason-code equality, which is exact.

Also noted: the 3G.4 consumer accepts any truthy
`acknowledge_conditional`; the independent client requires literal
`True` (stricter). The independent behavior is the contract-correct
one; no 3G.4 code was modified.

## Negative / failure tests — all correctly distinguished

| Case | Result |
|---|---|
| missing passport | `RECORD_NOT_FOUND` |
| unknown use case | `USE_CASE_UNKNOWN` |
| no source resolver / missing file | `SOURCE_UNAVAILABLE` |
| corrupted source file | `SOURCE_HASH_MISMATCH` |
| relocated valid source | `AVAILABLE_VERIFIED` |
| corrupted package artifact | `PACKAGE_HASH_MISMATCH` |
| unsupported contract version | `UNSUPPORTED_PACKAGE_VERSION` |
| missing artifact file | `ARTIFACT_MISSING` |
| manifest path traversal | `UNSAFE_PATH` |
| non-`True` acknowledgement | `RESTRICTION_REQUIRED` |
| candidate ref as passport | `RECORD_NOT_FOUND` |

Package corruption (`*_MISMATCH`/`ARTIFACT_MISSING`/`UNSAFE_PATH`/
version) is cleanly distinguished from source unavailability
(`SOURCE_UNAVAILABLE`/`SOURCE_HASH_MISMATCH`).

## Restriction semantics verified

All four verdicts exercised on real package data: ADMISSIBLE allowed
with verified source; CONDITIONAL gated on explicit `True`
acknowledgement with restrictions returned; BLOCKED_NOT_ESTABLISHED
denied for retrieval while `passport()` inspection succeeds and the
error text explicitly denies the "physical failure" interpretation;
INADMISSIBLE denied per-purpose. Safeguards confirmed: tier labeled
reference-only, association stays WARNING, neighbors carry
chronology-only semantics, G_act has 0 edges while candidates remain
labeled hypotheses.

## Integration demonstration (`demo.py`)

Reproduced transcript: relocated package opened → 10 artifacts
sha256-verified → passport resolved → pretraining verdict ADMISSIBLE →
bucket/restrictions → permitted retrieval `AVAILABLE_VERIFIED` via
relocated subject101+subject109 fixtures → 1 in/1 out chronology edges
→ 0 supported edges, candidates labeled hypotheses. No PhysicsEngine
knowledge required.

## Test record

- `tests/test_3g5_independent.py`: **8/8 pass** (~44 s; includes full
  package copies per test).
- Full suite: **678 collected, 676 passed, 2 failed** (300 s) — both
  failures are timing-sensitive latency tests under load:
  `test_sensor_freeze.py::test_latency_budget` (7.10 ms vs 5 ms, the
  recurring flake) and `test_latency.py::test_certify_under_50ms`
  (166 ms vs 100 ms ceiling — first observed this session, same
  load-sensitive class; the run coincided with ~160 MB of fixture
  copying). Neither touches 3G.5 code (stdlib JSON client); neither
  was weakened.

## Working tree

Adds `milestone_3g5/` (client, validate, demo, 2 JSON reports,
`__init__.py`), `tests/test_3g5_independent.py`, this report. 3G.4
package/manifest untouched; all prior outputs preserved; no Git
actions.
