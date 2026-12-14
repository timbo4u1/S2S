# S2S Audit Correction 2A — Passport↔Source Provenance Binding

**Status:** COMPLETE
**Scope:** `milestone_3g3/runner3g3p4.py::_enrich_passports_temporal`
(+ minimum runner integration for manifest provenance)
**Date basis:** post-Correction-2 unified G_obs; post-Correction-1D
sealed SourceVerifier. No evidence-gate, classifier, or schema changes.

---

## 1. Motivation

The independent PAMAP2 provenance audit
(`~/S2S_data/pamap2` fingerprinting vs `outputs/v2/passports_v2.jsonl.gz`)
established that all nine raw subject files are present, parse cleanly,
and are **byte-identical** to the sources recorded in the historical
passports (SHA-256, `n_rows_valid`, `n_rows_dropped_malformed`, and
artifact basename all match for all 9 participants; subject101 has
exactly one dropped malformed row).

However, `_enrich_passports_temporal` matched passports to loaded
`SubjectData` **only** by `scope.participant == subject_id`. It never
verified `source.sha256`, `source.artifact`, or row counts before
deriving `source_row_*` spans and anomaly counts. A substituted or
relocated dataset would have silently produced temporal evidence bound
to the wrong bytes while still reporting `concrete` provenance.

Correction 2A closes that gap. **No current-data mismatch existed** —
this is latent-defect hardening, verified against the real dataset.

## 2. Implementation changes

All in `experiments/cross_embodiment/milestone_3g/milestone_3g3/runner3g3p4.py`:

- **`PassportProvenanceError(ValueError)`** — typed error carrying a
  `failures` list of `{index, participant, failures:[{field, expected,
  observed}]}`. No raw sensor values; expected/observed metadata only.
- **`_load_subjects_verified(data_dir)`** — loads every `subject*.dat`
  once via the unchanged strict parser; rejects duplicate `subject_id`
  and enforces the parser accounting invariant
  `n_source_rows == n_rows_valid + n_rows_dropped_malformed`.
- **`_passport_provenance_failures(p, sd)`** — per-passport checks
  (below).
- **`_subject_source_identities(sds)`** — manifest-safe per-subject
  records: participant, artifact **basename**, SHA-256, source/valid/
  dropped row counts, parser identity, `spec.SPEC_VERSION`. No absolute
  paths, no sensor data.
- **`_enrich_passports_temporal`** — now returns
  `(enriched_passports, subject_sources)`. ALL passports are validated
  against ALL loaded subjects **before any enrichment is applied**;
  any failure raises `PassportProvenanceError` and no partially
  enriched set is ever returned. `run()` propagates the exception
  before any `outputs/v4` file is written (only the pre-existing
  `mkdir` runs first).
- **Manifest** — `inputs.temporal_evidence_sources` added (9 records);
  `inputs.v2_passports_sha256` preserved unchanged.

## 3. Provenance checks enforced

Per passport, before `window_source_rows`/`assess_window_temporal`:

| Check | Rule |
|---|---|
| Participant→file | `scope.participant` must resolve to a loaded `subject_id`; missing file = failure (previously silent pass-through) |
| `source.artifact` | must equal `Path(sd.path).name` (basename; absolute `artifact_path` intentionally not compared — machine-dependent) |
| `source.sha256` | must be a valid 64-char hex string AND equal `sd.sha256` (case-insensitive compare; missing/malformed rejected) |
| `source.n_rows_valid` | exact int equality with `sd.n_rows_valid`; missing ≠ 0 |
| `source.n_rows_dropped_malformed` | exact int equality; missing ≠ 0 |
| `source.n_source_rows` | validated when present (historical passports omit it); expected = valid + dropped |
| `segment.row_index_basis` | must be `"parsed_row_index"` if present; **absent accepted** as the documented historical 3g.1/3g.2 parsed-array basis (see §8) |
| `segment.row_start` | integer ≥ 0 |
| `segment.row_end_exclusive` | integer > `row_start` and ≤ `sd.n_rows_valid` |
| `segment.n_samples` | must equal `row_end_exclusive − row_start` |

Parsed-row offsets still feed `pamap2.window_source_rows(sd, s, e)` —
source-row mapping semantics unchanged.

## 4. Raw source fingerprints (verified this session)

`pamap2.load_subject` + `file_sha256`, strict 54-column parser:

| participant | artifact | SHA-256 | src rows | valid | dropped |
|---|---|---|---|---|---|
| subject101 | subject101.dat | `4381cbfbfaa5edf40baa1da3bf857e2bd5d5018fac497e08239c75d7bbe1b2f9` | 223,188 | 223,187 | 1 (wrong_field_count) |
| subject102 | subject102.dat | `468f3c6ba3e6e961f383783665265afbcddbbd33a3a84bba0386b7d0d4e3c632` | 447,000 | 447,000 | 0 |
| subject103 | subject103.dat | `5be64631d085e3efc700728395516da3512ff9de17dab30d253508441a98d3f0` | 252,833 | 252,833 | 0 |
| subject104 | subject104.dat | `7eb272213cbfe11d9e466a2163b6c9c2ed8d2542fc6f08283fd1bf222cac8994` | 329,576 | 329,576 | 0 |
| subject105 | subject105.dat | `7837cfede57fe45ec20d553c6c2b0c498ab324daae23bfd202c0ffea9f71a7f6` | 374,783 | 374,783 | 0 |
| subject106 | subject106.dat | `0da1dda3fa56d75d6413fc9198949d3ebc2102d77574cb5fe0739674687609f2` | 361,817 | 361,817 | 0 |
| subject107 | subject107.dat | `a02195e9599eb249f79103912d27eb4f62d8a0f59e4763b0dd8250fee5f3f020` | 313,599 | 313,599 | 0 |
| subject108 | subject108.dat | `81ce6b21b9c1e01dc02099c4f9387699547b08b28b387d09a56e0cb0a8af22fc` | 408,031 | 408,031 | 0 |
| subject109 | subject109.dat | `5109d5cd8334769566b4ae602adf3e5f4bb7b9ee8ca678f0c481d333114b07c7` | 8,477 | 8,477 | 0 |

All nine `n_source_rows == n_rows_valid + n_rows_dropped_malformed`.

## 5. Passport↔source matching (31,851 passports)

Every passport in `outputs/v2/passports_v2.jsonl.gz` passed all
provenance checks against its recorded source — zero failures, zero
missing files, zero ambiguous mappings. The full-corpus enrichment ran
inside the production `run()` (see §7).

## 6. Tests added — `tests/test_3g_correction2a.py` (20 tests)

Covers all 17 required cases plus three extras (inverted window,
absent-`row_index_basis` acceptance, correct optional
`n_source_rows`):

- matching provenance enriches + manifest identity record +
  original passport untouched;
- wrong artifact basename, wrong-but-valid-hex SHA, missing SHA,
  malformed SHA variants (`"not-a-sha"`, 63 chars, non-hex, int, null);
- wrong `n_rows_valid`, wrong `n_rows_dropped_malformed`,
  `n_source_rows` mismatch and correct-value acceptance;
- missing participant file, duplicate `subject_id`;
- negative `row_start`, `row_end` beyond valid rows, inverted window,
  wrong `row_index_basis`, `n_samples` mismatch;
- subject101-style dropped-row accounting
  (`dropped_rows_inside_span=1`, `consecutive_source_rows=False`,
  correct inclusive source-row span);
- provenance failure ⇒ `run()` raises before any `outputs/v4` file is
  produced (monkeypatched OUT_V2/OUT_V4, empty output dir asserted);
- real-data regression: all 31,851 passports × 9 subjects pass
  (skipped only if `~/S2S_data/pamap2` absent).

**Result: 20/20 passed in 42.82s** (Python 3.9.6, pytest 8.4.2).

## 7. Regression & production results

Runtime: `/Library/Developer/CommandLineTools/usr/bin/python3`
(Python 3.9.6), pytest 8.4.2. All figures are session transcripts of
commands actually executed (exit 0); no persisted per-test logs.

| Suite | Command | Result |
|---|---|---|
| Correction 2A | `pytest tests/test_3g_correction2a.py -x -q` | **20/20** (42.8s) |
| Corr2+P4+P2+3G.3 | `pytest test_3g_correction2 test_3g_hardening_p4 test_3g3_graphs test_3g_hardening_p2 -x -q` | **145/145** (51.6s) |
| 3G.4/3G.5/P1/P3/passports | `pytest test_3g4_package test_3g5_independent test_3g_hardening_p1 test_3g_hardening_p3 test_3g_passport test_3g2_passport -x -q` | **131/131** (444.2s, 1 pre-existing urllib3 warning) |
| **Full suite** | `pytest tests/ -q` | **892 passed / 0 failed / 0 skipped** (784.4s = 13m04s; same 14 pre-existing numpy/urllib3 warnings; 892 = 872 prior + 20 new 2A tests) |

### PAMAP2 production re-run (`runner3g3p4.py`, real dataset)

```
[3g.3p4] G_obs v2: 28357 nodes, 25575 edges
[3g.3p4] candidates v2: 15013 {'BLOCKED_NOT_ESTABLISHED': 15013};
         G_act v2 edges: 0
```

- G_obs: **28,357 nodes / 25,575 edges** — unchanged.
- Adjacency: **22,829 contiguous + 2,746 across-gap** — unchanged.
- Candidates: **15,013, all BLOCKED**; G_act: **0 edges** — unchanged.
- Edge-level: all 25,575 edge_ids common with v3 outputs, **0
  reclassifications** (same pairs as Correction 2).
- Manifest: all output hashes re-verified; `temporal_evidence_sources`
  records all 9 subjects; `v2_passports_sha256` unchanged.

### Byte-level output comparison vs pre-2A v4

The pre-2A `reproducibility_manifest_v4.json` (preserved in
`S2S_AUDIT_CORRECTION_2.zip`) was compared against the regenerated
manifest:

- `g_obs_meta`, `g_act`, `views`, `transition_report` JSONs:
  **hash-identical**.
- `observed_sequence_nodes/edges`, `action_transition_candidates`
  `.jsonl.gz`: container hashes differ **only** because `gzip.open`
  embeds the current time in the gzip header; **decompressed content
  verified byte-identical** against the archived pre-2A files.
- Net: Correction 2A changed **no graph semantics and no record
  content** — it added validation gating and manifest provenance only.

## 8. Documented deviation: `row_index_basis` absence

The task specifies requiring `segment.row_index_basis ==
"parsed_row_index"`. Inspection showed historical 3g.1/3g.2 passports
(**all 31,851**) predate the field — it is emitted only by the current
`passport.py` builder (`passport.py:55-60`), while v2 passports derive
from v1 via `harden.harden_all` untouched. Rejecting absent basis
would fail every real passport and make §6 reproduction impossible.

Resolution: **absent ⇒ accepted as the historical parsed-row basis**
(the semantics `row_start`/`row_end_exclusive` have always had —
validated by the Phase-2 audit producing zero flips); **any present
non-`parsed_row_index` value ⇒ rejected**. Enriched copies record
`row_index_basis: "parsed_row_index"` explicitly. This preserves the
check's purpose (preventing source-row offsets being misread as
parsed-array offsets) without breaking historical data.

## 9. Remaining limitations

- Provenance binding is enforced **at enrichment time only**. The v2
  passport files themselves remain unsigned caller-trusted artifacts;
  a forged passport with self-consistent fabricated `source` fields
  and a matching planted `.dat` would still pass (same trust boundary
  as Correction 1D: no sandbox against in-process hostile code).
- `artifact_path` is intentionally not compared (machine-dependent);
  binding is basename + SHA-256 + row counts.
- The duplicate-`subject_id` guard is defensive: `subject_id` is the
  file stem, so duplicates cannot arise from a single directory in
  practice; the check covers injected/duplicated path lists.
- `n_source_rows` remains absent from historical passport `source`
  blocks; expected value is derived as valid + dropped.
- gzip container bytes are non-deterministic (header MTIME); content
  is deterministic — manifest hashes therefore differ run-to-run for
  `.jsonl.gz` outputs while decompressed records are identical.

## 10. Git state

Before/after: branch `feat/cross-embodiment-mmfit-3f2b` @ `07bf577f`.
Porcelain entries **91 → 92**: the single new entry is
`tests/test_3g_correction2a.py`; `runner3g3p4.py` was already
untracked (`??`), so its modification adds no new porcelain line.
Sole tracked modification remains
`milestone_3f2a/verification/training_readiness_matrix.json`.
Regenerated `outputs/v4/*` are untracked generated artifacts.
No staging, commits, pushes, branch changes, or destructive ops.
Full suite completed: **892 passed, 0 failed, 0 skipped**.
