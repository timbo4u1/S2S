# S2S Foundation Package — Consumer Contract (`3g.4.2`)

Self-describing bundle produced by the milestone_3g4 builders from
3G.2/3G.3/selection artifacts. Raw source data is **external** —
`SOURCE_POINTERS.json` carries filename + sha256 only;
`provenance/source_row_maps_v1.json` carries the deterministic
original-source-row mapping.

`3g.4.0` and `3g.4.1` packages remain readable unchanged (see
Versioning). `3g.4.2` is an **additive** contract: it ships the
approved selection policy `3g.2.selection.v3.2.2` artifact plus a
hash-pinned passport record-key index, and adds record-key-keyed,
member-level APIs. Legacy `segment_id` access keeps working when the
ID uniquely identifies one passport; ambiguous IDs raise a typed
error instead of picking a record arbitrarily.

## Layout (3g.4.2 package)

```
manifest.json                     package_contract_version 3g.4.2,
                                  artifacts (path/sha256/schema/
                                  n_records — 15 entries), semantics,
                                  known_limitations
SOURCE_POINTERS.json              hash-pinned artifact; per-subject
                                  raw-file sha256 pointers
                                  (schema 3g.4.0/source_pointers_v1)
provenance/source_row_maps_v1.json
                                  hash-pinned artifact; per-subject
                                  dropped source_row_index lists,
                                  counts, source sha256, exact
                                  parsed->source row mapping rule
                                  (schema 3g.4.1/source_row_map_v1)
passports/passports_v2.jsonl.gz   Evidence Passport schema 3g.2.0
                                  (sanitized export; byte content
                                  differs from the internal artifact
                                  — see record index)
passports/passport_record_index_v1.jsonl.gz
                                  hash-pinned artifact; schema
                                  3g.4.2/passport_record_index_v1.
                                  One entry per passport occurrence,
                                  in ordinal order, binding
                                  record_key <-> passport_ordinal
views/corpus_views_v2.json        legacy selection policy
                                  3g.2.selection.v1 — compatibility
                                  artifact only, NOT reinterpreted
                                  under v3.2.2 semantics
views/corpus_views_v3_2_2.json    selection policy
                                  3g.2.selection.v3.2.2 — complete
                                  approved artifact (694,309,141
                                  bytes, sha256 f63dc2b1…51f2b)
manifests/reproducibility_manifest_v4.json
                                  selection-input manifest
                                  (schema manifest_v4)
manifests/reproducibility_manifest_v{2,3}.json
                                  earlier manifests retained
graphs/observed_sequence_*_v1.*   G_obs, spec 3g.3.0
graphs/action_transition_*_v1.*   candidates + G_act, spec 3g.3.0
reports/*_v1.json                 gap + transition reports
```

## Stable identifiers

- segment (legacy): `pamap2:<subject>:<device>:w<idx>` — unique per
  passport only when no duplicates exist.
- record_key (v3.2.2): the selection layer's occurrence-level
  identifier, e.g. `record:v1:<content-hash>:<ordinal>` /
  `sid:v1:<base64>` forms as emitted by
  `selection._passport_segment_meta_v3_2_2`. Every passport occurrence
  has exactly one record_key; byte-identical duplicates, conflicting
  segment_ids and invalid/missing segment_ids all remain distinct.
  `segment_id` is **never** used as a unique dictionary key.
- observed edge: `oe:<src>-><dst>`; candidate: `cand:oe:<src>-><dst>`
- gap node: `gap:<subject>:<device>:w<a>-w<b>`
- view refs: `tw:<subject>:w<idx>`, `bundle:<subject>:w<idx>`
- source rows: `source_row_index` = 0-based ordinal of the record
  line in the original file (every line counted, incl. dropped);
  `parsed_row_index` = position in the post-filter arrays. They are
  never interchangeable. record_key is likewise never a substitute
  for edge IDs, source-row IDs or source-pointer identifiers.

## Record-key index (`3g.4.2/passport_record_index_v1`)

`passports/passport_record_index_v1.jsonl.gz` is a deterministic,
hash-pinned JSONL artifact with exactly one entry per passport
occurrence (n_records = passport count = 31,851). Entries preserve:

- `record_key` — the v3.2.2 occurrence identifier
- `passport_ordinal` — zero-based ordinal into
  `passports_v2.jsonl.gz` (the binding target)
- `segment_id` + `segment_id_kind`/`segment_id_type`/
  `segment_id_status`/`segment_id_input` — original value including
  invalid or missing states
- `content_hash` — the v3.2.2 artifact's per-occurrence content hash
- `record_index` — occurrence ordinal within identical content

Generation uses the existing v3.2.2 implementation
(`selection._passport_segment_meta_v3_2_2`); the builder fails closed
on count mismatch, duplicate keys, non-contiguous ordinals, or any
divergence from `device_window.record_references`. The source
passport artifact is never modified.

## Semantics consumers MUST preserve

- `BLOCKED_NOT_ESTABLISHED` = mandatory evidence NOT_ASSESSED — an
  evidence-coverage statement, **not** physical failure.
- Engine tier (`engine_tier_reference`) is descriptive reference only.
- `CONDITIONAL` records carry structured per-dimension restrictions;
  unrestricted use violates the contract.
- WARNING timestamp association ≠ synchronization.
- G_obs edges = chronology only; candidates ≠ supported edges;
  G_act = SUPPORTED transitions only (empty for PAMAP2).
- No universal quality score exists; do not synthesize one silently.
- Selection policy v3.2.2 semantics: a selected/conditional **group**
  does not automatically authorize every member passport. Member
  authorization is per-record (see below).

## Integrity state

`open(verify=True)` (default) re-hashes every manifest artifact —
including the 694 MB v3.2.2 view artifact and the record-key index.
`open(verify=False)` permits **diagnostic inspection only**: every
inspection result carries `package_integrity: "UNVERIFIED"`, and all
data retrieval raises `PACKAGE_UNVERIFIED` until
`verify_integrity()` succeeds.

Artifact paths are validated on every access: absolute paths, `..`
traversal, symlink components and resolutions outside the package
root are rejected (`UNSAFE_PATH`). `SOURCE_POINTERS.json` locators
must be bare filenames; symlinked source candidates are rejected.

Passport exports are sanitized: local absolute filesystem paths are
replaced by artifact basenames; `source.artifact`, `sha256` and all
segment references are retained. The 3G.1/3G.2 source artifacts are
never modified.

## Acknowledgement contract (normative)

`acknowledge_conditional` must be the **literal Boolean `True`**.
`"true"`, `1`, `"yes"`, arbitrary objects, `None` and a missing value
are all rejected with `RESTRICTION_REQUIRED` whenever the verdict or
the governing selection bucket is `CONDITIONAL`/`conditional`.
Both the reference consumer and the independent client implement
identical semantics.

## Restrictions (policy-driven, structured)

Restrictions are derived from the **declared use-case policy**: only
dimensions listed in the verdict's `gating_dimensions` (the mandatory
set) at status `WARNING` produce restrictions under a `CONDITIONAL`
verdict. Optional-dimension WARNINGs remain visible in the evidence
record but do not restrict an otherwise admissible decision.

v3.2.2 publishes restrictions at two levels, both surfaced by the
consumers:

- **device-window** `conditional_restrictions` keyed by `record_key`
- **temporal-window / bundle** `conditional_restrictions` keyed by
  the group reference (`tw:`/`bundle:` id)

Restrictions are never derived from optional dimensions, never
dropped because a member is namespaced by record_key, and an
acknowledgement of a parent group never silently authorizes an
unrelated member.

Each restriction is a structured object:

```json
{"use_case": "...", "dimension": "...", "status": "WARNING",
 "scope": "mandatory", "reason_codes": ["DIM:<dim>:WARNING", ...],
 "restriction": "<contract restriction text>"}
```

## Member-level authorization (`permitted_training_member`)

`permitted_training_member(record_key, use_case, granularity,
acknowledge_conditional=None)` returns a structured result
distinguishing: record_key, evidence verdict, group-level selection
bucket, member label/role, member verdict, member qualification,
coverage basis, restrictions, and exact retrievability.

- `granularity="device_window"`: authorization follows the record's
  own evidence verdict + device-window bucket.
- `granularity="temporal_window"`: additionally requires the member
  verdict inside `temporal_window.member_verdicts`.
- `granularity="multi_device_bundle"` (default): enforces
  `completeness.complete`, `required_members` presence and per-member
  diagnostics (`eligible`, `segment_id_unambiguous`,
  `sample_coverage.coverage_ok`). Optional/unexpected members are
  **not** promoted to required.
- Single-device minimum-member profiles: the member label must appear
  in `completeness.qualifying_members` **and** the record_key must
  appear in that label's `member_record_keys`; otherwise
  `MEMBER_NOT_QUALIFYING`.
- A non-qualifying or blocked member is denied even when its parent
  group is selected (`GROUP_NOT_SELECTED`, `MEMBER_VERDICT_*`,
  `MEMBER_NOT_QUALIFYING`, `MEMBER_NOT_REQUIRED`, `MEMBER_NOT_VALID`,
  `GROUP_INCOMPLETE`).
- Conditional evidence verdicts, CONDITIONAL member verdicts and
  `conditional` group buckets all set `needs_ack`; denial is
  `RESTRICTION_REQUIRED` unless `acknowledge_conditional is True`.

Policy denials are returned as data (`authorized: false`,
`denial_code`), not exceptions; lookup/integrity failures raise typed
errors.

## Coverage and exact retrieval semantics (v3.2.2)

The v3.2.2 layer distinguishes `coverage_basis`:

| basis | meaning |
|---|---|
| `sample_count_only` | valid sample count; row bounds unavailable |
| `sample_count_and_row_span` | sample count + validated row span |
| `invalid` | coverage evidence invalid |

Carried fields (never lossily converted): `coverage_basis`,
`coverage_ok`, `row_bounds_state`, `row_bounds`, `row_bounds_valid`,
`row_index_basis`, `row_index_basis_present`,
`row_index_basis_valid`, `sample_coverage`,
`coverage_valid_members`, `qualifying_members`,
`member_coverage_summary`.

- `coverage_ok=True` does **not** imply validated row bounds.
- `row_bounds_valid=None` (unknown) is preserved distinctly from
  `True`.
- Exact source-row retrieval requires
  `coverage_basis == "sample_count_and_row_span"` with valid row-span
  evidence and a supported row-index basis
  (`row_index_basis_valid is not False`,
  `row_bounds_valid is not False`).
- `sample_count_only` returns `RETRIEVAL_ERROR` code
  `ROW_SPAN_UNAVAILABLE` — never a fabricated or approximate row
  range. `invalid` basis → `COVERAGE_INVALID`; invalid row bounds →
  `ROW_BOUNDS_INVALID`; unsupported row-index basis →
  `ROW_INDEX_BASIS_UNSUPPORTED`.
- `retrieve_record(record_key, ...)` applies the verdict gate plus
  the coverage gate; `retrieve_segment(segment_id, ...)` on a 3g.4.2
  package resolves the unique record_key and applies the same gates.

The ~694 MB v3.2.2 view artifact is **lazy-loaded**: consumers keep it
out of memory until the first v3.2.2 query (measured ≈7 s parse,
≈2.4 GB peak RSS on the reference implementation). The record-key
index (≈1.7 MB gz) is loaded once and validated against passport
count and `device_window.record_references` before use.

## Retrieval rules (`permitted_data`)

| Verdict | Declared-purpose retrieval |
|---|---|
| ADMISSIBLE | allowed |
| CONDITIONAL | requires `acknowledge_conditional` literal `True`; all restrictions returned |
| BLOCKED_NOT_ESTABLISHED | denied; `passport()` inspection still allowed |
| INADMISSIBLE | denied for that purpose; other purposes unaffected |

Source pointers: `resolve_source_pointer` returns
`AVAILABLE_VERIFIED` only when a consumer-supplied directory contains
the file AND its sha256 matches; otherwise `SOURCE_UNAVAILABLE` or
`SOURCE_HASH_MISMATCH`. Unavailable sources are never "verified".

`permitted_data` resolves the verdict and source pointer — it does
**not** return observation data. Use `retrieve_segment` /
`retrieve_record` for data.

## Exact segment retrieval (`retrieve_segment` / `retrieve_record`)

Steps 1–5 of the 3g.4.1 contract are unchanged (integrity, verdict
gate, parsed-row basis, full-file sha256, exact source-row mapping).
For 3g.4.2 packages the v3.2.2 coverage gate (above) additionally
applies before any row is read.

Result fields include: `segment_id`, `record_key` (3g.4.2 only),
`source_id`, `dataset`, `session`, `participant`, `device`,
`placement`, `stream`, `segment_kind`, `row_index_basis`,
`row_index_basis_inferred`, `parsed_row_start`/
`parsed_row_end_exclusive`, `source_row_start`/
`source_row_end_inclusive`, `source_row_ids`, `parsed_row_indices`,
`sample_count`, `n_samples`, `t_start_s`, `t_end_s`,
`first_timestamp`, `last_timestamp`, `units`, `samples` (per-row
`source_row_index`, `parsed_row_index`, `timestamp_s`, `values`),
`passport_id`, `use_case`, `verdict`, `bucket`, `restrictions`,
`acknowledged`, `source_sha256`, `package_integrity`, `completeness`
(`COMPLETE` only when every referenced row was recovered and
verified).

Typed `RETRIEVAL_ERROR` results (never partial success):
`ROW_INDEX_BASIS_UNSUPPORTED`, `SOURCE_UNAVAILABLE`,
`ROW_MAP_MISSING`, `ROW_BOUNDS`, `ROW_MAP_MISMATCH`,
`SOURCE_ROW_MISSING`, `SOURCE_ROW_MALFORMED`,
`SOURCE_ROW_ORDER_INVALID`, `SAMPLE_COUNT_MISMATCH`,
`TIMESTAMP_ORDER_INVALID`, `SOURCE_PARSE_ERROR`, plus the
v3.2.2 coverage codes `ROW_SPAN_UNAVAILABLE`, `COVERAGE_INVALID`,
`ROW_BOUNDS_INVALID`, `ROW_INDEX_BASIS_UNSUPPORTED`.

## Error codes

`MANIFEST_MISSING`, `MANIFEST_INCOMPLETE`,
`SOURCE_POINTERS_MISSING`, `SOURCE_POINTERS_INVALID`,
`UNSUPPORTED_PACKAGE_VERSION`, `UNSUPPORTED_SCHEMA_VERSION`,
`UNSAFE_PATH`, `ARTIFACT_MISSING`, `PACKAGE_HASH_MISMATCH`,
`PACKAGE_UNVERIFIED`, `RECORD_NOT_FOUND`, `RECORD_KEY_NOT_FOUND`,
`SEGMENT_ID_AMBIGUOUS`, `SEGMENT_ID_INVALID`,
`UNSUPPORTED_SELECTION_POLICY`, `RECORD_INDEX_INVALID`,
`SELECTION_MEMBERSHIP_UNAVAILABLE`, `GRANULARITY_UNKNOWN`,
`USE_CASE_UNKNOWN`, `RESTRICTION_REQUIRED`, `VERDICT_BLOCKED`,
`VERDICT_INADMISSIBLE`, `SOURCE_POINTER_MISSING`,
`SOURCE_POINTER_INVALID`, plus the `RETRIEVAL_ERROR` codes listed
above.

## Versioning

`package_contract_version` allowlist (exact match): `3g.4.0`
(legacy; readable, `retrieve_segment` returns `ROW_MAP_MISSING`),
`3g.4.1` (row-map retrieval), `3g.4.2` (v3.2.2 selection +
record-key index). Artifact schema allowlist (exact match, no prefix
matching):

`3g.2.0`, `3g.2.selection.v1`, `3g.2.selection.v3.2.2`,
`3g.3.0/temporal_nodes_v1`, `3g.3.0/temporal_edges_v1`,
`3g.3.0/action_transition_candidates_v1`,
`3g.3.0/action_transition_graph_v1`, `report_v1`, `manifest_v2`,
`manifest_v3`, `manifest_v4`, `3g.4.0/source_pointers_v1`,
`3g.4.1/source_row_map_v1`, `3g.4.2/passport_record_index_v1`.

Unknown versions are rejected with typed errors; old evidence is
never reinterpreted under new semantics. A legacy package is never
relabelled as v3.2.2: v3.2.2 APIs raise
`UNSUPPORTED_SELECTION_POLICY` on non-3g.4.2 packages.

Passport `3g.2.0`; legacy policy `3g.2.selection.v1`; v3.2.2 policy
`3g.2.selection.v3.2.2`; graphs `3g.3.0`; engine `scoring_version` 2
is descriptive provenance only.

**Enforcement is contractual, not cryptographic.**

---

## Contract `3g.4.3` — fail-closed hardening (Correction 4.1)

`3g.4.3` is additive over `3g.4.2`: same selection policy
`3g.2.selection.v3.2.2`, same artifact set, plus:

- `passports/passport_record_index_v2.jsonl.gz` — schema
  `3g.4.3/passport_record_index_v2`. Identical occurrence binding as
  v1 plus `exported_record_sha256`: canonical-JSON SHA-256 of the
  exact sanitized exported passport record at each ordinal.
  `content_hash` remains the authoritative v3.2.2 selection
  fingerprint — the two hashes are semantically distinct.
- `passports/passports_v2.jsonl.gz` — regenerated with deterministic
  gzip (MTIME=0, level 9, no embedded filename, stable sorted-key
  JSON); identical logical content, reproducible bytes.

Consumers (`consumer.py`, `client.py`) enforce, for `3g.4.3`
packages only (3g.4.0/4.1/4.2 semantics unchanged):

- **Index v2 binding**: every entry's `exported_record_sha256` is
  verified against the ordinal passport record; swapped ordinals,
  altered records, duplicate ordinals/keys and missing rows fail
  closed with `RECORD_INDEX_INVALID`.
- **Strict coverage gate**: exact retrieval requires literal-True
  `coverage_ok`, `row_bounds_valid`, `row_index_basis_valid`,
  `row_bounds_state == "valid"` and
  `row_index_basis == "parsed_row_index"`. Absent/None/unknown/
  truthy non-Boolean values deny with typed codes
  (`COVERAGE_BASIS_MISSING`, `COVERAGE_BASIS_UNKNOWN`,
  `ROW_SPAN_UNAVAILABLE`, `COVERAGE_INVALID`,
  `ROW_BOUNDS_UNAVAILABLE`, `ROW_INDEX_BASIS_UNSUPPORTED`).
- **Fail-closed member authorization** (`_ptm_v343` /
  `permitted_training_member`): missing `member_diagnostics` →
  `MEMBER_DIAGNOSTICS_UNAVAILABLE`; missing `qualifying_members` /
  `required_members` / `member_record_keys` mapping →
  `MEMBER_QUALIFICATION_UNAVAILABLE`; missing/unknown group bucket →
  `SELECTION_MEMBERSHIP_UNAVAILABLE`. `authorized=True` never occurs
  with `member_qualification=None`.
- **Temporal-window qualification**: for `temporal_window`
  granularity the consumer resolves the corresponding bundle
  membership and applies bundle-level completeness rules; absent or
  false qualification denies — no silent `member_verdict_only`.
- **Retrieval classes**: `retrieve_record`/`retrieve_segment` are
  inspection-class (verdict + coverage gates). Training-authorized
  retrieval uses `retrieve_training_record(record_key, use_case,
  granularity, ...)` which requires an explicit granularity
  (`device_window` | `temporal_window` | `multi_device_bundle`),
  runs the identical member authorization, and returns
  `TRAINING_AUTHORIZATION_DENIED` on any denial. Successful results
  carry `restrictions_by_scope` (record + selection).

Literal-Boolean `True` remains the only valid conditional
acknowledgement everywhere.

---

## Contract `3g.4.4` — temporal authorization + strict typing (Correction 4.2)

`3g.4.4` is additive over `3g.4.3`: same artifacts (index v2 schema
`3g.4.3/passport_record_index_v2` unchanged), same selection policy.
Only the authorization semantics tighten; 3g.4.0–3g.4.3 packages keep
their existing behavior.

- **Temporal-window authorization** (`_ptm_v344` /
  `permitted_training_member`): for `temporal_window` granularity
  BOTH the temporal group bucket/restrictions AND the corresponding
  multi-device bundle bucket/restrictions/qualification are enforced.
  A conditional temporal or bundle bucket requires literal-`True`
  acknowledgement; blocked/excluded/missing/unknown buckets deny.
  There is NO use-case exception that skips the bundle bucket.
- **Strict structural typing**: `multi_device_required` must be
  present and `type(value) is bool`; `completeness.complete`,
  `member_diagnostics[*].eligible`,
  `segment_id_unambiguous` and `sample_coverage.coverage_ok` require
  literal `True`; `qualifying_members`/`required_members` must be
  lists of unique labels; `member_record_keys` must map labels to
  lists of unique record-key strings containing the requested key
  exactly once. Malformed evidence denies with
  `STRUCTURAL_FIELD_MISSING` / `STRUCTURAL_TYPE_INVALID`.
- **Member verdict**: must be present, a known verdict, and
  consistent with the passport use-case verdict — else
  `MEMBER_VERDICT_UNAVAILABLE` / `_INVALID` / `_INCONSISTENT`.
- **`exact_row_retrievable`** reuses the strict coverage gate (same
  function as actual retrieval) — never a weaker duplicate check.
- **`restrictions_by_scope`**: every authorization result separates
  `record`, `device_window`, `temporal_window` and
  `multi_device_bundle` restriction lists.
- **`retrieval_class`**: successful inspection retrieval
  (`retrieve_record`/`retrieve_segment`) returns
  `inspection_only` — explicitly NOT a training permission.
  `retrieve_training_record` returns `training_authorized` only
  after member authorization succeeds.

---

## Contract `3g.4.5` — device-window gate + member-reference integrity (Correction 4.3)

`3g.4.5` is additive over `3g.4.4`: identical artifacts (index schema
`3g.4.3/passport_record_index_v2` unchanged). Only authorization
semantics tighten; 3g.4.0–3g.4.4 packages keep their existing
behavior (including the 3g.4.4 device-window non-enforcement, which
is preserved for compatibility, not backported).

Authorization sequence for `permitted_training_member` /
`retrieve_training_record` (`_ptm_v345`):

1. Passport evidence verdict gate (unchanged).
2. **Device-window bucket is ALWAYS enforced first** — for every
   granularity. `selected` proceeds; `conditional` or any non-empty
   device-window restriction requires literal-`True`
   acknowledgement; `blocked_retained`/`excluded` deny
   (`GROUP_NOT_SELECTED`); missing/unknown bucket denies
   (`SELECTION_MEMBERSHIP_UNAVAILABLE`). A selected temporal group or
   bundle can NEVER rehabilitate a denied device window.
3. Group bucket gates per granularity:
   - `device_window`: device-window only.
   - `temporal_window`: device-window + temporal + corresponding
     bundle bucket/restrictions/qualification.
   - `multi_device_bundle`: device-window + bundle bucket/
     restrictions/qualification.
4. Member verdict must be known and consistent with the passport
   verdict.
5. Completeness: `complete is True`, `eligible`/
   `segment_id_unambiguous`/`coverage_ok` literal `True`,
   `multi_device_required` type-is-bool.
6. **Member-reference integrity (both `multi_device_required`
   branches)**: `member_record_keys[label]` must be a list of unique
   record-key strings containing the requested key exactly once;
   `member_diagnostics[label].record_keys` must be a valid unique
   list agreeing EXACTLY with the member mapping; the requested key
   must occur exactly once in both.
7. `_group_rev` (temporal + bundle views) fails closed with
   `SELECTION_MEMBERSHIP_AMBIGUOUS` on duplicate keys within a
   member list, keys shared across labels or groups, diagnostic
   record_keys disagreeing with the authoritative mapping, or
   diagnostics referencing unmapped keys; unknown referenced record
   keys and missing group membership data deny with
   `SELECTION_MEMBERSHIP_UNAVAILABLE`. Record-key→group resolution
   is never first-match arbitrary.
8. `exact_row_retrievable` reuses the strict coverage gate.

Restriction scopes: `restrictions_by_scope` always contains `record`,
`device_window`, `temporal_window` and `multi_device_bundle`. Direct
`multi_device_bundle` authorization reports bundle restrictions under
`multi_device_bundle` (temporal_window stays empty unless a temporal
decision is part of the request). Successful
`retrieve_training_record` preserves all four scopes and adds
`all_restrictions` (record + selection aggregate); inspection
retrieval (`retrieve_record`/`retrieve_segment`) returns
`retrieval_class=inspection_only` — explicitly NOT a training
permission — and `retrieve_training_record` returns
`training_authorized` only after member authorization succeeds AND
rows are actually recovered (success payloads carry no `status`
key; errors are detected via `status=="RETRIEVAL_ERROR"`).

## Contract `3g.4.6` — bucket-partition integrity (Correction 4.4)

`3g.4.6` is additive over `3g.4.5`: byte-identical artifacts (index
schema `3g.4.3/passport_record_index_v2` unchanged, same selection
artifact `3g.2.selection.v3.2.2`). Only authorization semantics
tighten: **every record key and every group id must have EXACTLY
ONE authoritative selection-bucket assignment** before any
authorization decision. 3g.4.0–3g.4.5 packages keep their existing
bucket-resolution semantics (including last-write-wins reverse maps);
the strict validators are NOT backported.

### Device-window partition (`_dw_bucket_rev_strict`, v3.4.6 only)

For each use case, `device_window.views[uc]` must satisfy ALL of:

1. `buckets` is a mapping.
2. Every bucket label is one of `selected`, `conditional`,
   `blocked_retained`, `excluded` (exact match — unknown labels fail).
3. Every bucket block is a mapping with an `ids` **list**.
4. Every id is a non-empty string.
5. No id repeats within a bucket.
6. No id occurs in more than one bucket (cross-bucket duplicates are
   `SELECTION_MEMBERSHIP_AMBIGUOUS` regardless of listing order —
   the previous `rev[key] = bucket` last-write-wins overwrite is
   closed).
7. Every bucket id exists in the authoritative record index.
8. Every authoritative record key appears EXACTLY ONCE across all
   device-window buckets (missing or unknown -> `UNAVAILABLE`).

`conditional_restrictions` must be a mapping whose keys are
record keys WITH device-window membership and whose values are
lists of strings; orphaned or malformed restriction entries fail
closed rather than being silently dropped.

### Group partitions (`_group_rev`, v3.4.6 branch)

For `temporal_window` (`member_verdicts`) and `multi_device_bundle`
(`bundle_members`), the same invariants hold at group granularity:
`groups_key` and `buckets` are mappings; labels recognized; blocks
carry `ids` lists of non-empty unique strings; no group id in
multiple buckets (`AMBIGUOUS`); every bucket group id exists in the
authority mapping; every authority group id appears exactly once;
no group is silently treated as selected when its bucket is absent.
Group `conditional_restrictions` must reference known group ids with
list-of-string values.

### Error codes

- `SELECTION_MEMBERSHIP_AMBIGUOUS` — duplicate id within a bucket or
  conflicting assignments across buckets (record keys or group ids).
- `SELECTION_MEMBERSHIP_UNAVAILABLE` — missing/unknown/malformed
  buckets, ids, membership maps, or restriction entries.

Both `consumer.py` (`PackageError`) and the stdlib-only
`client.py` (`ContractError`) implement the validators independently.

### Validation and caching order

For every authorization: package integrity -> authoritative record
key -> complete device-window partition validation -> record's dw
bucket -> applicable temporal/bundle partition validation -> group
resolution -> the unchanged 3g.4.5 evidence/member/coverage gates ->
restriction acknowledgement. A partition collision terminates
authorization before any training retrieval; partially validated
maps are never cached — only fully validated partitions enter
`_dw_rev`/`_sel_rev`, tied to the immutable artifact data and the
open package handle. In `retrieve_training_record`, typed
membership errors on 3g.4.6 surface as authorization-error results
(`error_code` = the typed code) rather than propagating, and
`_retrieve_rows` is never invoked.

### Real-data partition statistics (v3.2.2 artifact, unmodified)

All five use cases pass every invariant: 31,851 authoritative
record keys, each appearing exactly once across device-window
buckets (31,851 bucket references, 0 duplicates, 0 missing, 0
unknown); 10,617 temporal-window groups and 10,617 multi-device
bundle groups, each fully and uniquely bucketed (0 duplicate, 0
missing, 0 unknown references); 0 orphaned restriction keys.

### Compatibility

`SUPPORTED_PACKAGE_VERSIONS` / `EXPECTED_CONTRACT_VERSIONS` gain
exact entry `3g.4.6` (no prefix matching). `_ptm_v345` and earlier
dispatch paths are unchanged; `_ptm_v346` reuses the 3g.4.5 evidence
gates and reaches strictness only through the version-gated
membership resolvers.
