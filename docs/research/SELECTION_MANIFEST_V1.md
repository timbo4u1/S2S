# Compact Selection Manifest v1 (`selection_manifest_v1.csv`)

Derived, hash-pinned, read-only export of the approved selection
artifact so ML training does not re-parse the ~694 MB
`corpus_views_v3_2_2.json` per run. It introduces NO second selection
algorithm — every field is copied from the authoritative views
artifact by `export_selection_manifest_6a.py`, which resolves
decisions through the approved consumer's own record-index path.

## Schema

| column | source |
|---|---|
| `record_key` | views artifact record key |
| `use_case` | views artifact |
| `selection_granularity` | views artifact |
| `bucket_decision` | per-granularity bucket (include/exclude/conditional) |
| `evidence_verdict` | member verdict summary |
| `member_qualification` | qualified member count/flag |
| `failed_warnings` | failed/warned law list per record |
| `coverage_basis` | coverage basis string |
| `conditional_restrictions` | restriction map (JSON cell) |
| `selection_artifact_sha256` | `f63dc2b1…51f2b` (constant, provenance) |
| `package_contract_version` | `3g.4.6` |
| `selection_policy_version` | `3g.2.selection.v3.2.2` |

Exact column list is defined by the exporter; the CSV is a pure
projection — regenerate it from the artifact, never edit it.

## Provenance and agreement

- Exporter: `experiments/cross_embodiment/milestone_3g/
  milestone_3g4/export_selection_manifest_6a.py`
- Output: `/tmp/selection_manifest_v1.csv` (this run):
  477,765 rows, 278 MB, CSV SHA-256
  `82407b45f7624b4b1c6cf3b51694a1074aa0645949018871f95fa91a3229ee94`
- Source artifact SHA-256
  `f63dc2b12bde6f69968160fb0dc75b3dcc1db3f7092733ed6566ab20d8c51f2b`
- Agreement demo: deterministic sample of 200 record keys →
  1,000 decision comparisons against the consumer's authoritative
  output → **0 mismatches** (full verification reported in the
  exporter run log).

## Usage rule

Arm B/C/D membership in the ML experiment is read from this CSV;
the exporter must be re-run (not hand-edited) whenever the approved
artifact changes, and the artifact hash column makes staleness
detectable.
