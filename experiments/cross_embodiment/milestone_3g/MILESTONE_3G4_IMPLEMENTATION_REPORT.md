# Milestone 3G.4 — S2S Foundation Package and Read-Only Consumer

**Status:** complete. Packaging/access layer only — no passport,
selection-policy, graph-schema or PhysicsEngine changes. 3G.1/3G.2/3G.3
outputs untouched; raw PAMAP2 data remains external.

## Deliverables

| Component | Path |
|---|---|
| Package builder | `milestone_3g/milestone_3g4/builder.py` |
| Read-only consumer | `milestone_3g/milestone_3g4/consumer.py` |
| Contract doc | `milestone_3g/milestone_3g4/PACKAGE_CONTRACT.md` |
| Example package | `milestone_3g/milestone_3g4/s2s_foundation_package/` (44 MB, 10 artifacts) |
| Tests | `tests/test_3g4_package.py` (22 tests) |

## Package

`builder.build_package()` deterministically assembles
`s2s_foundation_package/` per the approved plan: `manifest.json`
(`package_contract_version: 3g.4.0`, per-artifact path/sha256/schema/
n_records, semantics block, known limitations), `SOURCE_POINTERS.json`
(per-subject raw-file sha256 — **no raw data copied**), plus hash-pinned
copies of passports v2, corpus views, G_obs nodes/edges, candidate
registry, G_act, reports, and both reproducibility manifests. Stable
IDs reused unchanged. No self-referential manifest hash; no absolute
development-machine paths in pointers (consumers supply the source
directory).

## Consumer (`consumer.FoundationPackage`)

Standard-library-only, read-only. Verified operations: `open` (version
gate + full hash verification), `verify_integrity`, `metadata`,
`source_pointers`, `resolve` (passport / edge / candidate / gap node /
view refs), `passport`, `use_case_verdict`, `inclusion_status` (with
conditional restrictions), `physical_evidence` (tier labeled
reference-only), `temporal_evidence` (WARNING association preserved),
`observed_neighbors` (chronology semantics), `action_transitions`
(supported edges and candidates strictly separated), `gap_node`,
`permitted_data` (verdict-gated retrieval), `resolve_source_pointer`
(`AVAILABLE_VERIFIED` only on hash match; `SOURCE_UNAVAILABLE` /
`SOURCE_HASH_MISMATCH` otherwise — unavailable is never "verified").

Structured error codes: `MANIFEST_MISSING`,
`UNSUPPORTED_PACKAGE_VERSION`, `UNSUPPORTED_SCHEMA_VERSION`,
`UNSAFE_PATH`, `ARTIFACT_MISSING`, `PACKAGE_HASH_MISMATCH`,
`RECORD_NOT_FOUND`, `USE_CASE_UNKNOWN`, `RESTRICTION_REQUIRED`,
`VERDICT_BLOCKED`, `VERDICT_INADMISSIBLE`, `SOURCE_POINTER_MISSING`.

## Restriction enforcement (contractual, documented as non-cryptographic)

- ADMISSIBLE → allowed with verified source pointer.
- CONDITIONAL → `RESTRICTION_REQUIRED` unless
  `acknowledge_conditional=True`; all restrictions returned.
- BLOCKED_NOT_ESTABLISHED → `VERDICT_BLOCKED` for training retrieval;
  message explicitly states it is an evidence-coverage statement, not
  physical failure; `passport()` inspection remains allowed.
- INADMISSIBLE → `VERDICT_INADMISSIBLE` for that purpose only.
- G_obs edges never imply composability; candidates never appear as
  supported edges (PAMAP2 G_act = 0 edges, verified in-package).

## Tests — `tests/test_3g4_package.py` (22/22 pass)

Real-package: open+verify (10 artifacts), passport/verdict resolution
across ADMISSIBLE/CONDITIONAL/BLOCKED, conditional ack flow with real
source hash verification (`AVAILABLE_VERIFIED` against
`~/S2S_data/pamap2`), blocked denial + inspection, robot-UC
`EMBODIMENT_SCOPE_UNSUPPORTED`, chronology-only neighbors, G_obs/G_act
separation, source unavailable/hash-mismatch, reopen reproducibility,
unknown UC/record errors, gap-node resolution, read-only check.

Negative fixtures (all 5 mandatory + 3 extra): missing source data,
artifact hash mismatch, NOT_ASSESSED→BLOCKED (not PASS), conditional
without acknowledgement, candidate-never-supported-edge, plus
unsupported package version, incomplete manifest, path traversal.

## Acceptance criteria status

All nine criteria demonstrated by tests: open+verify ✓, stable-ID
resolution ✓, passport retrieval ✓, verdict understanding ✓,
restrictions/missing-evidence identification ✓, permitted retrieval
via verified pointer ✓, chronology without composability inference ✓,
corrupt/incompatible detection ✓, separate-opening reproducibility ✓.

## Test record

Focused: 22/22 pass (~30 s; lazy passport index dominates).
Full suite: **670 collected, 669 passed, 1 failed** (239 s) — sole
failure the known timing-sensitive `test_sensor_freeze.py::
test_latency_budget` (5.67 ms vs 5 ms; unrelated, not weakened).

## Working tree

Initial: 83 porcelain entries (1 tracked modification = readiness
matrix; untracked milestone trees). Final adds `milestone_3g4/`
(builder, consumer, contract doc, example package) +
`tests/test_3g4_package.py` + this report. No staging/commits/pushes.
