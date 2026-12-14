# Milestone 3G.4 — Foundation Data Integration Contract: Technical Plan

**Status:** planning only. No implementation, no schema changes, no
output modifications.

**Central question:** can an external ML or robotics developer consume
S2S-assessed foundation data while preserving provenance, physical
evidence, temporal relationships, use-case restrictions and
uncertainty — without access to internal project implementation?

---

## 1. Audit of existing interfaces (verified)

| Artifact | Authoritative version | Location | Role in contract |
|---|---|---|---|
| Evidence Passport | schema `3g.2.0` (`harden.PASSPORT_SCHEMA_VERSION`) | `milestone_3g/outputs/v2/passports_v2.jsonl.gz` (31,851) | per-segment evidence record |
| Use-case corpus views | policy `3g.2.selection.v1` | `outputs/v2/corpus_views_v2.json` | selection semantics |
| Verifier reports | — | `outputs/v2/verifier_report_v{1,2}.json` | integrity evidence |
| G_obs edges/nodes | `3g.3.0` / `temporal_edges_v1` | `outputs/v3/observed_sequence_{nodes,edges}_v1.jsonl.gz` | chronology |
| Candidate registry | `action_transition_candidates_v1` | `outputs/v3/action_transition_candidates_v1.jsonl.gz` (15,013) | assessed-but-unsupported transitions |
| G_act | `action_transition_graph_v1` | `outputs/v3/action_transition_graph_v1.json` (0 edges) | supported transitions only |
| Reproducibility manifests | `reproducibility_manifest_v{2,3}.json` | outputs dirs | hash chain |
| 3D generic evidence contract | `1.3.0` | `milestone_3d/evidence_contract.py` | **robot-side** record format; already enforces measured/estimated/commanded semantics, independent clock domains, NOT_ASSESSED discipline |
| 3E adapters (DROID/ALOHA) | per-adapter | `milestone_3e2/` | embodiment-specific evidence, no human-robot equivalence claimed |

**Design decision:** do not redesign any of the above. The contract is
a *packaging and access layer* over existing artifacts. The 3D
contract (`1.3.0`) remains the robot-side schema; the passport (`3g.2.0`)
is the human-side segment schema. No component is duplicated.

---

## 2. Integration package layout

A versioned, self-describing bundle `s2s_foundation_package/<pkg_id>/`:

```
manifest.json                  # package manifest (see §3)
passports/passports_v2.jsonl.gz        # copied, hash-pinned
views/corpus_views_v2.json              # copied, hash-pinned
graphs/observed_sequence_nodes_v1.jsonl.gz
graphs/observed_sequence_edges_v1.jsonl.gz
graphs/action_transition_candidates_v1.jsonl.gz
graphs/action_transition_graph_v1.json
reports/gap_discontinuity_report_v1.json
reports/transition_status_report_v1.json
manifests/reproducibility_manifest_v2.json
manifests/reproducibility_manifest_v3.json
SOURCE_POINTERS.json           # raw-data locations + sha256 (NOT the
                               # raw data itself; pointers only)
```

**Stable identifiers** (already established, reused unchanged):

- segment: `pamap2:<subject>:<device>:w<idx>` (passport `segment_id`)
- temporal window: `tw:<subject>:w<idx>` (3G.2 view)
- bundle: `bundle:<subject>:w<idx>` (3G.2 view)
- observed edge: `oe:<src_segment_id>-><dst_segment_id>`
- candidate: `cand:oe:<src>-><dst>`
- gap node: `gap:<subject>:<device>:w<a>-w<b>`
- source artifact: file sha256 (in passport `source.sha256`)

Every record references its parents by these IDs; no internal
implementation paths or engine internals are exposed. The package is
understandable from `manifest.json` + JSON schemas alone.

---

## 3. Machine-readable contract (`manifest.json`)

```json
{
  "package_contract_version": "3g.4.0",
  "package_id": "pamap2-foundation-3g2v2-3g3v1",
  "created_from": {
    "passport_schema": "3g.2.0",
    "selection_policy": "3g.2.selection.v1",
    "graph_spec": "3g.3.0",
    "engine": {"module": "s2s_standard_v1_3.s2s_physics_v1_3",
               "scoring_version": 2,
               "note": "descriptive provenance only; consumers do not "
                       "need engine internals"}
  },
  "datasets": [{"dataset_id": "pamap2", "n_passports": 31851,
                "subjects": [...], "source_pointers": "SOURCE_POINTERS.json"}],
  "artifacts": [{"path": "...", "sha256": "...", "schema": "...",
                 "n_records": N}],
  "use_case_profiles": ["inertial_movement_pretraining",
                        "human_activity_learning",
                        "action_sequence_learning",
                        "robot_behavior_cloning",
                        "contact_aware_manipulation"],
  "semantics": {
    "no_universal_score": true,
    "blocked_not_established_meaning":
      "mandatory evidence NOT_ASSESSED; NOT a demonstrated failure",
    "conditional_meaning":
      "usable under declared restrictions only",
    "association_warning":
      "shared acquisition timestamps; NOT sample-exact synchronization"
  },
  "known_limitations": [ ... §8 list ... ]
}
```

---

## 4. Consumer operations (minimum surface)

A read-only interface (reference implementation in §9) MUST support:

1. `open_package(path)` → validates manifest + all artifact hashes;
   rejects on any mismatch (§6).
2. `corpus_metadata()` → dataset/subject/device/activity coverage,
   verdict distributions, retention fractions.
3. `resolve_segment(ref)` → passport by `segment_id` (or
   `tw:`/`bundle:`/`gap:`/`oe:`/`cand:` refs where defined).
4. `passport(ref)` → full Evidence Passport v2 record.
5. `use_case_verdict(ref, uc)` → verdict + gating dimensions +
   reason codes for one of the five declared use cases.
6. `inclusion_status(ref, uc)` → `selected | conditional |
   blocked_retained | excluded` + restriction strings for CONDITIONAL.
7. `physical_evidence(ref)` → dimension statuses, law-level detail
   references, engine tier **as reference only**.
8. `temporal_evidence(ref)` → continuity block, adjacency edges
   (incoming/outgoing), gap metadata.
9. `observed_neighbors(ref)` → G_obs edges with adjacency class and
   gap classification.
10. `action_transitions(ref)` → G_act edges where this segment is an
    endpoint (PAMAP2: always empty) **and** candidate records
    explicitly marked `BLOCKED_NOT_ESTABLISHED` — never presented as
    supported edges.
11. `not_assessed_report()` → aggregate of all NOT_ASSESSED evidence
    and CONDITIONAL restrictions.
12. `verify_integrity()` → re-hash all artifacts vs manifest.

**Hard prohibitions for consumers (contract-enforced where possible):**

- No universal quality score exists or may be synthesized from the
  package; consumers needing ranking must declare their own policy
  over the exposed fields.
- `BLOCKED_NOT_ESTABLISHED` must never be surfaced as "bad data" —
  the package carries the semantic note in `manifest.semantics`.
- CONDITIONAL records expose their restriction strings; a consumer
  that trains on them without honoring restrictions violates the
  contract (enforceable only by convention + tests, documented).
- G_obs edges are chronology; `action_transitions()` must return the
  candidate registry under a distinct label.
- WARNING timestamp association must not be upgraded to
  synchronization anywhere in consumer output.

---

## 5. Evidence and selection semantics (consumer-facing)

Seven distinct concepts, never conflated (mirrors passport layers):

| Concept | Source field | Meaning |
|---|---|---|
| Physical-law status | `dimensions.physical_validity` + law details | per-law PASS/WARNING/REJECTED/NOT_ASSESSED |
| Engine tier | `engine_tier_reference` | descriptive band; **reference only, not a gate** |
| Use-case verdict | `use_case_verdicts[uc].verdict` | per-use-case readiness (4 values) |
| Evidence availability | dimension `status` + `assessment_engine.status` | whether evidence exists at all |
| Temporal association | `ordering_evidence.association_status`, `temporal.timestamp_association` | WARNING for PAMAP2 |
| Observed adjacency | `observed_sequence_edges[].temporal` | chronology + gap class |
| Supported transition | `action_transition_graph.edges` | empty for PAMAP2 |

Missing/mismatched evidence behavior:

- Missing artifact or hash mismatch → package rejected at `open_package`.
- Missing referenced record → `resolve_*` returns structured
  `NOT_FOUND` with the missing ref; never silently substitutes.
- `NOT_ASSESSED` evidence → surfaced verbatim; consumers must not
  coerce to PASS (contract test asserts this).
- CONDITIONAL → returned with `restrictions[]`; unrestricted use is a
  contract violation.
- Candidate transitions → returned only via the candidate registry
  accessor, verdict-labeled; never merged into G_act.

---

## 6. Error and restriction handling

Structured error vocabulary (machine-readable `error.code`):

- `PACKAGE_HASH_MISMATCH`, `MANIFEST_SCHEMA_UNSUPPORTED`,
  `ARTIFACT_MISSING`, `RECORD_NOT_FOUND`,
  `USE_CASE_UNKNOWN`, `RESTRICTION_REQUIRED` (consumer attempted
  unrestricted use of CONDITIONAL data — warning-level, logged),
  `ASSOCIATION_OVERCLAIM` (consumer-facing warning if code path tries
  to treat WARNING association as sync).

Restriction enforcement is primarily *declarative*: the package
exposes restrictions; the reference consumer demonstrates honoring
them; downstream trainers are responsible per the contract text.
Documented honestly — the contract cannot cryptographically prevent
misuse, only make violations detectable and auditable.

---

## 7. Versioning and compatibility

| Layer | Version key | Rule |
|---|---|---|
| Package | `package_contract_version` `3g.4.0` | semver; minor = additive artifacts, major = breaking |
| Passport | `passport_version`/`schema.version` `3g.2.0` | consumers must reject unknown major schema |
| Selection policy | `policy_version` `3g.2.selection.v1` | views are only valid under their policy version |
| Graphs | `graph_spec_version` `3g.3.0` + artifact versions | edge/node record shapes versioned independently |
| Engine | `engine.scoring_version` 2 | **descriptive provenance only** — old evidence is never reinterpreted under new engine semantics; a new engine version requires a new assessment artifact, not relabeling |
| Source data | per-file sha256 in passports/manifests | hash mismatch ⇒ reject, never repair |
| 3D robot contract | `contract_version` `1.3.0` | unchanged; robot records enter via adapters only |

Compatibility detection: `open_package` validates every `schema`/
`version` field against a supported-version table **before** exposing
data; incomplete packages (missing artifacts listed in manifest) are
rejected. Deprecation: old package versions remain readable; a
`superseded_by` field may be added to manifests without breaking
consumers that ignore unknown keys (forward-compatible JSON).

---

## 8. Human/robot compatibility

- Human records: passport schema `3g.2.0`, embodiment
  `human_wearable`, inertial modality, documented units.
- Robot records: 3D generic contract `1.3.0` via DROID/ALOHA adapters —
  embodiment `robot`, richer state/action/command semantics,
  independent clock domains.
- **Shared layer = task/action concepts only**, and only where both
  sides independently evidence them (per 3D `relationships`
  machinery; NOT_ASSESSED by default). No kinematic/unit harmonization
  is performed or implied.
- **Extensibility rule:** new embodiment- or modality-specific fields
  go into adapter-produced records under their own schema versions;
  consumers that don't understand them see them as opaque
  `embodiment_extras` — human passport consumers are unaffected
  because the passport schema is closed (unknown top-level keys are
  ignored by the reference reader, but schema validation warns).
- Current robot integration status: **requirements identified, not
  delivered** — DROID/ALOHA evidence exists under the 3D contract;
  no robot segment currently has an Evidence Passport, and none is
  claimed.

---

## 9. Reference consumer specification (not implemented)

`experiments/cross_embodiment/milestone_3g4/reference_consumer.py` —
**read-only Python**, chosen because the artifacts are JSON/JSONL and
the consumer's job is resolution + policy enforcement, not compute;
a thin stdlib-only reader keeps the contract auditable.

Demonstrates: `open_package` with full hash verification; metadata;
segment resolution; passport retrieval; per-use-case verdict +
restrictions; permitted-segment retrieval honoring CONDITIONAL flags;
observed-neighbor and transition queries; integrity re-verification;
and rejection of: hash-mismatched packages, unknown schema versions,
missing records, unknown use cases, and unsupported-transition
requests.

**Synthetic fixtures** (small hand-authored packages, not derived
from PAMAP2): (a) missing artifact, (b) corrupted hash, (c)
NOT_ASSESSED-only passport, (d) CONDITIONAL record with restrictions,
(e) package containing candidate-but-unsupported transitions —
asserting the consumer never returns them as supported edges.

---

## 10. Validation and acceptance tests (for implementation phase)

| Gate | Test |
|---|---|
| Provenance resolution | every artifact record resolves to passport/manifest hashes; 100% of sampled refs resolve |
| Passport integrity | verifier re-run on packaged passports = 0 issues |
| Selection reproducibility | views rebuilt from packaged passports byte-identical |
| Restriction enforcement | CONDITIONAL records expose restrictions; consumer flags unrestricted access |
| Temporal integrity | sampled edges re-derive adjacency class from passport timestamps; gap classes correct incl. 120.33 s case |
| Transition integrity | G_act edges ⊆ SUPPORTED candidates; PAMAP2 package ⇒ 0 edges; candidates never appear as edges |
| Version compatibility | wrong `package_contract_version`/passport schema rejected; unknown-version fixture rejected |
| Invalid-package rejection | all 5 synthetic negative fixtures rejected with correct error codes |
| External reproducibility | fresh-process consumer run reproduces identical query results |

---

## 11. Known limitations (must be preserved, not hidden)

- PAMAP2 demonstrates **human inertial evidence only**.
- `robot_behavior_cloning` and `contact_aware_manipulation` are
  `BLOCKED_NOT_ESTABLISHED` for 100% of segments.
- G_obs is chronology, not action semantics; G_act has **zero**
  supported transitions.
- Multi-device association is WARNING (shared timestamps, merged-rate
  caveat); 0 bundles ADMISSIBLE.
- Semantic labels are unverified protocol annotations.
- Conditional-use enforcement is contractual, not cryptographic.
- Raw PAMAP2 data is referenced by pointer + hash, not bundled
  (licensing/size); consumers needing signals must obtain source data
  separately and verify hashes.

---

## 12. GO / CONDITIONAL_GO / NOT_ASSESSED decisions

| Capability | Decision |
|---|---|
| Package format + manifest contract | **GO** — all artifacts exist and are hash-pinned |
| Read-only consumer interface | **GO** — JSON/JSONL, stdlib-sufficient |
| Human inertial consumption (pretraining/activity UCs) | **CONDITIONAL_GO** — honors WARNING/CONDITIONAL restrictions |
| Action-sequence consumption | **CONDITIONAL_GO** — capped at CONDITIONAL; composition NOT_ASSESSED |
| Robot behavior cloning / contact manipulation | **NOT_ASSESSED → BLOCKED** for PAMAP2 package |
| Supported action transitions | **NOT_ASSESSED** — zero edges; contract exposes this honestly |
| Cross-embodiment unified package | **NOT_ASSESSED** — requires robot-side passports (future work) |

---

*Planning document only. No implementation performed.*
