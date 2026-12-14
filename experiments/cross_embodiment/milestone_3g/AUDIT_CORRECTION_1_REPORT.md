# S2S — Audit Correction 1: G_act Evidence Validation

Resolves the independent-audit findings against
`S2S_FINAL_HARDENING_AUDIT.zip`. Scope limited to the evidence-validation
and action-graph components, their dedicated tests, the v4 runner, and
this report. PhysicsEngine untouched; no historical outputs modified.

## 1. Files changed

- `milestone_3g/milestone_3g3/evidence.py` — evidence contract v2,
  condition-scoped validation, fail-closed source verification,
  corrected verdict precedence.
- `milestone_3g/milestone_3g3/action_graph.py` —
  `build_g_act_v2` now revalidates evidence at graph construction;
  `build_candidates_v2` propagates `validation_failures`.
- `milestone_3g/milestone_3g3/runner3g3p4.py` — passes the evidence
  store explicitly to `build_g_act_v2`.
- `tests/test_3g_hardening_p4.py` — fixtures updated to
  `evidence_record_v2`; 11 new adversarial/positive tests (40 total).
- `milestone_3g/outputs/v4/` — regenerated in place (v4 is the current
  hardened output, not a historical artifact); all counts identical.
- This report.

## 2. Revised evidence-record contract (`evidence_record_v2`)

Every record used for a mandatory condition must now declare ALL of:

| Field | Rule |
|---|---|
| `evidence_id` | stable, unique in store |
| `schema` | exact `"3g.3.2/evidence_record_v2"` |
| `kind` | non-empty string; a condition name or `"multi_condition"` |
| `supported_conditions` | REQUIRED non-empty list ⊆ TRANSITION_CONDITIONS |
| `status` | PASS / WARNING / NOT_ASSESSED / REJECTED only |
| `source.artifact` + `source.sha256` | artifact identity + 64-hex SHA-256 |
| `scope` | dataset/session/participant mandatory; dataset_version/device checked when declared |
| `applies_to` | REQUIRED dict with ≥1 recognized constraint (src/dst passport or activity id, transition_ref, segment_ref); all declared constraints must match |
| `content_sha256` | REQUIRED; sha256 of canonical record body |
| `limitations` | REQUIRED list (may be empty) |

Spec versions bumped: `EVIDENCE_SPEC_VERSION = "3g.3.2/evidence_v2"`,
`EVIDENCE_RECORD_SCHEMA = "3g.3.2/evidence_record_v2"`.

## 3. Condition-specific validation rules

`validate_evidence_ref(ref, store, candidate, condition,
source_verifier)` validates each (record, condition) role
independently:

- `condition ∈ supported_conditions` — a record referenced for a
  condition it does not declare is invalid
  (`condition_not_supported`).
- `kind` consistency: a kind naming a condition must appear in
  `supported_conditions` (`kind_condition_mismatch`).
- `applies_to` must be present, non-empty, contain ≥1 recognized
  constraint, and every declared constraint must match the candidate
  (`applies_to_missing`, `applies_to_no_recognized_constraint`,
  per-constraint mismatch problems).
- Scope compatibility unchanged (dataset/session/participant
  mandatory; dataset_version/device when declared), with passport- and
  identity-style key normalization.

A generic PASS record cannot satisfy all four conditions: without a
`supported_conditions` declaration it is invalid for every role. A
record MAY support multiple conditions only through an explicit
declaration, and each role re-validates independently (proven by
`test_legitimate_multi_condition_record` vs
`test_single_record_reuse_requires_declared_roles`).

## 4. Trusted source verification (fail closed)

- `source.sha256` must be 64-hex (`source_sha256_invalid`).
- `source_verifier` — a caller-supplied trusted callable
  `(artifact, expected_sha256) -> bool` — is now **required**. Absent
  verifier ⇒ `source_verifier_absent` for every reference; verifier
  rejection ⇒ `source_integrity_failed`.
- `content_sha256` is required and verified against the canonical
  record body (`content_sha256_missing_or_invalid` /
  `content_sha256_mismatch`).
- `schema` mismatch ⇒ `bad_schema`; unknown status ⇒ `bad_status`.

All integrity failures remain evidence-integrity failures →
NOT_ASSESSED-grade → BLOCKED_NOT_ESTABLISHED. Corrupt evidence is
never converted into a physical-law REJECTED/INADMISSIBLE.

## 5. Corrected verdict precedence (`assess_candidate`)

- Declared status outside {PASS, WARNING, CONDITIONAL, NOT_ASSESSED,
  REJECTED} → explicit `UNKNOWN_DECLARED_STATUS` validation failure,
  condition effective NOT_ASSESSED, recorded in
  `validation_failures` (propagated into `evidence_assessment`).
- REJECTED → INADMISSIBLE; NOT_ASSESSED or any unrecognized effective
  status → BLOCKED_NOT_ESTABLISHED (fail closed); **all four PASS →
  SUPPORTED**; WARNING/CONDITIONAL mix → CONDITIONAL.
- A CONDITIONAL condition can never yield SUPPORTED (previously a
  declared CONDITIONAL could have fallen through to SUPPORTED — fixed).

## 6. G_act revalidation at graph construction

`build_g_act_v2(candidates, evidence_store, source_verifier)` no longer
trusts the serialized `evidence_assessment`. For every candidate whose
`verdict == "SUPPORTED"` it re-runs `assess_condition` per mandatory
condition against the authoritative store and verifier, requiring
effective_status PASS with ≥1 validated PASS record; edge
`evidence_refs` are rebuilt from the fresh validation, not the
serialized IDs. Missing store or verifier ⇒ zero edges
(`revalidation` block reports `unavailable`/`absent` and
`n_supported_dropped_revalidation`).

## 7. Test results

`tests/test_3g_hardening_p4.py`: **40/40 pass** (was 29; +11 new):

- generic PASS record cannot satisfy four conditions ✔
- wrong evidence kind rejected (`kind_condition_mismatch`) ✔
- missing `applies_to` rejected ✔
- undeclared cross-condition reuse rejected; declared multi-condition
  record supported ✔
- missing source verifier blocks support (candidate + graph level) ✔
- invalid (non-hex) hash blocked ✔
- missing `content_sha256` fails closed ✔
- wrong participant/session/device scope blocked (pre-existing) ✔
- CONDITIONAL never SUPPORTED ✔
- unknown record/declared statuses fail closed ✔
- forged serialized `evidence_assessment` cannot create an edge ✔
- positive: four validated roles → SUPPORTED + exactly one edge ✔

`tests/test_3g3_graphs.py`: 15/15 pass (regression).

## 8. PAMAP2 regression

`runner3g3p4.py` regenerated `outputs/v4/`:

- G_obs v2: 28,357 nodes / 25,575 edges (identical)
- candidates v2: 15,013 — all BLOCKED_NOT_ESTABLISHED (identical)
- G_act v2: **0 edges**; `revalidation`: store authoritative,
  verifier absent, 0 dropped (no candidate reached SUPPORTED)

## 9. Historical preservation

- `outputs/v3/` artifacts: untouched (mtimes Nov 27, pre-session).
- `outputs/v2/`, `outputs/passports.jsonl.gz`, `outputs/phase2/`:
  untouched.
- 3G.4 package (`s2s_foundation_package/`): untouched — evidence_v2
  affects only the 3G.3 graph layer, not the package contract
  (`3g.4.1` unchanged).
- 3G.5 consumers/reports: untouched.
- PhysicsEngine: untouched.
- Git: 90 porcelain entries (unchanged count; only tracked mod remains
  the pre-existing readiness matrix). No staging/commits/pushes.

## 10. Remaining limitations

- `source_verifier` is a caller-supplied trusted callable; the
  framework enforces its presence and uses its verdict, but the
  concrete byte-hashing implementation is deployment-specific
  (package/source layer, Phases 1/3).
- `kind="multi_condition"` permits one record to serve several
  conditions when explicitly declared; each role still validates
  independently, but semantic adequacy of the underlying measurement
  is not machine-checked.
- Evidence records remain self-asserted within a trusted store;
  provenance of the store itself is procedural.
