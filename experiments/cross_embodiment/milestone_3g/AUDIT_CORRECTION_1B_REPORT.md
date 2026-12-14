# S2S — Audit Correction 1B: Transition Binding and Authoritative Evidence Validation

Resolves the remaining independent-audit findings against the
correction-1 bundle. Scope: `milestone_3g3/evidence.py`,
`milestone_3g3/action_graph.py`, `milestone_3g3/spec3g3.py`,
`milestone_3g3/runner3g3p4.py`, `tests/test_3g_hardening_p4.py`,
regenerated `outputs/v4/`, this report. PhysicsEngine untouched; no
historical outputs modified.

## 1. Defects corrected

| # | Defect | Fix |
|---|---|---|
| 1 | Evidence could bind to a transition via activity IDs or partial endpoint refs | Exact binding rule (§3) |
| 2 | `build_g_act_v2` trusted candidate verdict, serialized statuses, reason codes, and candidate-declared condition statuses | Authoritative profile + full recalculation (§4) |
| 3 | No candidate↔G_obs identity check — a modified dst passport could inherit evidence | Edge binding on all 7 identity dims (§5) |
| 4 | Scope aliases silently resolved by first-match; `"unknown"`/`""` treated as values | Conflict detection + unavailable-value normalization (§6) |
| 5 | Any callable accepted as verifier; truthy returns passed | Concrete `SourceVerifier` + exact-`True` + exception fail-closed (§7) |
| 6 | Multi-condition records needed no per-condition payload; non-string refs silently dropped; ref-list semantics implicit | `condition_evidence` payloads required; malformed refs recorded; `REF_SEMANTICS="ANY_VALID"` (§8) |

## 2. Files changed

- `milestone_3g3/evidence.py` — binding, scope, verifier, payloads,
  malformed refs, `SourceVerifier`, trust-model docstring.
- `milestone_3g3/action_graph.py` — `build_g_act_v2` rewritten;
  `_validate_condition_profile`, `_candidate_edge_binding`.
- `milestone_3g3/spec3g3.py` — `CONDITION_PROFILE_VERSION`,
  `PAMAP2_CONDITION_PROFILE`, `CONDITION_PROFILES` registry.
- `milestone_3g3/runner3g3p4.py` — passes profile + g_obs.
- `tests/test_3g_hardening_p4.py` — fixtures bound to exact endpoints;
  profile registry test doubles; +13 tests (53 total).
- `outputs/v4/` — regenerated (current hardened output).

## 3. Exact transition-binding rules

`applies_to` is REQUIRED and must contain only recognized keys
(`src_passport`, `dst_passport`, `src_activity_id`,
`dst_activity_id`, `transition_ref`, `segment_ref`). Every declared
value must be non-null/non-empty (`applies_to_null_or_empty`).
Unknown keys rejected (`applies_to_unknown_keys`).

A record binds to THIS transition instance iff at least one of:

- `applies_to.transition_ref == candidate_id` (or
  `scope.transition_ref == candidate_id`), or
- BOTH `applies_to.src_passport == candidate.src_passport` AND
  `applies_to.dst_passport == candidate.dst_passport`.

A single endpoint without the other → `incomplete_endpoint_binding`.
Activity IDs alone → `transition_binding_missing`. Mismatched refs →
per-field mismatch problems. `segment_ref` must name a transition
endpoint.

## 4. Authoritative condition profile

`build_g_act_v2(candidates, evidence_store, source_verifier,
condition_profile, g_obs)`:

- `condition_profile` must be a dict whose `profile_id` exists in
  `spec3g3.CONDITION_PROFILES` AND whose `profile_version` matches the
  registry entry. The CONDITIONS USED are the registry's — the
  caller-supplied conditions dict is never trusted. Absent/invalid →
  zero edges.
- For EVERY candidate the builder recalculates the full assessment via
  `evidence_mod.assess_candidate` using the authoritative declared
  statuses. Candidate verdict, serialized effective statuses, reason
  codes and declared statuses are all ignored.
- An edge is emitted only when the FRESH verdict is SUPPORTED — which
  by construction contains no REJECTED or CONDITIONAL condition.
- Edge fields (`conditions`, `evidence_refs`, `reason_codes`) are built
  entirely from the fresh assessment.

## 5. Candidate/graph identity

`_candidate_edge_binding` requires `candidate_id == "cand:"+edge_id`
with the edge present in the supplied G_obs, `src_passport`/`dst_passport`
equal to the edge endpoints, and ALL seven scope-identity dimensions
(`dataset_id, dataset_version, session_id, participant_id,
embodiment_id, device_id, stream_id`, missing→`"unknown"`) equal.
Any mismatch → `n_identity_binding_failures`, no edge. Missing `g_obs`
→ fail closed.

## 6. Scope validation

`_norm_scope` now returns `(normalized, conflicts)`: `None`, `""` and
`"unknown"` are UNAVAILABLE (absent), never matching values; contradictory
aliases (e.g. `dataset="a"` + `dataset_id="b"`) produce
`scope.<dim>: contradictory aliases` problems on BOTH evidence and
candidate scopes.

## 7. Trusted source verification

- `validate_evidence_ref` requires the verifier result to be exactly
  `True` (`is not True` → `source_integrity_failed`); exceptions →
  `source_verifier_error`; both fail closed.
- New concrete `evidence.SourceVerifier`: explicit artifact allowlist
  registry `{artifact: {root, file, sha256}}`; path resolved under
  `root` (traversal/symlink rejected); actual SHA-256 recomputed over
  file bytes; registry hash must equal the record's declared hash.
  `verify()` returns typed errors (`ARTIFACT_NOT_ALLOWLISTED`,
  `SOURCE_UNAVAILABLE`, `SOURCE_HASH_MISMATCH`,
  `HASH_FORMAT_INVALID`, `SOURCE_OK`).
- Trust model documented in the module docstring: the evidence store
  is a trusted caller input; `content_sha256` is an integrity checksum,
  not an authenticity signature.

## 8. Evidence content & reference completeness

- Multi-condition records (`len(supported_conditions)>1`) must carry
  `condition_evidence` — a dict with a non-empty payload/locator for
  EVERY declared condition (`condition_evidence_missing`,
  `condition_payload_missing:<cond>`).
- Non-string reference elements are recorded as `malformed_reference`
  invalid refs — never silently dropped.
- `REF_SEMANTICS = "ANY_VALID"`: multiple refs per condition are
  alternative supporting evidence; ≥1 validated PASS satisfies (a
  valid REJECTED still vetoes). No cumulative mode exists.

## 9. Adversarial tests (all reproduced & prevented)

`tests/test_3g_hardening_p4.py` — **53/53 pass** (was 40; +13):

1. activity-id-only `applies_to` → `transition_binding_missing` ✔
2. `src_passport: None` → null/empty + incomplete binding ✔
3. modified `dst_passport` → identity-binding failure, 0 edges ✔
4. forged declared CONDITIONAL→PASS → authoritative profile wins, 0 edges ✔
5. forged effective REJECTED → edge rebuilt from fresh PASS results ✔
6. forged reason codes → not propagated ✔
7. contradictory scope aliases → rejected ✔
8. `"unknown"` session scope → unavailable, rejected ✔
9. verifier returning `"false"` → `source_integrity_failed` ✔
10. verifier raising → `source_verifier_error` ✔
11. multi-condition record without payloads → rejected ✔
12. mixed valid/malformed refs → malformed recorded, ANY_VALID holds ✔
13. `SourceVerifier` registry impl: positive + wrong-hash +
    unlisted-artifact + tampered-file paths ✔

Positive synthetic case preserved: four properly bound, validated
evidence roles → SUPPORTED → exactly one G_act edge.

## 10. PAMAP2 regression

`runner3g3p4.py` regenerated `outputs/v4/`:

- G_obs v2: 28,357 nodes / 25,575 edges (unchanged)
- candidates v2: 15,013 — all BLOCKED_NOT_ESTABLISHED (unchanged)
- G_act v2: **0 edges**; revalidation reports profile
  `pamap2_foundation_v1@3g.3.2/condprof_v1`, g_obs authoritative,
  verifier absent → all candidates fail closed.

`tests/test_3g3_graphs.py`: 15/15 pass.

## 11. Historical preservation

- `outputs/v3/` untouched (Nov 27 mtimes); `outputs/v2/`, passports,
  phase2, 3G.4 package, 3G.5 artifacts untouched.
- Only `outputs/v4/` regenerated — it is the current hardened output,
  not a historical artifact.
- Git: 90 porcelain entries (unchanged); only tracked mod remains the
  readiness matrix. No staging/commits/pushes.

## 12. Remaining limitations

- The evidence store's own provenance is procedural (documented trust
  model); `content_sha256` detects corruption, not forgery.
- `SourceVerifier` covers filesystem artifacts; other source types
  need additional verifier implementations behind the same contract.
- `condition_evidence` payloads are validated for presence/non-emptiness,
  not semantic adequacy.
