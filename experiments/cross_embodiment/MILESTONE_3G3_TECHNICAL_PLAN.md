# Milestone 3G.3 — Temporal and Compositional Readiness: Technical Plan

**Status:** planning only. No implementation. This document specifies
what 3G.3 will build on top of Evidence Passport schema `3g.2.0` and the
versioned corpus views (`3g.2.selection.v1`). It does not modify 3G.1 or
3G.2 outputs, the PhysicsEngine, or any prior milestone artifact.

**Central question:** what temporal and action relationships can S2S
establish from embodied data, and which remain unsupported for lack of
physical or semantic evidence?

---

## 1. Two graph concepts — formal definitions

### 1.A Observed Sequence Graph `G_obs = (V_obs, E_obs)`

Chronological evidence only.

- `V_obs` = observed segments: device-window passports (3G.2 v2) and,
  where declared, temporal windows and multi-device bundles.
- `E_obs(u→v)` exists **iff** documented chronology places `v`
  immediately after `u` within the same device-specific stream of one
  participant/session, subject to the adjacency rules in §3.
- An `E_obs` edge asserts **only**: "under the recorded timeline, `v`
  was acquired after `u`." It asserts nothing about action identity,
  physical composability, or semantic equivalence.
- Node/edge attributes: source passport IDs, participant, session,
  device, window index, `t_start_s`/`t_end_s`, activityID (as recorded
  label, WARNING-grade), gap metadata from the v2 `continuity` block,
  and the passport's dimension statuses.

`G_obs` is always constructible wherever timestamps exist; its edges
are observations, not claims.

### 1.B Supported Action Transition Graph `G_act = (V_act, E_act)`

Evidence-backed action transitions (plan §3 levels 3–4).

- `V_act` = action/phase segments **only where** action identity is
  independently evidenced (not merely a protocol activityID).
- `E_act(a→b)` exists **iff** every mandatory condition is evidenced:
  (i) `a`'s end conditions, (ii) `b`'s preconditions, (iii) shared
  physical/environmental context (object state, contact mode, phase),
  (iv) outcome/transition verification. Each condition carries
  PASS/WARNING/NOT_ASSESSED/REJECTED; any mandatory NOT_ASSESSED or
  REJECTED ⇒ the edge is **unsupported** (recorded as such, not
  omitted silently).
- `G_act` is a *projection claim* over evidence, never derived from
  `E_obs` adjacency. An observed edge `u→v` may *motivate* evaluating a
  candidate `E_act`, but never creates one.

**Invariant:** `E_obs ⊄ E_act`. Building `G_obs` must not imply any
`G_act` edge exists.

---

## 2. Temporal integrity and discontinuity

Source of truth: the v2 `continuity` block already attached to every
passport (3G.2), which records role, skipped-window counts, elapsed
gaps, and whether engine continuity spans a gap.

### 2.1 Observed PAMAP2 discontinuity census (verified in 3G.2)

- 31,851 device-window passports = 10,617 temporal windows × 3 devices
  × 9 participants; 27 device streams.
- 6,249 invalid-input windows (NaN in accel/gyro) → engine not run.
- Skip-runs preceding assessed windows: lengths 1–**47** consecutive
  windows; **2,745** assessed windows directly follow a skip-run;
  **22,830** assessed windows are contiguous with their predecessor;
  27 stream-initial windows.
- Maximum elapsed timestamp gap: **120.33 s** (~47 windows × 2.56 s).
- Malformed-row drops and per-subject trailing partial windows are
  already counted in the v1/v2 manifests.

### 2.2 Adjacency classification (pre-registered rules)

For consecutive passports `u` (window i) and `v` (window i+1) in one
(subject, device) stream:

| Condition | Classification |
|---|---|
| `v` assessed, `u` assessed, `windows_skipped_since_last_assessed == 0` for `v`, timestamps contiguous | `ADJACENT_CONTIGUOUS` |
| `v` assessed, skipped-run of length k>0 between | `ADJACENT_ACROSS_GAP` with `gap_class` ∈ {`SHORT` (≤1 window, ≤2.56 s), `MEDIUM` (2–8 windows), `LONG` (>8 windows or >20.48 s)}; the 120.33 s / 47-window case is `LONG` |
| `v` skipped (invalid) | edge terminates; no `E_obs` emitted for the invalid interval itself — it is a `GAP_NODE`, not an edge |
| different subject / session / device | no edge (isolation boundary) |
| non-consecutive window indices | `SEPARATED` (not adjacent) |

`ADJACENT_ACROSS_GAP` edges are **observational only** and carry
`temporal_continuity: LIMITED` plus the exact skipped count and elapsed
gap. No `E_obs` edge may silently bridge a discontinuity: every edge
stores `bridges_gap: bool` and the gap metrics. Whether a *particular*
use case may consume gap-bridging edges is a per-use-case policy
decision in 3G.3 implementation (declared, not tuned).

Chronological order is never equated with physical continuity: a
contiguous `ADJACENT_CONTIGUOUS` edge asserts timeline adjacency only;
physical continuity claims remain governed by the engine's
`inter_window_continuity` law result stored in each passport.

### 2.3 Discontinuity rules

- Invalid intervals become explicit `GAP_NODE`s with
  `physical_validity = NOT_ASSESSED (INVALID_INPUT_PRESENT)`, duration
  = skipped-run length × window duration, and elapsed timestamp gap —
  they are evidence of missingness, not of bad data.
- Stream/session/subject boundaries are hard cuts: no edge crosses
  them, including the subject109 short stream (33 windows/device).
- The merged ~100 Hz timeline caveat propagates: all `E_obs` edges
  inherit `timestamp_association: WARNING` (per-device true rates
  differ <0.4%, not separately recorded).

---

## 3. Semantic evidence restrictions

PAMAP2 activityID is a **protocol annotation** (experimenter GUI
labeling; WARNING-grade per passport `semantic_observability`).

Permitted uses in `G_obs`/label-derived features:

- observed activity identity (as recorded, with purity and
  `n_distinct_activity_ids` already in passports),
- activity ordering and label-change boundaries,
- recorded durations.

Explicitly **NOT established** (remain `NOT_ASSESSED` in any
compositional claim):

- object identity/state, contact events, manipulation preconditions,
  action intent, successful physical outcomes, robot equivalence.

activityID = 0 windows (10,254 passports, semantic NOT_ASSESSED) may
appear in `G_obs` as unlabeled observations but can never anchor an
`E_act` node. Unmapped IDs (13, 16, 17, 24) are recorded verbatim;
absence from `ACTIVITY_MAP` does not make them invalid.

---

## 4. Sensor-topology rules

Four distinct sequence scopes, never conflated:

1. **Single-device sequence** — edges within one (subject, device)
   stream. Primary `G_obs` substrate.
2. **Device-specific temporal segments** — contiguous runs within one
   device stream.
3. **Full three-device temporal windows** — (subject, window_index)
   groups; usable only under declared device requirements.
4. **Multi-device evidence bundles** — 3G.2 bundle objects; association
   status WARNING (shared col-0 timestamps, merged-rate caveat).

Rules:

- Use-case profiles must **declare required devices/topology** (e.g.
  inertial pretraining may accept single-device windows; a hypothetical
  full-body use case would require bundle-level evidence). No profile
  silently assumes all three devices.
- The **136 fully-ADMISSIBLE temporal windows** (pretraining) are a
  statement about *that use case at that granularity only* — never a
  universal PAMAP2 usability claim.
- Bundle semantics preserved: **0 bundles ADMISSIBLE** (association
  WARNING caps at CONDITIONAL); conditional bundle counts as generated
  in 3G.2: pretraining 1,636; activity/action-sequence 1,021 each;
  robot use cases 0. Blocked: 2,402 / 3,017 / 10,617 respectively.
- No sample-exact synchronization is claimed anywhere; "shared
  timestamp column" is acquisition-scope evidence only.

---

## 5. Human/robot relationship

- `G_obs` is embodiment-agnostic as *chronology* but every node retains
  embodiment-specific physics, units, sensor and action semantics —
  human wearable evidence is never re-labeled as robot evidence.
- `G_act` across embodiments requires independently evidenced common
  *task/action concepts* on both sides (3D contract `relationships`
  machinery; NOT_ASSESSED by default). Matching activity names or
  similar kinematics do not establish transition equivalence.
- The PAMAP2 pilot validates **neither** robot composability nor
  cross-embodiment correspondence; both remain NOT_ASSESSED.

---

## 6. Evidence Passport integration

- New artifacts attach to passports by reference, not by schema change:
  `temporal_edges` records live in a versioned edge artifact
  (`temporal_edges_v1`) keyed by `segment_id` of the v2 passports;
  passports are not rewritten.
- Edge record (proposed):
  `{edge_id, edge_kind: "observed_sequence"|"action_transition",
    src: <passport segment_id>, dst: <passport segment_id>,
    scope: {participant, session, device},
    temporal: {adjacency_class, bridges_gap, gap_windows,
               elapsed_gap_s},
    evidence: {dimension_refs, engine_refs, label_refs},
    conditions: {preconditions, end_conditions, context, outcome}
                 each PASS/WARNING/NOT_ASSESSED/REJECTED,
    verdict: supported|unsupported|not_assessed,
    reason_codes: [...], limitations: [...]}`
- `G_act` edges reuse the same record with `edge_kind:
  "action_transition"` and populated `conditions`; every unsupported
  condition is explicit.
- Provenance/scope/inheritance, reason codes, and per-use-case verdicts
  from 3G.2 are inherited by reference; edge artifacts carry their own
  `artifact_version` and input-manifest hashes (v2 passports sha256).

---

## 7. Acceptance criteria

### 7.A Observed sequence readiness — achievable for PAMAP2

- [ ] Reproducible ordering: `G_obs` rebuilds deterministically from
      v2 passports; edge set byte-stable across runs.
- [ ] Discontinuity handling: all 6,249 invalid windows appear as
      `GAP_NODE`s; all 2,745 post-gap adjacencies classified
      `ADJACENT_ACROSS_GAP` with correct gap metrics; the 120.33 s gap
      classified `LONG`; zero edges silently bridge gaps.
- [ ] Device/session/subject isolation: no edge crosses boundaries;
      subject109's 33-window streams handled correctly.
- [ ] Traceability: every edge resolves to two v2 passport
      `segment_id`s; manifest hashes match `reproducibility_manifest_v2`.
- [ ] Label semantics: activityID carried as WARNING-grade recorded
      label only; activityID 0 nodes marked unlabeled.

### 7.B Supported action composability — NOT achievable for PAMAP2

- [ ] Preconditions/end-conditions/context/outcome evidence: **absent**
      ⇒ every candidate `E_act` condition is `NOT_ASSESSED`; expected
      result is a `G_act` with **zero supported edges**, all candidates
      recorded as unsupported with reason codes.
- [ ] No unsupported semantic inference: verifier re-checks that no
      `E_obs` edge was promoted to `E_act` without full condition
      evidence.

Passing 7.A does **not** imply 7.B; the deliverable must state this
explicitly.

---

## 8. Deliverables (3G.3 implementation, when approved)

1. `milestone_3g/temporal_graph.py` — `G_obs` builder + adjacency/
   discontinuity classifier (rules of §2.2 pre-registered in spec).
2. `milestone_3g/action_graph.py` — `G_act` candidate evaluation with
   per-condition tri-state evidence (expected: all unsupported for
   PAMAP2, with reasons).
3. `outputs/v3/temporal_edges_v1.jsonl.gz`, `action_transition_candidates_v1.jsonl.gz`,
   `graph_summary_v1.json`, `reproducibility_manifest_v3.json`.
4. `tests/test_3g3_graphs.py` — determinism, gap classification
   (incl. the 120.33 s case), isolation, traceability, no-promotion
   invariant, NOT_ASSESSED preservation.
5. `MILESTONE_3G3_IMPLEMENTATION_REPORT.md` separating observed
   chronology evidence from compositional claims.

## 9. GO / CONDITIONAL_GO / NOT_ASSESSED decisions (expected)

| Capability | PAMAP2 decision |
|---|---|
| Observed sequence graph (single-device) | **GO** — fully evidenced |
| Observed sequence across gaps | **CONDITIONAL_GO** — edges exist but carry LIMITED continuity; per-use-case consumption policy required |
| Temporal-window/bundle sequence claims | **CONDITIONAL_GO** — WARNING association only; 0 ADMISSIBLE bundles |
| Action-segment composability (level 3) | **NOT_ASSESSED** — boundary/phase evidence partial, preconditions/end-conditions/context absent |
| Cross-embodiment correspondence (level 4) | **NOT_ASSESSED** — no robot-side evidence |

## 10. Remaining research questions

1. Which use-case profiles should consume `ADJACENT_ACROSS_GAP` edges,
   and under what maximum gap? (Must be declared pre-run.)
2. Can activityID boundaries serve as *candidate* phase boundaries for
   `G_act` evaluation without being treated as evidence of them?
3. Does any PAMAP2 session structure (protocol phases between activity
   blocks) provide partial end/precondition evidence, or is level-3
   permanently NOT_ASSESSED for this dataset?
4. What minimum condition-evidence profile should a future dataset
   (e.g. contact/vision-annotated) need to make `G_act` edges
   evaluable?
5. Should `G_obs` be exported per-device only, or also as a
   bundle-level chronology view given WARNING association?

---

*Planning document only. No code, data, engine, or Git changes made.*
