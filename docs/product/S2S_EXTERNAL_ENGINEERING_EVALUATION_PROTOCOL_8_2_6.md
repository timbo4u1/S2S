# S2S External Engineering Evaluation Protocol — 8.2.6

**Status: PROTOCOL ONLY. No external evaluation has been performed, is
in progress, or is claimed.** This document makes an independent
evaluation of `s2s-admission==0.1.0` executable by a robotics or
embodied-AI engineering team on a dataset it controls.

Companion documents:
`S2S_EXTERNAL_EVALUATION_REPORT_TEMPLATE_8_2_6.md` (report templates),
`S2S_ADAPTER_INTEGRATION_CHECKLIST_8_2_6.md` (adapter construction).
The earlier `S2S_EXTERNAL_PILOT_EVALUATION_PROTOCOL_8_2_3.md` covers a
human-usability pilot; this protocol covers **technical** independent
evaluation of the packaged product.

---

## 1. What this evaluation establishes — and cannot establish

**Can establish (if executed as written):**

- Whether an independent team can install, document-navigate, adapt,
  run, and verify the package without S2S-team assistance.
- Whether the adapter boundary is implementable on a real private
  dataset and what it costs.
- Whether admission verdicts match the evaluator's own expectation of
  the stated requirements on their own data.
- Whether manifests are deterministic and tamper-evident in the
  evaluator's environment.
- Where documentation, schema, or engine behavior diverges from an
  independent engineer's reading.

**Cannot establish:**

- That admission improves model training or robot task success.
- That ADMISSIBLE episodes are "good" data in any absolute sense —
  admission is evidence×requirements, not a quality score.
- Generalization to datasets/profiles beyond the one evaluated.
- Commercial demand or willingness to pay.
- Any result from the bundled `synthetic` profile — it demonstrates
  mechanics only and is explicitly **not** external validation.

---

## 2. Prerequisites

**Evaluator side:**

- Python 3.9+ (3.9–3.12 are the declared/tested range).
- A dataset the evaluator controls or is licensed to use, small enough
  to profile by hand (tens of episodes recommended for the first pass).
- Ability to compute SHA-256 hashes and write JSON.
- ~1–2 engineer-days including reporting.

**S2S team must provide:**

- `s2s-admission==0.1.0` wheel/sdist (or PyPI install once published).
- This protocol, the report template, the adapter checklist.
- A contact channel for **blocking questions only** — questions asked
  must be logged verbatim; assistance provided is recorded and may
  disqualify "unassisted" claims for that item.

**Explicitly out of scope:** raw dataset transfer to the S2S team. The
evaluator profiles their own data locally; only the profile JSON,
requirements docs, manifests, and report leave their environment.

---

## 3. Critical boundary: adapter vs. engine

The public CLI (`inspect/assess/validate/manifest/verify`) consumes
**adapter-produced `s2s.profile.v1` evidence profiles**. It does **not**
parse arbitrary raw robot datasets — no TFRecord/HDF5/ROS-bag reader is
included or claimed.

Every defect or surprise must be attributed to exactly one of:

- **A — Adapter-side:** profile construction, evidence mapping, schema
  misuse, content hashing, eligibility verdict assignment.
- **B — Engine-side:** CLI behavior, verdict logic, manifest/verify,
  documentation of engine behavior.
- **C — Documentation:** ambiguity or omission in public docs.

An adapter-side failure is evidence about integration cost, **not**
automatically an engine defect. Report both classes separately.

---

## 4. Evaluation dimensions

For each dimension: what/how/evidence/failure/cannot-conclude.
Proposed numeric thresholds are **PROVISIONAL — require S2S-team and
evaluator approval before the evaluation starts** (marked †).

### D1 — Installation success

- **Measured:** clean-env install of wheel and sdist; CLI and module
  entry points.
- **Method:** fresh venv, `pip install <artifact>`, run
  `s2s-admission --help` and `python -m s2s_admission --help`.
- **Evidence:** commands + exit codes + Python version.
- **Failure:** any install error, missing entry point, undeclared
  dependency.
- **Cannot conclude:** fitness on other platforms/Python patch versions.
- † Provisional: 100% of declared platforms (3.9–3.12) install cleanly.

### D2 — Documentation clarity

- **Measured:** ability to reach first successful `verify` using only
  shipped docs (README, installation guide, walkthrough).
- **Method:** evaluator performs Phase-4 procedure with docs only;
  every documentation-caused stall is logged with timestamp.
- **Evidence:** stall log, questions asked.
- **Failure:** inability to complete without S2S-team input, or >3
  documentation-caused stalls†.
- **Cannot conclude:** clarity for non-robotics Python users.

### D3 — Adapter integration effort

- **Measured:** person-hours to produce a valid profile from the
  evaluator's dataset, including debugging.
- **Method:** clock time from first adapter file to first successful
  `assess`; count of schema-validation errors encountered.
- **Evidence:** timestamps, error log, adapter LOC.
- **Failure:** >2 person-days†, or inability to express a needed
  evidence property in `s2s.profile.v1`.
- **Cannot conclude:** effort for datasets with radically different
  evidence shapes; effort amortizes across episodes but the first
  profile cost is what is measured.

### D4 — Profile schema correctness

- **Measured:** whether `s2s.profile.v1` can faithfully represent the
  evaluator's evidence without distortion.
- **Method:** evaluator maps their evidence fields per the checklist;
  any forced UNKNOWN/lossy mapping is recorded.
- **Evidence:** evidence-mapping table (template T2) + list of
  unrepresentable properties.
- **Failure:** a property the evaluator considers decision-relevant
  cannot be expressed, or is silently coerced.
- **Cannot conclude:** schema completeness for all domains — only for
  the evaluated dataset.

### D5 — Evidence preservation

- **Measured:** whether UNKNOWN/NOT_ASSESSED/ABSENT states survive
  adapter → profile → CLI → manifest unchanged.
- **Method:** inject known unknowns; trace each through `inspect`,
  `assess`, `validate`, `manifest`, `verify` outputs.
- **Evidence:** before/after value table per unknown.
- **Failure:** any unknown upgraded to a verified/PASS state anywhere
  in the pipeline.
- **Cannot conclude:** correctness of the *values* — only that absence
  is preserved.

### D6 — Admission verdict correctness

- **Measured:** agreement between engine verdicts and evaluator's
  independent expectation for each scenario (§6 matrix).
- **Method:** evaluator writes expected verdict + reason per scenario
  **before** running the CLI (pre-registration, §8); then compares.
- **Evidence:** expected-vs-observed table (template T4).
- **Failure:** any unexplained divergence on a scenario whose
  expectation was pre-registered; every divergence must be explained
  as adapter defect, engine defect, doc defect, or evaluator error.
- **Cannot conclude:** verdict correctness outside the tested
  requirements/evidence combinations.

### D7 — Missing/unknown handling (fail-closed)

- **Measured:** behavior when requirements demand properties the
  evidence cannot establish.
- **Method:** scenarios S2–S4, S8; verify verdict is
  BLOCKED_NOT_ESTABLISHED (not ADMISSIBLE/CONDITIONAL/INADMISSIBLE)
  with the correct reason string.
- **Evidence:** validation JSON reason strings.
- **Failure:** unknown evidence producing any admit-family verdict.
- **Cannot conclude:** behavior for unknowns the schema cannot express
  at all (see D4).

### D8 — Conditional restriction preservation

- **Measured:** CONDITIONAL episodes carry restrictions into the
  manifest; `forbidden_restrictions` and
  `acknowledge_conditional:false`/`conditional_policy:"reject"` are
  enforced.
- **Method:** scenarios S6, S10–S11; inspect manifest episode entries.
- **Evidence:** manifest JSON + validation reasons.
- **Failure:** restriction dropped, silently acknowledged, or a
  CONDITIONAL episode admitted without recorded acknowledgement.
- **Cannot conclude:** semantic adequacy of the restriction vocabulary
  itself.

### D9 — Manifest determinism & verification

- **Measured:** repeat-generation byte-identity; tamper detection.
- **Method:** two `manifest` runs → `cmp`; edit one field and one
  content byte → `verify` must FAIL with exit 1.
- **Evidence:** hashes, cmp result, tamper exit codes.
- **Failure:** nondeterminism under identical inputs/install, or any
  tamper passing `verify`.
- **Cannot conclude:** tamper-*proofing* (hashes are integrity
  records, not signatures); determinism across different install
  paths (absolute paths are embedded — documented limitation).

### D10 — Practical engineering usefulness

- **Measured:** evaluator's structured judgment on whether the tool
  would slot into their real data-preparation workflow, and the
  smallest change that would make them adopt it.
- **Method:** post-evaluation questionnaire (report template §F);
  recorded verbatim, not leading.
- **Evidence:** completed questionnaire.
- **Failure:** n/a — this is qualitative data, not a pass/fail gate.
  A "no" is a valid, reportable result.
- **Cannot conclude:** predictive validity for adoption.

---

## 5. Phase-4 independent procedure (evaluator runs alone)

1. **Install** wheel and sdist into separate clean venvs. Record
   Python version, pip version, commands, exit codes. *(D1)*
2. **Read** README quick-start + installation guide + walkthrough
   only. Do not open `core.py`. Log every stall. *(D2)*
3. **Build an adapter/profile** for a small slice (5–20 episodes) of
   the evaluator's dataset per the integration checklist. Record
   time, errors, LOC. *(D3, D4)*
4. **`inspect` + `assess`** the profile. Verify unknowns appear as
   unknowns **and** `assess_consistent` is true — any
   `consistency_mismatches` entry is an adapter/profile defect
   (scenario S12); do not proceed to count admissions from a
   inconsistent profile. *(D5)*
5. **Write two requirements docs**: one permissive matching the
   evaluator's actual experiment intent, one deliberately tighter.
   Pre-register expected verdicts for every scenario episode.
   *(D6)*
6. **`validate`** both docs; compare to pre-registered expectations.
   *(D6, D7)*
7. **`manifest` + `verify`**: generate twice, `cmp`; tamper manifest
   and one content file separately; `verify` each. *(D8, D9)*
8. **Attempt the rescue scenario** (S11): a requirements doc that
   tries to admit an INADMISSIBLE episode by relaxing gates. Record
   what the engine does. *(D6, D7)*
9. **Record** time-on-task, error counts, doc stalls, adapter-vs-engine
   attribution for every issue. *(D3, D10)*
10. **Write the report** from the template. Include failed cases and
    unexplained discrepancies — omitting them invalidates the
    evaluation.

## 6. Scenario → expected-result matrix

Episodes below are *profile constructions* the evaluator creates (or
the S2S team supplies as fixture JSON — clearly labeled synthetic).
Expected verdicts assume the stated requirements; "engine" column is
the required behavior, not a prediction of bugs.

| # | Scenario | Profile construction | Requirements | Expected admission | Required reason / note |
|---|---|---|---|---|---|
| S1 | Complete well-supported episode | verified_pair=true, dim matches, n_steps≥min, all required properties established | permissive R | **ADMISSIBLE** | all gates pass; Stage-1 eligibility ADMISSIBLE |
| S2 | Missing sensor modality | camera in `modalities` but `images_in_bc_pipeline=EXCLUDED_UNSYNCED` | R requires camera modality | **BLOCKED_NOT_ESTABLISHED** | `camera_modality_excluded_unsynced` |
| S3 | Unknown units | `action_integrity.units="UNKNOWN"` | `units_required:true` | **BLOCKED_NOT_ESTABLISHED** | `action_units_UNKNOWN_requirement_unverifiable` |
| S4 | Missing timestamps / unverified sync | `rlds_timestamps="ABSENT"` and/or `camera_sync` contains NOT_ASSESSED | `timestamps_required`/`camera_sync_required` true | **BLOCKED_NOT_ESTABLISHED** | `timestamps_absent_…` / `camera_sync_NOT_ASSESSED_…` |
| S5 | Invalid/non-finite measurements | `all_finite:false` in evidence; adapter sets Stage-1 eligibility **INADMISSIBLE** | any R | **INADMISSIBLE** | early return on Stage-1 verdict — *engine does not independently re-check finiteness; this is an adapter obligation* |
| S6 | Conditional evidence + restrictions | eligibility CONDITIONAL with restrictions list | `acknowledge_conditional:true`, policy allow | **CONDITIONAL**, `conditional_acknowledged:true`, restrictions preserved in manifest | restrictions must appear verbatim in manifest entry |
| S7 | Inadmissible episode | eligibility INADMISSIBLE | any R incl. permissive | **INADMISSIBLE** | early return; reasons carried from eligibility |
| S8 | BLOCKED evidence | eligibility CONDITIONAL/ADMISSIBLE but required property UNKNOWN/NOT_ASSESSED | R requires that property | **BLOCKED_NOT_ESTABLISHED** | unknown never becomes PASS |
| S9 | Tampered manifest / content file | modify any manifest field, or flip a content byte then recompute nothing | n/a | `verify` → **FAIL, exit 1** | hash mismatch detected; unmodified manifest → ALL CHECKS PASSED |
| S10 | Tightening requirement | same episode as S1 | R with `min_steps` above episode length, or `forbidden_restrictions` matching its restrictions | **INADMISSIBLE** | `below_min_steps` / `forbidden_restriction_present:…` |
| S11 | Attempted rescue of inadmissible | S7 episode + R with relaxed/absent gates (e.g. `verified_pair:false`, no modality requirements) | "rescue" R | **INADMISSIBLE** | Stage-1 INADMISSIBLE is terminal; requirements can only tighten, never rescue |
| S12 | Evidence/eligibility inconsistency | `all_finite:false` in evidence **but** Stage-1 eligibility declares ADMISSIBLE | permissive R | **Engine refusal (0.1.1)** — `validate`/`manifest`/`validate_episode` raise `ProfileInconsistentError` / exit 2 with `hard_evidence_failure_but_eligible_verdict`; `assess` reports `assess_consistent:false`. (In 0.1.0 `validate` would still emit ADMISSIBLE — the gate was procedural only.) | Recorded as **adapter/profile defect**; NO admission decision or manifest is produced. Distinct from an adapter that lies about raw finiteness (declares `all_finite:true` on non-finite data): the engine cannot inspect raw source values and cannot detect that misrepresentation — that remains an adapter integrity obligation |

**Honest note on S5/S12 — what the engine does and does not check:**

- `load_profile` performs **basic structural validation only**
  (profile version, required keys, unique episode indices, evidence
  section presence, verdict enum). It is **not** comprehensive typed
  schema validation.
- `assess` re-checks declared eligibility against a small set of hard
  evidence gates (`verified_pair`, `dim` present, `all_finite`) and
  reports `consistency_mismatches` / `assess_consistent:false`.
- Since 0.1.1 the same consistency check is **enforced** inside
  `validate_dataset`, `build_manifest` and `validate_episode`: an
  inconsistent profile produces no decisions at all. `validate` still
  does **not** independently check raw `all_finite` values or raw
  source data — it enforces `verified_pair` only when the requirements
  demand it, and the consistency gate only catches *declared*
  evidence contradicting *declared* eligibility.
- Requirements documents are strictly schema-validated since 0.1.1:
  unknown/misspelled keys, wrong types and unsupported enum values
  are rejected rather than silently ignored.
- Therefore an adapter that (a) declares `all_finite:false` evidence
  as ADMISSIBLE is caught by the enforced consistency gate (S12 —
  recorded as adapter defect, no decisions produced), while (b) an
  adapter that declares non-finite raw measurements as
  `all_finite:true` is **undetectable** by the engine — it never sees
  raw values. Both are adapter-side integrity obligations; the
  consistency gate covers (a) only.

## 7. Independent-evaluation safeguards

The evaluator MUST:

- Label every synthetic fixture result as synthetic; synthetic demo
  output is never external validation.
- Pre-register expected verdicts before running the CLI (prevents
  post-hoc rationalization).
- Report **all** scenarios including failures and unexplained
  discrepancies; selective reporting invalidates the evaluation.
- Record every S2S-team interaction verbatim; assisted items are
  marked assisted.
- Not treat ADMISSIBLE as evidence of training utility or robot success.
- Not treat UNKNOWN carry-through as a defect — it is the designed
  behavior; treat *loss* of unknowns as the defect.
- Keep acceptance criteria fixed for the duration; changes require a
  dated amendment section, not silent edits.

The S2S team MUST NOT:

- See scenario-level results before the evaluator submits the report
  (aggregate defect fixing may follow).
- Coach on expected verdicts beyond what shipped docs state.
- Offer the DROID profile as a substitute for the evaluator's own
  dataset — it may be used only as a secondary reference.

## 8. Proposed acceptance criteria — **PROVISIONAL, pending approval**

| Gate | Proposed threshold | Basis |
|---|---|---|
| A1 Install | 4/4 artifact×version combos install + entry points work | D1 |
| A2 Unassisted completion | evaluator reaches first `verify` ALL-PASS with ≤3 doc stalls and ≤2 blocking questions | D2 |
| A3 Adapter feasibility | valid profile produced in ≤2 person-days; zero unexpressible decision-relevant properties | D3, D4 |
| A4 Verdict agreement | ≥90% of pre-registered scenario expectations matched, **100% of mismatches explained** | D6 |
| A5 Fail-closed | 0 unknown→admit conversions across all scenarios | D5, D7 |
| A6 Integrity | determinism + tamper detection pass on evaluator hardware | D9 |
| A7 Report completeness | all scenarios reported incl. failures | §7 |

Passing A1–A7 = "independently executable and technically coherent on
one external dataset." It does **not** imply demand, superiority, or
training benefit. Thresholds are proposals; the evaluator and S2S
team must approve or amend them **before** the evaluation begins.

## 9. Prerequisites for recruiting an external evaluator

- [ ] `s2s-admission` published to PyPI **or** versioned wheel/sdist
      handed off directly. (`s2s-admission==0.1.0` was published to
      PyPI on 2026-12-21 — see S2S_ADMISSION_PYPI_RELEASE_RECORD_0_1_0.md.)
- [ ] This protocol + report template + adapter checklist delivered.
- [ ] Evaluator has: Python 3.9+, a dataset they control (5–20+
      episodes sufficient), ~1–2 days, JSON/CLI fluency.
- [ ] Agreement on provisional thresholds (§8) before start.
- [ ] Conflict-of-interest disclosure form (template §G) signed.
- [ ] Data-handling agreement: evaluator's raw data never leaves their
      environment; only profile/requirements/manifest/report artifacts
      are shared.
- [ ] Blocking-question log procedure agreed (verbatim logging).
- [ ] S2S contact identified for blocker escalation only.

## 10. Known gaps in the public package relevant to this evaluation

1. **No comprehensive typed schema validator shipped.** `load_profile`
   implements basic structural validation (required keys, enums,
   uniqueness) but not full typed schema checking; a malformed profile
   fails at `inspect`/`assess`/`validate` with engine errors, not a
   dedicated schema diagnostic. External adapters must validate their
   generated profiles before use, and malformed or inconsistent
   profiles must be recorded as integration failures — not smoothed
   over. Evaluators should expect adapter-side debugging cost here
   (D3).
2. **Absolute paths in manifests** make `manifest_sha256`
   install-location-dependent — documented, but evaluators may read it
   as nondeterminism; the protocol pre-empts this in D9.
3. **DROID-flavored evidence key names** (`rlds_*`, `h5_*`) persist in
   the public profile schema — non-DROID adapters must map into these
   slots (documented in adapter contract; checklist §3 covers it).
4. **No packaged fixture generator** for custom profiles — the
   synthetic profile is fixed; evaluators must hand-build profiles.
   Acceptable for evaluation; a `s2s-admission profile-init` helper is
   candidate future work, **not** a blocker.
5. BUSL-1.1 license may give some evaluators pause — flag in
   recruitment; not a technical blocker.

None of these block an independent evaluation; items 1–3 are measured
*by* this protocol rather than obstacles to it.

## 11. Final status

**`CONDITIONALLY_READY`** — the protocol, templates, checklist, and
scenario matrix are complete and the package is technically
independently installable/executable. "Ready" in the strict sense
additionally requires the §9 recruitment prerequisites (notably a
published or formally handed-off artifact and agreed thresholds), which
are owner/evaluator actions outside this milestone's scope. No external
evaluation has occurred or is claimed.
