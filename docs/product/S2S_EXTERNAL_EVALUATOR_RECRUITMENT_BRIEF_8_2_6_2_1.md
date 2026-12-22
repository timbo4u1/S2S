# S2S External Evaluator Recruitment Brief — 8.2.6.2.1

**Status: DRAFT — not sent, not approved for sending.** Internal use
only until the owner reviews.

---

## 1. What S2S is asking for

An independent robotics / embodied-AI engineering team to evaluate the
`s2s-admission` package against **a dataset the evaluator controls** —
following a written protocol end-to-end without S2S-team coaching.

This is a **technical evaluation, not a pilot sales engagement**. There
is no procurement, no endorsement implied, no exclusivity, and no
commitment beyond the evaluation scope below.

## 2. Who should evaluate

A team that:

- Collects or controls real robot interaction trajectories
  (teleoperation, human demonstration, or instrumented human data).
- Works with state/action and ideally camera/multimodal observations.
- Can allocate ~1–2 engineering days.
- Has Python 3.9+ and can write JSON adapters.
- Is independent of the S2S project.

Academic labs, dataset-owning research groups, and robotics startups
with their own collection pipelines all qualify. See
`S2S_EXTERNAL_EVALUATOR_CANDIDATES_8_2_6_2_1.md` for the researched
prospect list.

## 3. Scope of work requested

| Item | Detail |
|---|---|
| Dataset slice | 5–20 episodes from evaluator's own data |
| Adapter | Evaluator constructs an `s2s.profile.v1` profile per the integration checklist |
| Commands | `inspect`, `assess`, `validate` (≥2 requirements docs), `manifest`, `verify` |
| Scenarios | All 12 protocol scenarios where applicable, incl. deliberate unknowns, conditional restrictions, and tamper tests |
| Expectations | Pre-registered expected-vs-observed verdicts **before** running the CLI |
| Report | Completed report template — sanitized, no raw data |
| Effort | ~1–2 engineer-days total |

## 4. What stays private

- The evaluator's raw dataset **never leaves their environment**.
- Only the profile JSON, requirements docs, manifests, and the
  sanitized report are shared with S2S.
- No credentials, private paths, or identifying operator metadata in
  shared artifacts.
- Evaluator identity is not published without explicit written
  permission.

## 5. What S2S provides

- `s2s-admission` package artifact (wheel/sdist) + SHA-256 checksums —
  **`s2s-admission==0.1.0`, published on PyPI 2026-12-21**; see
  publication status below.
- Installation guide, evaluation protocol, report template, adapter
  integration checklist.
- A technical contact for **blocking questions only**; all questions
  are logged verbatim and marked items are flagged "assisted".

**Not provided:** engineering support beyond the agreed scope, custom
adapters, dataset conversion services, or training/integration help.

## 6. What the evaluation cannot establish

- That admission improves model training or robot task success.
- That ADMISSIBLE episodes are intrinsically "good" data.
- Generalization beyond the evaluated dataset.
- Commercial value or willingness to pay.
- Any claim about the bundled synthetic demo — it demonstrates
  mechanics only, not real-data validity.

## 7. Publication status (honest disclosure)

| Channel | Status |
|---|---|
| Public repo `github.com/timbo4u1/S2S` | Public; `admission-dist/` merged on `main` |
| PyPI `s2s-admission` | **PUBLISHED 2026-12-21** — `s2s-admission==0.1.0`; see `S2S_ADMISSION_PYPI_RELEASE_RECORD_0_1_0.md`. (404 as of 2026-12-20 at drafting.) |
| Handoff artifact | Versioned wheel/sdist with SHA-256 (see handoff checklist); PyPI release is preferred for new handoffs |

`python -m pip install s2s-admission==0.1.0` now works from PyPI.
Checksummed wheel/sdist handoff remains available as fallback.

## 8. Licensing flag

The package is licensed **BUSL-1.1** (same as the repository) — a
source-available license, not OSI open source. `s2s-admission==0.1.0`
has been published to PyPI under these terms; evaluators should
review the LICENSE in the repository before beginning. S2S makes no
legal determination, and no license change is currently promised.

## 9. Safeguards (summary — full text in protocol §7)

- Evaluator controls/is licensed to use the dataset.
- No raw third-party data transfer to S2S.
- Pre-registered expectations before CLI execution.
- All 12 scenarios reported where applicable; failures retained.
- Adapter-side vs engine-side defects distinguished.
- All S2S assistance logged verbatim.
- COI disclosure required.
- Evaluator identity/results published only with explicit permission.
