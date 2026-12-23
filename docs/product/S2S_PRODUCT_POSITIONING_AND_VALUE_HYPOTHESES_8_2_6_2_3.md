# S2S Product Positioning & Value Hypotheses — 8.2.6.2.3

**Date:** 2026-12-20 · Distinguishes **implemented+tested** facts from
**hypotheses** and **recommendations**. No market validation is claimed.

## 1. Product hypothesis (primary)

> **"S2S Admission Gate — evidence-based, experiment-specific admission
> and provenance for robotics training datasets."**

One sentence of what it is: a fail-closed decision layer that takes an
evidence profile + an experiment's requirements document and emits
per-episode admission verdicts plus a verifiable training manifest.

One sentence of what it is NOT: a data platform, a dataset parser, a
quality score, a trainer, or a certification body.

## 2. What is implemented vs. what is hypothesized

### Implemented and internally tested (facts)

| Capability | Status | Evidence |
|---|---|---|
| Four verdicts (ADMISSIBLE/CONDITIONAL/INADMISSIBLE/BLOCKED_NOT_ESTABLISHED) | implemented, tested | `validate_episode`; 18 public tests; DROID pilot 76/4/20 |
| Requirements tighten-only semantics | implemented, tested | early-return on Stage-1 INADMISSIBLE; forbidden_restrictions; conditional ack |
| Unknown/NOT_ASSESSED never → PASS | implemented, tested | `blocked()` paths; R2 synthetic {4 BLOCKED} |
| Conditional restriction preservation in manifest | implemented, tested | manifest entries carry restrictions; verify re-checks |
| Deterministic manifest + tamper-evident verify | implemented, tested | byte-identical repeat; tamper → exit 1 (all install tests) |
| Content SHA-256 provenance | implemented, tested | `content_sha256` re-hashed by verify |
| Local-first, stdlib-only, py3.9+ | implemented, tested | zero deps; clean-venv installs 3.9/3.11 |
| assess consistency check | implemented, tested | flags declared-evidence contradictions |

### Implemented but NOT independently validated

| Capability | Gap |
|---|---|
| Verdict correctness on real external data | only DROID (internal) + synthetic (mechanics) |
| Adapter contract usability by third parties | contract documented; no external adapter exists |
| Manifest usefulness to downstream trainers | no training integration tested |
| Documentation sufficiency for unassisted use | internal review only |

### Hypotheses (unproven — the product bet)

- H1: teams curating robot data experience recurring pain deciding
  "which episodes may enter experiment X."
- H2: that pain is currently solved by ad-hoc scripts that are
  error-prone, non-reproducible, and non-auditable.
- H3: the adapter construction cost is amortized across episodes and
  experiments.
- H4: auditable manifests have standalone value (reproducibility,
  review, compliance-adjacent traceability).
- H5: buyers exist who pay for decision auditability, not just data
  storage/visualization.

Each hypothesis has a **falsification path** in the contingency plan
(doc 3). None is asserted as true.

## 3. Target customer segments (ranked by fit × problem severity)

| Rank | Segment | Why | Caveat |
|---|---|---|---|
| 1 | **Embodied-AI / robot-learning research groups** running multiple experiments on shared datasets | Highest experiment-requirements diversity → admission actually varies; academic budget sensitivity favors free/local tools | Low willingness to pay; grant cycles |
| 2 | **Robotics AI companies with own collection pipelines** (e.g., TRI-ML-type orgs) | Real data + real QA burden + stated data-quality research pillars | Procurement friction; may build in-house |
| 3 | **Dataset providers / data-infrastructure teams** | Admission as a product feature for their customers | Needs platform integration, not a CLI |
| 4 | **Robotics startups** | Acute curation pain, small teams | Least budget; highest churn risk |

**Most plausible first customer:** a research group or small data-
infrastructure team that already writes per-experiment filtering
scripts and has felt the reproducibility/audit pain. Not a platform.

## 4. Buyer / user / stakeholder map

| Role | Who | What they care about |
|---|---|---|
| Economic buyer | lab PI / engineering lead / data-platform owner | cost, risk, reproducibility |
| Technical decision maker | senior robotics engineer / data engineer | correctness, integration cost, auditability |
| Daily user | ML engineer preparing training sets | speed, clear verdicts, fewer surprises |
| Affected stakeholder | anyone reproducing or reviewing an experiment | can the manifest be re-verified? |

## 5. Job to be done

> "When I need to train on dataset D for experiment E, give me an
> auditable, reproducible list of which episodes E may actually use —
> and prove later that the list is what I used."

**Alternatives today:** manual review; per-experiment Python QA scripts;
format/versioning tools (DVC, LeRobot); inspection platforms (Foxglove,
Rerun, FiftyOne); internal admission policies enforced socially.

**What S2S replaces/improves:** the *decision + proof* step, not the
inspection or storage steps. It is deliberately narrow.

## 6. Value hypotheses (measurable, no invented savings)

| Metric | Hypothesis | How the eval measures it |
|---|---|---|
| Dataset-qualification time | S2S reduces per-experiment filtering effort vs. scripts | evaluator logs hours (D3/T5) |
| Undetected evidence inconsistencies | fail-closed verdicts catch what scripts miss | scenario mismatches (D6) |
| Manifest reproducibility | same inputs → same manifest, re-verifiable | D9 determinism/tamper |
| Cross-experiment reuse | one profile serves many requirements docs | evaluator writes ≥2 R docs |
| Decision traceability | every admission has reasons + verifiable manifest | report §E/§I |

No financial savings are claimed or estimated.

## 7. Documented limitations (must travel with every claim)

- CLI consumes **adapter-produced profiles**; does not parse raw
  datasets.
- `load_profile` = structural checks only; no comprehensive typed
  schema validation.
- (0.1.1) `assess` consistency is now enforced inside `validate`/
  `manifest`; requirements documents are strictly schema-validated.
  Prior to 0.1.1 `validate` did not enforce assess consistency.
- Engine cannot verify an adapter truthfully represents raw
  measurements.
- Absolute paths → install-location-dependent manifest hashes.
- Evidence schema retains DROID-oriented key conventions.
- BUSL-1.1 needs owner confirmation; possible adoption friction.
- **S2S does not independently certify raw-data truth.**

## 8. Differentiation summary (honest)

For every claimed advantage: implemented ✓ / tested ✓ / unvalidated ? /
what evidence would establish it.

| Claimed advantage | Impl | Tested | Unvalidated | Establishing evidence |
|---|---|---|---|---|
| Experiment-specific admission | ✓ | ✓ internal+synthetic | real external data | completed external eval |
| Fail-closed unknowns | ✓ | ✓ | external datasets | scenario results |
| Auditable manifests | ✓ | ✓ | downstream trust | evaluator reuse intent |
| Lower qualification effort | — | — | entirely | time-on-task data |
| Fewer missed inconsistencies | ✓ mechanism | synthetic only | real data | defect/issue log |
| Reproducibility | ✓ | ✓ per-install | cross-install semantics | documented limitation stands |
