# S2S Product Roadmap Decision Matrix — 8.2.6.2.3

Ranks candidate product components by value hypothesis, effort,
dependency, risk, and current evidence. **Necessary reliability work is
separated from speculative features.** Nothing here is implemented in
this milestone.

## Scoring (coarse, ordinal)

Value / Effort / Risk / Evidence each 1–3 (3 = high). "Dependency" lists
what it needs first. No false precision.

## Candidate components

| # | Component | Value | Effort | Risk | Evidence today | Dependency | Verdict |
|---|---|---|---|---|---|---|---|
| R1 | Existing CLI (`s2s-admission`) | 2 | — | low | strong (tested) | — | **KEEP — the product** |
| R2 | Python SDK (importable API) | 2 | 2 | low | moderate | R1 stable | **Later — only if eval shows programmatic demand** |
| R3 | Comprehensive profile validator | 3 | 2 | low | gap confirmed (structural-only today) | — | **NECESSARY — reliability, not feature** |
| R4 | Trusted source-verification adapters | 3 | 3 | med | contract doc only | R5 first | **NECESSARY for real use — but build ONE, evidence-gated** |
| R5 | Reference LeRobot or RLDS adapter | 3 | 2 | med | format docs exist | — | **TOP evidence-gated build — triggers on Scenario C (≥2 cite adapter cost)** |
| R6 | One-command fail-closed orchestration (`s2s-admission run`) | 2 | 1 | low | commands already compose | — | **Small win — cheap, do if eval shows CLI friction** |
| R7 | CI/GitHub Actions integration | 2 | 1 | low | — | R6 | **Later — recurring-value signal needed** |
| R8 | Requirements/policy management (versioned R registry) | 2 | 2 | med | R docs are loose JSON | schema decision | **Later — only if teams manage many R docs** |
| R9 | Self-hosted audit history | 2 | 2 | med | manifests already verifiable | R3 | **Later — audit-trail demand unproven** |
| R10 | Hosted dashboard/registry | 3 | 3 | high | none | everything | **DO NOT BUILD — speculative, platform-scale effort** |

## Necessary vs. speculative

**Necessary (reliability/usability, independent of market outcome):**
- R3 schema validator — the single biggest correctness gap; cheap-ish,
  reduces adapter-side failure modes the protocol already measures.
- R4+R5 one reference adapter — the integration barrier; build **one**
  (LeRobot or RLDS), evidence-gated on Scenario C.
- Version bump + regression tests for any defect found (Scenario F).

**Speculative (require external evidence first):**
- R2 SDK, R7 CI integration, R8 policy registry, R9 audit history —
  each needs a demonstrated recurring-use signal.
- R10 hosted platform — explicitly deferred; contradicts the
  local-first/zero-dep positioning that is currently the differentiator.

## Smallest product that could demonstrate recurring value

> **`s2s-admission` CLI + ONE reference adapter (LeRobot or RLDS) +
> schema validator — installable, runnable on a real public dataset,
> emitting verifiable manifests.**

That is the minimum that removes the two known adoption barriers
(integration cost, trust in profile correctness) without platform
ambition. Everything else waits for external evidence.

## Feature that should NOT be built yet

- Hosted dashboard/registry (R10) — largest effort, highest risk,
  zero evidence, and it would abandon the local-first differentiator.
- Multi-adapter breadth — one reference adapter proves the pattern;
  breadth follows demand.
- Selection/scoring policies — explicitly out of scope; admission ≠
  quality ranking, and inventing one would violate frozen semantics.

## Decision triggers mapped to roadmap

| External signal | Unlocks |
|---|---|
| ≥2 evaluators cite adapter cost | R5 reference adapter |
| Eval completes, reuse intent expressed | R2 SDK consideration, PyPI publication |
| Recurring per-experiment R-doc management cited | R8 policy registry |
| Audit-trail/review workflow cited | R9 audit history |
| No completed eval by day 45 | none — suspend per contingency G4 |
