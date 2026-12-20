# S2S Public Positioning — 8.2.4

## One-line product

**S2S provides evidence-based, experiment-specific admission and
reproducible provenance for human and robot interaction datasets.**

## Positioning pillars

1. **Evidence, not scores.** Admission decisions rest on per-dimension
   evidence records (provenance / action / observation / temporal /
   metadata). UNKNOWN and NOT_ASSESSED are explicit states — never
   silently upgraded.
2. **Experiment-specific.** The same dataset yields different admission
   outcomes under different requirements documents — demonstrated
   publicly on the synthetic profile (R1/R2/R3 divergence) and
   internally on DROID (76+4 / 80-blocked / 76+24-rejected).
3. **Reproducible.** Deterministic manifests, self-hashes, independent
   verification with content re-hashing. Byte-identical manifests
   reproduced across machines and environments.
4. **Honest boundaries.** Fail-closed semantics: unverifiable
   requirements produce BLOCKED_NOT_ESTABLISHED, not silent passes.

## Audience

Robotics/ML engineers who must decide which interaction-data records
enter a training run and need an auditable, replayable answer.

## What S2S is NOT (positioning guardrails)

- Not a robot-safety certification product.
- Not a model trainer or policy learner.
- Not a universal data-quality oracle or selection-utility winner.
- Not an independent certification authority — internal technical
  validation only until external pilots run.

## Surface map (public)

| Surface | Install | Audience |
|---|---|---|
| `s2s-certify` / `s2s-refinery` | `pip install s2s-certify` | IMU/motion-sensor diagnostics |
| `s2s-admission` | repo checkout, `python -m s2s_admission` | Dataset admission MVP (synthetic demo public; DROID profile internal) |
| `experiments/` | n/a | Research artifacts — not product guarantees |

## Claims discipline

Every public statement maps to one of: (a) internally validated
mechanism, (b) synthetic demonstration, (c) explicitly labeled research
result including negative ones. See `S2S_PUBLIC_CLAIMS_AUDIT_8_2_4.md`.
