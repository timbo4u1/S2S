# Fault-Injection Protocol v1 (Milestone 6A)

Deterministic, in-memory fault injection for detector-validity
evaluation. Original datasets are NEVER mutated — every faulted
example is a copy constructed at evaluation time. This document is
the injection spec referenced by the preregistration; it does not
modify detector code, thresholds or laws.

## 1. Fault catalogue

| id | fault | construction | severities | evidence scope |
|---|---|---|---|---|
| F1 | isolated spike | add offset to one accel axis, 1 sample | +5, +20, +50 m/s² | single window |
| F2 | multi-sample spike | same offset over k consecutive samples | k=2,3 × +20 m/s² | single window |
| F3 | step/bias shift | add constant bias from sample s onward | +1, +2, +5 m/s² (common-mode and per-axis) | single window (boundary law); magnitude context may need session |
| F4 | signal splice | replace tail with independent recording | other-subject second half; same-subject different trial | single window (intra-window); cross-window continuity for boundary cases |
| F5 | repeated/frozen samples | repeat one 6-channel sample for k samples | k=8, 16, 32 | single window |
| F6 | timestamp gap | delete m samples (or stretch dt) | m=1, 3, 10 | single window for large m; small m may need session context |
| F7 | timestamp jitter | perturb timestamps, keep monotonic | σ=1, 3, 6 ms | session context preferred; single-window largely insensitive |
| F8 | sampling-rate inconsistency | timestamps imply wrong fs | 50 Hz labels on 100 Hz data; non-uniform dt | single window |
| F9 | unit mismatch | accel in g passed as m/s²; gyro deg/s as rad/s; accel ÷9.81 | binary per unit pair | single window (physics implausibility); metadata layer for declarations |
| F10 | unsupported unit metadata | adapter declares unknown/unsupported units | n/a | package/adapter layer — PhysicsEngine has no unit input; MUST be gated upstream |

Severity levels: where physically meaningful each fault has ≥3
levels (spike magnitude, freeze length, gap size, jitter σ, step
magnitude, scale factor). Binary faults (unit errors, unsupported
metadata) are inherently single-level; severity is recorded as the
magnitude of the unit error (e.g. ×9.81, ×57.3).

## 2. Required provenance per injected example

Every injected window MUST carry:

- `source_identity`: dataset, subject, trial/episode, window index,
  sample_start, original n_samples.
- `injection`: fault id, severity, location (sample index / axis /
  timestamp rule), RNG seed.
- `hashes`: SHA-256 of original window payload and of the faulted
  payload (canonical JSON of timestamps_ns/accel/gyro).
- `ground_truth`: `valid` | `corrupted` (+ fault id) — assigned at
  injection time, never inferred from detector output.
- `context_requirement`: `single_window` | `session` | `metadata`.

Original datasets are read-only inputs; injection happens in memory.

## 3. Evidence-scope rules

- `single_window`: F1, F2, F5, F8, F9 — decidable from one window.
- `session`: F3 (step context), F6 small-m, F7 — require neighboring
  windows or session timestamps to be meaningful; single-window
  evaluation MUST mark these NOT_ASSESSED rather than guess.
- `metadata`: F10 — only the adapter/package layer can detect;
  PhysicsEngine MUST return NOT_ASSESSED, never PASS.

## 4. Known detector limitations (carried into preregistration)

- Timestamp jitter σ≤6 ms and gap m≤3 are expected near-invisible to
  single-window laws (baseline: 0% detection).
- Unit errors are weakly detected (5–17% primary).
- Stillness vs freeze is irreducible single-window.
- If a fault cannot be reliably distinguished from valid data under
  available evidence, it is recorded as a limitation — no certainty
  is invented.
