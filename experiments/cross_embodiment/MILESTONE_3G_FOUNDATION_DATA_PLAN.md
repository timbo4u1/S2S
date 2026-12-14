# Milestone 3G — Explainable Foundation Data Readiness and Selection

**Status:** planning document. No implementation, no engine changes, no
experiments. Supersedes nothing; extends the 3D evidence-contract lineage
and consumes the 3G.0 feasibility audit
(`MILESTONE_3G_FEASIBILITY_AUDIT.md`).

**Central thesis (frozen for this milestone):**

> S2S makes embodied data understandable, traceable and suitable for
> declared future learning purposes by assessing provenance, temporal
> integrity, physical validity, semantic observability, compositional
> evidence and uncertainty and missingness. S2S does not identify the
> universally best human or robot
> action; it selects and describes evidence-bearing foundation data that
> future ML and robotics systems can use, extend and integrate
> responsibly.

**Terminology inherited (binding):** `PASS` / `WARNING` / `REJECTED` /
`NOT_ASSESSED`; acquisition states `AVAILABLE` / `PARTIAL` /
`RAW_UNAVAILABLE`; `NOT_ASSESSED` never silently becomes `PASS`; missing
evidence is reported, not imputed.

---

## 1. Evidence model — per-segment evidence profile

An **evidence segment** is the atomic unit of assessment: a contiguous,
provenance-traceable span of one acquisition stream (or a declared
multi-stream bundle) with a fixed windowing rule. Every segment receives a
profile with six orthogonal dimensions. Dimensions are reported
independently; **no universal quality score and no merged numerical
ranking is produced** (consistent with scoring-v2 law semantics and the
3D contract's refusal to collapse evidence).

For each dimension: what is assessed, required source evidence, applicable
checks, status conditions, limitations, downstream implications.

### 1.1 Provenance

- **Assesses:** can this segment be traced to a source artifact, adapter,
  and acquisition event?
- **Required evidence:** stable source locator (path/URI/source_id),
  content hash where available, adapter name+version, acquisition
  metadata (device, placement, session), declared schema/units.
- **Checks:** locator resolvable; hash verifies; adapter version recorded;
  units declared (never inferred from signal magnitude); device/stream
  identity preserved.
- **PASS:** fully traceable end-to-end.
- **WARNING:** traceable but with documented gaps (e.g. missing hash on a
  streaming source, derived-not-raw provenance).
- **REJECTED:** untraceable, unverifiable hash mismatch, or fabricated
  provenance.
- **NOT_ASSESSED:** provenance fields absent.
- **Limitations:** provenance certifies origin, not correctness.
- **Downstream:** REQUIRED for any training use; a REJECTED-provenance
  segment is inadmissible everywhere.

### 1.2 Temporal integrity

- **Assesses:** does the segment's time base support the declared
  analysis? Sampling stability, monotonicity, gaps, duplicates, clock
  domain identity.
- **Required evidence:** timestamps or a verified sample-index→time
  mapping; declared clock domain(s); sampling-rate specification.
- **Checks:** monotonic non-decreasing timestamps; gap/dropout detection
  (e.g. c-mhad `trial_audit.csv` pattern); duplicate handling;
  rate-vs-Nyquist sufficiency per declared use; cross-stream clock-domain
  consistency where multiple streams are bundled.
- **PASS:** intact clock, gaps within declared tolerance or explicitly
  flagged.
- **WARNING:** recoverable irregularities (documented dropouts, jitter
  within bounds, rate marginally sufficient).
- **REJECTED:** non-monotonic timestamps, unbridgeable gaps, wrong clock
  domain assumed.
- **NOT_ASSESSED:** no temporal metadata at all.
- **Limitations:** integrity ≠ synchronization accuracy; ±1-frame-class
  association uncertainty (cf. 3F.3 E2) stays a declared bound.
- **Downstream:** REJECTED blocks sequence-level uses; WARNING permits
  use with the irregularity propagated into uncertainty.

### 1.3 Physical validity

- **Assesses:** does the signal obey the physical laws appropriate to
  the modality and embodiment? (Current engine: 16-law PhysicsEngine;
  IMU-only coverage ~10–12/16 depending on rate/segment calibration.)
- **Required evidence:** raw signal in declared units; sensor placement/
  segment for law calibration; companion modalities where laws require
  them (EMG→newton, PPG cert→bcg, thermal→joule).
- **Checks:** the existing law battery, unchanged; law statuses reported
  individually — never collapsed beyond the existing tier semantics.
- **PASS/WARNING/REJECTED/NOT_ASSESSED:** inherit law-level tri-state;
  dimension status = worst assessed law status with WARNING if any law
  WARNING-equivalent (low-confidence pass) exists; NOT_ASSESSED if no
  law assessable.
- **Limitations:** law coverage is modality- and rate-dependent
  (e.g. powerline needs ≥125 Hz, resonance needs calibrated segment);
  NOT_ASSESSED laws are never counted as passes; physics validity does
  not imply semantic correctness.
- **Downstream:** per-use-case mandatory/optional (see §3).

### 1.4 Semantic observability

- **Assesses:** is the segment interpretable as evidence of a declared
  action/movement concept? Label quality, action boundaries, observability
  of the relevant degrees of freedom.
- **Required evidence:** action/activity labels with provenance
  (human-annotated, protocol-defined, or derived-with-method); segment
  boundary metadata; sensor-placement adequacy for the action class.
- **Checks:** label presence and source; boundary confidence; whether
  the modality can physically observe the action's discriminative
  degrees of freedom (e.g. waist IMU cannot resolve finger gestures);
  label–signal consistency spot checks.
- **PASS:** verified label + adequate observability.
- **WARNING:** label present but weak provenance, coarse boundaries, or
  marginal observability.
- **REJECTED:** label demonstrably inconsistent with signal, or action
  unobservable in this modality.
- **NOT_ASSESSED:** no label semantics declared.
- **Limitations:** observability is modality-relative; a segment can be
  physically perfect yet semantically empty.
- **Downstream:** gates label-dependent uses only.

### 1.5 Compositional evidence

- **Assesses:** can this segment participate in sequences and transitions
  — is there evidence about what precedes/follows and under what
  preconditions?
- **Required evidence:** session/episode ordering; neighboring-segment
  references; declared action-phase or contact/outcome metadata where
  relevant; transition-support evidence (§4).
- **Checks:** sequence position known; predecessor/successor segments
  resolvable; boundary conditions documented; transition graph support
  where claimed.
- **PASS:** full ordering + resolvable neighbors + declared context.
- **WARNING:** ordering known but context partially missing.
- **REJECTED:** sequence claims contradicted by evidence.
- **NOT_ASSESSED:** segment isolated with no sequence metadata.
- **Limitations:** measurement continuity ≠ action composability (§4);
  the project does **not** currently support full action composition —
  this dimension reports evidence availability, not inferred affordances.
- **Downstream:** gates sequence/action-sequence uses.

### 1.6 Uncertainty and missing information

- **Assesses:** what is unknown, degraded, or imputed? Aggregates
  per-dimension NOT_ASSESSED/WARNING counts, missing-modality lists,
  association bounds, derived-vs-raw flags.
- **Required evidence:** the other five dimensions' outputs plus
  acquisition-state (`PARTIAL` etc.) and exclusion reasons.
- **Checks:** completeness accounting; missingness-by-reason counts;
  uncertainty bounds (e.g. ±1-frame association); derived-data
  provenance flags (e.g. derived-BPM ≠ raw PPG).
- **Status:** dimension is a structured report, not a single verdict —
  it carries `missing_dimensions`, `degraded_dimensions`,
  `excluded_reasons`, and bounded-uncertainty declarations.
- **Limitations:** uncertainty reporting cannot create evidence.
- **Downstream:** mandatory disclosure in every selected view; high
  missingness restricts high-assurance uses.

### 1.7 Evidence scope and inheritance

Evidence is produced at a specific **scope** in the hierarchy:

```
dataset → participant → session → device/stream → segment → transition
```

Every evidence item records:

- **Scope measured/verified at** — the finest scope where the check
  actually ran (e.g. physical-validity laws run per segment; dataset
  license/provenance verified at dataset scope).
- **Source artifact** — the file/record the evidence derives from.
- **Relevant identifier** — e.g. segment `window_id`, subject ID,
  stream name, dataset digest.
- **Inheritance** — whether the item is inherited from a parent scope,
  whether inheritance is permitted for that evidence type, and the
  limitations of the inherited claim.

Inheritance rules:

- Dataset-scope evidence (license, acquisition protocol, documented
  unit spec) may inform participant/session scopes **only** through
  declared adapter mappings; it never implies segment-level validity.
- Session/device-scope calibration facts (e.g. "sensor outputs m/s²")
  may be inherited by segments of that device **only** when the
  segment's provenance links it to that device/stream.
- Segment-scope evidence (law results, gap flags) is never inherited
  upward or sideways; each segment is assessed on its own signals.
- Transition-scope evidence applies only to the declared edge, never
  to its endpoint segments.
- An inherited item always carries its origin scope and limitation;
  consumers must be able to distinguish measured vs. inherited
  evidence. Where inheritance is not permitted, the dimension is
  `NOT_ASSESSED` — not assumed.

### 1.8 Evidence Passport (main output)

The **versioned, machine-readable S2S Evidence Passport** is the primary
output of foundation-data assessment (not implemented in this plan). Each
segment passport links:

- provenance record (source artifact, hashes, adapter, units);
- per-dimension evidence results with scope/inheritance metadata (§1.7);
- physical and temporal limitations and bounded uncertainties;
- semantic-observability evidence (labels, boundaries, observability);
- compositional evidence (sequence position, transition-edge support);
- use-case-specific readiness verdicts (§2) with reason codes;
- inclusion/exclusion/conditional reason codes for every corpus layer.

The passport is the single auditable object from which all selected
views are derived; views never contain information absent from passports.

---

## 2. Use-case-specific readiness

Same segment, different verdicts. A segment unsuitable for robot
behavior cloning may be fully admissible for inertial pretraining.
Readiness is a **declared-use-case verdict**, not a global grade.

| Dimension | Inertial pretraining | Human activity learning | Action-sequence learning | Robot behavior cloning | Contact-aware manipulation |
|---|---|---|---|---|---|
| Provenance | mandatory | mandatory | mandatory | mandatory | mandatory |
| Temporal integrity | mandatory | mandatory | mandatory (+sequence continuity) | mandatory (+control-rate semantics) | mandatory (+contact-event timing) |
| Physical validity | mandatory (IMU laws) | mandatory (IMU laws) | mandatory | mandatory (embodiment-calibrated) | mandatory (+contact/dynamics laws) |
| Semantic observability | optional | mandatory | mandatory (+phase labels) | mandatory (task semantics) | mandatory (+contact/object state) |
| Compositional evidence | optional | optional | mandatory | mandatory (trajectory completeness) | mandatory (precondition/outcome) |
| Uncertainty | mandatory report | mandatory report | mandatory report | mandatory report | mandatory report |

Rules — four distinct use-case readiness outcomes. Underlying evidence
statuses (`PASS`/`WARNING`/`REJECTED`/`NOT_ASSESSED`) are always preserved
alongside the verdict; the verdict never overwrites or merges them.

- All mandatory dimensions `PASS` (optional dimensions unrestricted) ⇒
  **`ADMISSIBLE`**.
- Any mandatory dimension `WARNING`, none `REJECTED`/`NOT_ASSESSED`, and
  the declared use-case policy permits warnings ⇒ **`CONDITIONAL`**
  (usable only with the declared caveats propagated).
- Any mandatory dimension `NOT_ASSESSED` (and none `REJECTED`) ⇒
  **`BLOCKED_NOT_ESTABLISHED`** — the evidence needed for this use case
  was never produced. This is an evidence-coverage statement, **not** a
  claim of physical defect, and says nothing about other use cases.
- Any mandatory dimension `REJECTED`, or a check demonstrating failure ⇒
  **`INADMISSIBLE`** for that use case.
- Optional dimensions may be `NOT_ASSESSED` without affecting the
  verdict.
- Per-use-case verdicts are computed independently; there is **no
  global usability verdict**. A segment `INADMISSIBLE` or
  `BLOCKED_NOT_ESTABLISHED` for one use case remains fully eligible for
  re-evaluation under another.

**Exceptions (explicit):**

- Provenance `REJECTED` ⇒ `INADMISSIBLE` for *every* use case (origin
  unverifiable); this is the only cross-use-case block.
- A use-case policy may declare a stricter rule (e.g. "no WARNING on
  temporal integrity for contact-aware manipulation"), recorded in the
  profile; policies may not weaken the `NOT_ASSESSED`⇒blocked or
  `REJECTED`⇒inadmissible defaults.
- `BLOCKED_NOT_ESTABLISHED` segments are retained in the assessed corpus
  and become eligible if the missing evidence is later produced.

---

## 3. Compositional readiness (formal)

Four distinct levels — never conflated:

1. **Measurement continuity** — within-window signal integrity
   (existing IMU laws + temporal integrity).
2. **Temporal sequence continuity** — ordered windows/segments within
   one acquisition form a coherent timeline (no unbridgeable gaps;
   clock domain consistent).
3. **Action-segment composability** — segments can be concatenated into
   declared action sequences when phase/boundary evidence supports it.
4. **Cross-embodiment semantic correspondence** — a human and a robot
   segment may refer to the same *task/action concept* — only when
   semantics are independently evidenced on both sides (3D contract
   `relationships` machinery; `NOT_ASSESSED` by default).

**Directed action-transition graph** `G = (V, E)`:

- `V` = action/phase segments with evidence profiles.
- `E(a→b)` exists **only if** evidence supports: (i) `a`'s declared end
  conditions, (ii) `b`'s declared preconditions, (iii) shared context
  (object state, contact mode, phase). Each edge carries its evidence
  basis and a `NOT_ASSESSED` marker for any unsupported condition.
- Missing object state / contact / phase / outcome ⇒ that edge
  condition is `NOT_ASSESSED`; an edge with any mandatory `NOT_ASSESSED`
  condition is **unsupported**, not assumed.
- **Current capability statement:** the project supports levels 1–2 and
  partial level 3 evidence *reporting*. Level 4 and full level-3 edge
  support are NOT_ASSESSED until adapters supply the required metadata.
  No claim of full action composition is made.

---

## 4. Selection principles

Selection produces **views**, never destroys data. Corpus layers:

1. **Raw source corpus** — immutable; selection never modifies it.
2. **Evidence-assessed corpus** — raw + evidence profiles.
3. **Use-case-specific selected views** — filtered by §2 rules plus
   coverage/diversity objectives.
4. **Explicitly excluded / conditionally usable segments** — retained
   with reason codes, re-eligible if requirements change.

Selection priorities (ordered):

1. Evidence-backed admissibility for the declared use case.
2. Coverage of verified actions/movement patterns.
3. Diversity across participants, contexts, embodiments.
4. Preservation of rare-but-valid patterns (no diversity collapse).
5. Provenance and uncertainty traceability.
6. Supported sequence/transition relationships.

**Reason codes** — every inclusion, warning, and exclusion carries a
machine-readable code, e.g. `ADMISSIBLE:UC_OK`,
`CONDITIONAL:WARN_TEMPORAL_GAP`,
`BLOCKED_NOT_ESTABLISHED:SEMANTIC_NOT_ASSESSED`,
`EXCLUDED:MANDATORY_NOT_ASSESSED:SEMANTIC`,
`EXCLUDED:PROVENANCE_REJECTED`. Codes reference dimension + check +
use-case requirement; they are the audit trail for every view.

---

## 5. Human-to-robot relationship

Human data is **one source of behavioural evidence**, not the universal
standard for robot action.

- Each embodiment keeps its own sensor modalities, physical units,
  kinematic/dynamic variables, actuation constraints, state/control
  semantics, and uncertainty/missingness model.
- Cross-embodiment mapping occurs **only at declared common
  task/action concepts** where semantics are independently supported on
  both sides — never by forcing trajectories into identical physical
  representations.
- Human IMU evidence can support e.g. "this activity pattern exists and
  is physically plausible"; it cannot certify robot joint torques,
  contact forces, or controller behavior.
- Representation conversions (g→m/s², deg/s→rad/s, frame conventions)
  are declared, provenance-tagged transforms — never silent.

---

## 6. Milestone 3G.0 audit mapping — PAMAP2 as first pilot

Per `MILESTONE_3G_FEASIBILITY_AUDIT.md`:

- **Eight potentially usable participants** (subject109 ~1.4 min —
  excluded or explicitly handled).
- **Verified units and sensor inventory**: acc m/s² (±16 g & ±6 g dual
  streams — use ±16 g), gyro rad/s, mag µT, temp °C, HR ~9 Hz;
  hand IMU = primary segment source (cols 4–20), segment=`"hand"`.
- **Current-engine recertification is a hard prerequisite** — all
  historical tiers predate scoring v2.
- **Historical tier distribution is old-engine evidence only**:
  SILVER 65.3 % / BRONZE 17.4 % / REJECTED 17.4 % (v1.8.0, independent
  windows, n=3,753) — motivates but does not establish current variation.
- **Historical null selection result (p = 0.93)** is an important
  limitation: a prior A/B/C+matched-random LOSO experiment found no
  selection benefit; 3G must treat a repeated null as a real possibility
  and design acceptance criteria that remain meaningful under it.
- **Limited physical-law coverage**: ~12/16 assessed (powerline NA at
  100 Hz < 125 Hz; newton/bcg/joule NA — no EMG/PPG/thermal).
- **No universal certification claim**: PAMAP2 evidence supports
  inertial/activity-level readiness statements only.
- **What PAMAP2 can validate:** the evidence-profile machinery, tier
  variation under the current engine, use-case selection views, and
  subject-independent evaluation plumbing.
- **What it cannot establish:** action compositional readiness (no
  phase/contact/outcome metadata), cross-embodiment correspondence
  (human-only), or downstream learning benefit (the null-result risk).
- **Later candidates:** NinaPro DB5 (best law coverage incl. EMG→newton;
  g-unit conversion + file completeness pending) and WISDM (51 subjects;
  unit verification + 20 Hz coverage limits pending). c-mhad excluded
  (no aligned labels); WESAD excluded (no raw data); UCI HAR excluded.

---

## 7. Staged roadmap

### 3G.1 — Current-engine PAMAP2 evidence assessment

Run the existing PhysicsEngine (unchanged) over eligible PAMAP2 windows
under a pre-registered windowing/eligibility spec (subjects 101–108;
non-overlapping or fixed-stride windows; NaN/malformed-row handling;
acc16g only; hand IMU; `segment="hand"`).

**Acceptance criteria:**
- Every eligible window has a complete six-dimension evidence profile
  with per-law statuses and reason codes.
- Tier/status distribution reported under the **current** engine;
  REJECTED mass quantified (GO signal: non-degenerate variation; if all
  windows collapse to one tier, escalate as CONDITIONAL).
- Missing-data accounting by reason; zero silent exclusions.
- No downstream model is trained in this stage.

### 3G.2 — Evidence passport and use-case selection profiles

Define the machine-readable **evidence passport** (per-segment profile +
reason codes + corpus-layer membership) and implement the five
use-case readiness tables (§2) as declarative profiles.

**Acceptance criteria:**
- Passport schema versioned; every segment in the assessed corpus has
  one.
- Each use-case view is reproducible from passport + profile alone.
- `NOT_ASSESSED`-mandatory ⇒ `BLOCKED_NOT_ESTABLISHED` and
  `REJECTED`-mandatory ⇒ `INADMISSIBLE` verified by test.
- Excluded/conditional segments retained with reason codes; raw corpus
  byte-identical.

### 3G.3 — Temporal and compositional readiness

Extend passports with sequence position, predecessor/successor links,
and transition-graph edges where evidence supports them (§3).

**Acceptance criteria:**
- Levels 1–2 (measurement + temporal continuity) fully reported for
  PAMAP2.
- Every proposed transition edge lists its evidence basis; unsupported
  conditions are `NOT_ASSESSED`, never assumed.
- Explicit statement of which composition levels remain NOT_ASSESSED.

### 3G.4 — ML/robotics integration contract

Define how passports/views are consumed: dataset-export contract for
training pipelines (mirroring the 3D generic evidence contract
philosophy), robot-side admissibility rules, and uncertainty propagation
requirements.

**Acceptance criteria:**
- Contract documented and versioned; a consumer can determine
  admissibility for a declared purpose without re-deriving evidence.
- Human→robot mapping rules documented (§5); no forced shared
  representations.
- NOT_ASSESSED semantics preserved end-to-end.

### 3G.5 — Optional downstream learning validation

Only if 3G.1–3G.4 pass: the PAMAP2 A/B/C(+matched-random) selection
experiment, with the historical null as the explicit prior.

**Acceptance criteria:**
- Pre-registered selection policy frozen before any downstream metric.
- Paired, size-matched comparisons; subject-level uncertainty.
- **Readiness acceptance ≠ classifier performance**: the primary
  deliverable is evidence that selection views are well-formed,
  traceable, and causally interpretable; downstream delta is a secondary
  endpoint reported with its uncertainty, including a possible null.

---

## 8. Measurable acceptance criteria (summary)

| Stage | Hard gates |
|---|---|
| 3G.1 | complete profiles; quantified current-engine tier variation; zero silent exclusions; no training |
| 3G.2 | versioned passport schema; reproducible use-case views; NOT_ASSESSED⇒BLOCKED_NOT_ESTABLISHED and REJECTED⇒INADMISSIBLE tested; raw corpus untouched |
| 3G.3 | continuity levels 1–2 complete; transition edges evidence-bounded; unsupported conditions NOT_ASSESSED |
| 3G.4 | versioned integration contract; admissibility decidable without re-derivation; embodiment semantics preserved |
| 3G.5 | frozen selection policy; paired size-matched arms; subject-level uncertainty; null result reportable |

Downstream classifier performance is **never** the sole or primary
acceptance criterion for foundation-data readiness.

---

## 9. Open research questions

1. Does current-engine (scoring v2) certification preserve non-degenerate
   tier variation on PAMAP2, or does the stricter scoring collapse the
   distribution?
2. Which use-case profiles should be declared first — is inertial
   pretraining + human activity learning sufficient for the pilot, or is
   action-sequence learning needed early enough to shape the passport
   schema?
3. Can transition edges be evidenced from PAMAP2 protocol structure
   (activity ordering, rest periods) without external annotation, or is
   level-3 compositional readiness permanently NOT_ASSESSED for this
   dataset?
4. How should WARNING-severity evidence propagate into downstream
   training weights/sampling — declared caveat only, or explicit
   down-weighting?
5. What is the minimum evidence profile needed for a *robotics* dataset
   to enter the same framework (NinaPro/WISDM remain human-only pilots)?
6. Does the historical null result reflect a true absence of selection
   benefit, an under-powered design (8 subjects), or engine-version
   artifacts — and can 3G.5 distinguish these?
7. Should derived streams (e.g. PAMAP2 HR ~9 Hz, derived BPM) ever be
   promotable to evidence-bearing status, and under what provenance
   rules?

---

*End of plan. No implementation, training, downloads, or Git actions were
performed. All prior working-tree state preserved.*
