# S2S External Validation & Contingency Plan — 8.2.6.2.3

**Owner-operated, 30–45 day plan.** The clock starts only after
owner-authorized outreach — **not** from this document's date. All
prospects/targets are **PROVISIONAL pending owner approval**. Metrics
distinguish outreach *activity* from genuine product *interest*.

## 1. Timeline (relative days from first authorized send)

| Phase | Days | Activity |
|---|---|---|
| P0 Prep | −7 to 0 | Owner approves recipients, message text, artifact handoff; freeze bundle; confirm contact route |
| P1 Outreach | 0–7 | Send invitations to Tier-1 (IRIS, REAL, TRI-ML) + 2 alternates (RAIL, OXE) — parallel, not sequential |
| P2 Follow-up | 7–14 | One polite follow-up to non-responders; log all replies verbatim |
| P3 Discovery | 14–28 | 30–45 min technical calls with interested teams; qualify: do they have data? pain? time? |
| P4 Recruitment | 21–38 | Convert interested teams → signed evaluation agreement (COI + data-handling) |
| P5 Handoff+Eval | 28–45 | Deliver ZIP, evaluator runs protocol solo, submits report |
| P6 Decision review | 45–52 | Scorecard review vs. decision gates (doc 4); decide continue/pivot/stop |

## 2. Outreach plan (PROVISIONAL)

- **Wave 1 (d0):** C1 IRIS, C2 REAL, C5 TRI-ML + alternates C3 RAIL,
  C6 OXE — 5 invitations via official contact routes.
- **Wave 2 (d7–10):** C4 UT Austin, C7 LeRobot — only if wave 1 yields
  <2 substantive replies.
- **Wave 3 (d14+):** reserve list — only on owner decision.

**Follow-up:** single follow-up at day 7; no further contact after two
attempts unless they respond.

## 3. Metrics (record every touch)

| Metric | Definition | Target (PROVISIONAL) |
|---|---|---|
| Invitations sent | delivered to official route | 5–7 |
| Replies (any) | any response | ≥2 |
| Positive replies | expresses interest in evaluating | ≥1 |
| Negative replies | declines, with reason | record all |
| Technical discussions | completed discovery call | ≥1 |
| Evaluation commitments | signed/confirmed scope | ≥1 |
| Evaluations completed | report submitted | ≥1 |
| Median integration hours | adapter+run time | record actual |
| Blocking defects | evaluator-reported blockers | record all |
| Reuse intent | "would use again" signal | record verbatim |

**Activity ≠ interest.** A reply is not a commitment; a completed eval
is the only strong signal.

## 4. Contingency scenarios & decision rules

### Scenario A — No one replies (0 replies by day 14)

**Do NOT conclude "no demand."** First diagnose:
- Deliverability: did invitations reach the right inbox? (contact
  route may be a generic alias.)
- Targeting: are academic PIs the right first touch, or should the
  ask go to a data-engineer/postdoc?
- Positioning: does "admission" sound like solved problem (they have
  scripts) or unproven need?
- Timing: academic calendar, conference deadlines.

**Actions:** verify delivery, try alternate contact route, test a
different hook (reproducibility/audit vs. admission), extend window to
day 21 max, then reassess targeting — not demand.

### Scenario B — Replies but all decline evaluation

Record **stated reasons verbatim** and classify:
- *Urgency:* "not a priority now" → nurture, revisit next quarter.
- *Integration effort:* "adapter too costly" → evidence for Scenario C.
- *Licensing:* BUSL friction → license decision needed pre-PyPI.
- *Security/procurement:* company can't accept alpha external package
  → target academic labs only.
- *Unclear value:* "what does this do that scripts don't" → positioning
  failure; rewrite hook around auditability/reproducibility.

### Scenario C — Interested but adapter work too expensive

The single most likely technical blocker. Decision rule:
- If ≥2 evaluators independently cite adapter cost as the barrier →
  **justify building ONE reference adapter** (LeRobot or RLDS→profile)
  as the smallest product that removes the barrier. This is the
  evidence-gated trigger for roadmap item R5.
- Do not build it speculatively before this evidence.

### Scenario D — Eval succeeds but no recurring use

If the evaluator completes the protocol and reports "interesting but
won't reuse": S2S may be a useful one-off research tool, not an
operational product. Decision: reposition as research artifact or pause
commercial effort; do not invest in recurring-value features (SDK,
dashboard) without a reuse signal.

### Scenario E — Evaluator finds little value

Controlled narrowing process:
1. Classify the "little value" feedback: wrong problem? wrong segment?
   solved-already? integration-cost? license?
2. If wrong segment → retest against next-ranked segment (≤1 more
   eval, owner-approved).
3. If solved-already (their scripts suffice) → the honest conclusion is
   the homegrown-script incumbent wins on cost; S2S admission likely
   lacks standalone pull → **pause or pivot** to a narrower wedge
   (e.g., manifest verification only) or stop.
4. Document the negative result publicly-internally; do not spin it.

### Scenario F — Evaluator finds serious defects

Controlled path, **no silent semantic changes**:
1. Triage: blocker vs. major vs. minor vs. doc-defect vs. adapter-defect.
2. Engine defects → fix on a branch with regression tests; frozen
   semantics change only via explicit owner-approved decision record.
3. Adapter/doc defects → fix docs/checklist; re-run affected scenarios.
4. Re-verify the artifact; bump version if behavior changes (0.1.1);
   do not mutate the evaluated 0.1.0 artifacts.
5. Report outcome to evaluator; their original results stand as-of
   0.1.0.

## 5. What counts as evidence of demand (pre-registered)

Strong signals (in order):
1. ≥1 completed external evaluation with verdict-agreement ≥90% and
   explained mismatches.
2. ≥1 evaluator states intent to reuse on their own data (verbatim).
3. ≥1 evaluator asks for the package/reference adapter unprompted.
4. ≥2 independent teams cite the same blocking problem (e.g., adapter
   cost) — justifies the corresponding roadmap item.

Weak signals (insufficient alone): replies, meetings, "interesting,"
GitHub stars, waitlist signups.

## 6. Stop/continue/pivot gates (PROVISIONAL thresholds)

| Gate | Trigger | Action |
|---|---|---|
| G1 Day 14 | 0 replies after delivery-verified outreach | diagnose targeting/positioning; one alternate route; extend to d21 |
| G2 Day 21 | still 0 substantive replies | pause outreach; revisit whether the problem is legible to this audience |
| G3 Day 30 | replies but 0 eval commitments | analyze decline reasons; decide reposition vs. audience change |
| G4 Day 45 | 0 completed evaluations | **suspend commercial product effort**; keep as research artifact unless owner overrides with new evidence |
| G5 Any time | ≥2 cite adapter cost | approve ONE reference adapter build |
| G6 Any time | serious engine defect confirmed | controlled fix path (Scenario F) |
| G7 Eval complete + reuse intent | ≥1 | proceed to PyPI publication decision + roadmap |
| G8 Eval complete + "no value" | documented | narrow/pause/stop per Scenario E |

Thresholds are proposals; the owner may set different gates **before**
outreach begins — not after seeing results.
