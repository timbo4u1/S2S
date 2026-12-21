# S2S External Evaluation — Invitation Draft (8.2.6.2.1)

**DRAFT ONLY — DO NOT SEND without owner review and approval.**
Placeholder fields in `[brackets]` must be completed per recipient.
Send via each prospect's official contact route only.

---

**Subject:** Small independent technical evaluation — `s2s-admission` (evidence-gated dataset admission)

Dear Dr./Prof. `[Last Name]` / `[Team]` team,

I'm writing from the S2S project (https://github.com/timbo4u1/S2S). We
build `s2s-admission`, a small open-source tool that answers a narrow
question about robot interaction datasets: *given evidence about each
episode and a specific experiment's requirements, which episodes may be
admitted — and which cannot be established?* It produces auditable,
reproducible training-data manifests with SHA-256 verification.

Your group's work on `[specific dataset/project — e.g., ALOHA/ACT
demonstrations / UMI in-the-wild manipulation data / BridgeData V2 /
Raiden teleop datasets]` is directly relevant: teams collecting
real-world interaction data increasingly need to decide, per
experiment, which episodes are admissible under explicit requirements
— and to prove it later. That is exactly what `s2s-admission` does,
fail-closed: unknown evidence stays unknown and is never converted to
a pass.

**What we're asking:** a small, independent technical evaluation —
roughly 1–2 engineering days. Your team would:

1. Install the package (Python 3.9+, standard library only) in a clean
   environment.
2. Build an adapter-produced evidence profile from 5–20 episodes of a
   dataset **you control** — the raw data never leaves your environment.
3. Run the five commands (`inspect`, `assess`, `validate`, `manifest`,
   `verify`) under two experiment-requirement documents.
4. Report expected vs. observed admission verdicts using our written
   protocol and report template.

**What we provide:** the package artifact with SHA-256 checksums, the
full evaluation protocol, report template, and adapter checklist. One
technical contact for blocking questions only — all assistance is
logged.

**What this is not:** a partnership proposal, a sales engagement, or a
request for endorsement. Participation is entirely optional, and a
negative or "no" result is a valid and useful outcome — we explicitly
want to know where the tool fails for real engineering teams.

**Honest limitations:** `s2s-admission` is alpha software (v0.1.0,
published on PyPI 2026-12-21); it consumes adapter-produced evidence
profiles rather than parsing raw datasets directly; it does not claim
that admitted data improves training outcomes or robot task success;
and it is licensed BUSL-1.1, which you may wish to review first.

If you're open to it, I'd be glad to send the protocol and handoff
materials. Happy to answer questions either way.

Best regards,
`[Sender name]`
S2S project — https://github.com/timbo4u1/S2S
`[Contact route]`

---

### Per-recipient customization notes (internal, delete before send)

| Prospect | Suggested relevance hook |
|---|---|
| Stanford IRIS | ALOHA/ACT + Mobile ALOHA demonstration pipelines; evidence-gated admission for teleop data |
| Stanford REAL | UMI/UMI-FT + EgoVerse egocentric data; provenance across heterogeneous human/robot sources |
| UC Berkeley RAIL | BridgeData V2 multi-environment teleop corpus |
| UT Austin (RoboCasa/robomimic) | 2,200+ hrs demonstration data; dataset curation at scale |
| TRI-ML | "Data quality, diversity, modality tradeoffs" is a stated LBM research pillar; Raiden LeRobot datasets |
| Open X-Embodiment | 1M+ trajectory multi-embodiment corpus; dataset admission at consortium scale |
| Hugging Face LeRobot | Community dataset commons (791 datasets); quality-gating infrastructure |
| Sunday Robotics | Startup-scale real collection pipeline; data-curation pain is acute |
| Physical Intelligence | Generalist-policy data scale (likely low response odds — deprioritized) |
| Skild AI / Agility / NVIDIA | Reserve list; fit less certain |
