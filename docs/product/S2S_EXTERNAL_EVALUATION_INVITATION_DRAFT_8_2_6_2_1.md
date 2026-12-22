# S2S External Evaluation — Invitation Draft (8.2.6.2.1)

**DRAFT ONLY — DO NOT SEND without owner review and approval.**
Placeholder fields in `[brackets]` must be completed per recipient.
Send via each prospect's official contact route only.

---

**Subject:** Small independent technical evaluation — `s2s-admission` (evidence-gated dataset admission)

Dear Dr./Prof. `[Last Name]` / `[Team]` team,

I'm writing from the S2S project (https://github.com/timbo4u1/S2S),
author Timur Davkarayev. I develop and maintain
`s2s-admission` as part of the S2S project — a small
**source-available tool licensed under BUSL-1.1** that answers a
narrow question about robot interaction datasets: *given evidence
about each episode and a specific experiment's requirements, which
episodes may be admitted — and which cannot be established?* It
produces auditable, reproducible training-data manifests with
SHA-256 verification.

`v0.1.0` is publicly available on PyPI
(`python -m pip install s2s-admission==0.1.0`), standard library
only, Python 3.9+.

Your group's work on `[specific dataset/project — e.g., ALOHA/ACT
demonstrations / UMI in-the-wild manipulation data / BridgeData V2 /
RoboCasa demonstration corpus]` is directly relevant: teams
collecting real-world interaction data increasingly need to decide,
per experiment, which episodes are admissible under explicit
requirements — and to prove it later. S2S preserves
unknown and unestablished evidence explicitly and evaluates records
against experiment-specific requirements. For version 0.1.0, users
must run `assess` and require `assess_consistent=true` before relying
on `validate` results. The engine cannot independently verify whether
an adapter has faithfully represented raw source data; that remains
an adapter-side responsibility.

**What we're asking:** a small, independent technical evaluation —
roughly 1–2 engineering days. Your team would:

1. Install `s2s-admission==0.1.0` from PyPI in a clean environment.
2. Build an adapter-produced evidence profile from 5–20 episodes of
   a dataset **you control** — the raw data never leaves your
   environment.
3. Run the five commands (`inspect`, `assess`, `validate`, `manifest`,
   `verify`) under two experiment-requirement documents.
4. Report expected vs. observed admission verdicts using our written
   protocol and report template.

Only sanitized artifacts are shared back: evidence profiles,
requirements documents, manifests and the report — never raw
datasets, credentials, or private paths.

**What we provide:** installation instructions, the full evaluation
protocol, report template, and adapter integration checklist (all in
the public repo under `docs/product/`). One technical contact for
blocking questions only — all assistance is logged. Your identity
and findings will not be published without your explicit written
permission.

**What this is not:** a partnership proposal, a sales engagement, or
a request for endorsement. Participation is entirely voluntary — a
negative or "no" result is a valid and useful outcome, and we
explicitly want to know where the tool fails for real engineering
teams.

**Honest limitations:** `s2s-admission` is alpha software (v0.1.0);
it consumes adapter-produced evidence profiles rather than parsing
raw datasets directly; it does not claim that admitted data improves
training outcomes or robot task success; and it is licensed
**BUSL-1.1 — a source-available license, not OSI open source**,
which you may wish to review first.

If you're open to it, I'd be glad to send the protocol and handoff
materials. Happy to answer questions either way.

Best regards,
Timur Davkarayev
S2S project — https://github.com/timbo4u1/S2S
Contact: timur.davkarayev@gmail.com

Resources:
- Repository: https://github.com/timbo4u1/S2S
- Package: https://pypi.org/project/s2s-admission/
- Installation guide: `docs/product/S2S_ADMISSION_INSTALLATION_GUIDE_8_2_5.md`
- Evaluation protocol: `docs/product/S2S_EXTERNAL_ENGINEERING_EVALUATION_PROTOCOL_8_2_6.md`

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
