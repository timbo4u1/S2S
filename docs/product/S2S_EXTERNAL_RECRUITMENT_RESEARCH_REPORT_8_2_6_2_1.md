# S2S External Recruitment Research Report — 8.2.6.2.1

**Date:** 2026-12-20 · **Type:** preparation research only — no outreach,
no contact, no commitments.

## 1. Search methodology

Web searches across four queries targeting: robot-learning labs with
public manipulation datasets (ALOHA/ACT, BridgeData, REAL lab, CMU/ARISE),
cross-embodiment dataset consortia (Open X-Embodiment), dataset platforms
(Hugging Face LeRobot), and robotics companies/startups with data
pipelines (TRI, Sunday, Physical Intelligence, Skild, Agility, NVIDIA).
Primary sources preferred: official lab/org pages, project sites, GitHub
orgs, HF orgs, dataset papers. Personal email addresses were **not**
collected; only official organizational contact routes are recorded.

## 2. Candidate selection rationale

Selection prioritized **technical fit over prestige**: teams that own
or control real interaction trajectories, work in state/action +
camera/multimodal evidence, and could plausibly build an
`s2s.profile.v1` adapter in 1–2 days. Academic labs rank highest on
feasibility and independence; TRI-ML is the strongest non-academic
prospect because "data quality, diversity, and modality tradeoffs" is
an explicitly stated research pillar. Startups are reserve-tier:
proprietary-data sensitivity and bandwidth make response less likely.

Full candidate table with scores: `S2S_EXTERNAL_EVALUATOR_CANDIDATES_8_2_6_2_1.md`.

### Priorities

- **Tier 1:** Stanford IRIS, Stanford REAL, TRI-ML (Berkeley RAIL close alternate)
- **Tier 2:** UT Austin (RoboCasa/robomimic), Open X-Embodiment, HF LeRobot
- **Reserve:** Sunday Robotics, Physical Intelligence, Skild AI, Agility, NVIDIA

## 3. Source URLs and access dates

All accessed 2026-12-20:

- https://ai.stanford.edu/~cbfinn/ (IRIS)
- https://tonyzhaozh.github.io/aloha/ , https://mobile-aloha.github.io/ (ALOHA lineage)
- https://real.stanford.edu/ , https://shurans.github.io/ , https://github.com/real-stanford (REAL)
- https://rail-berkeley.github.io/bridgedata/ , https://sites.google.com/view/bridgedata/using-and-contributing-data (RAIL)
- https://robocasa.ai/ , https://github.com/robocasa/robocasa , https://robomimic.github.io/ (UT Austin)
- https://www.tri.global/our-work/large-behavior-models , https://www.tri.global/our-work/robotics , https://huggingface.co/TRI-ML , http://www.tri.global/research/droid-large-scale-wild-robot-manipulation-dataset (TRI)
- https://robotics-transformer-x.github.io/ , https://github.com/google-deepmind/open_x_embodiment (OXE)
- https://huggingface.co/lerobot , https://huggingface.co/datasets/lerobot/community_dataset_v3 , https://huggingface.co/blog/lerobot-datasets (LeRobot)
- https://sunday.ai/ , https://www.physicalintelligence.company/ , https://www.skild.ai/ , https://agilityrobotics.com/ , https://developer.nvidia.com/isaac/gr00t (companies)

## 4. Recruitment risks

1. **DROID-affiliated bias:** REAL and TRI co-created the dataset S2S
   piloted on — best-qualified judges but most likely to have
   preconceptions ("we already do this"). Mitigation: protocol's
   pre-registered expectations + negative-result retention.
2. **Low base-rate response:** cold academic outreach to elite labs
   typically yields <10% response; expect to contact Tier-1 + Tier-2
   simultaneously.
3. **Procurement/legal friction:** companies (TRI, startups) may route
   through vendor/legal review for an alpha BUSL package; academic labs
   are lower-friction.
4. **"Not invented here":** strong research groups may prefer internal
   tooling; the invitation must emphasize independent judgment and
   honest negative results.
5. **Artifact not on PyPI:** handoff requires checksummed wheel/sdist —
   small friction vs `pip install` (resolved: package published to
   PyPI 2026-12-21), disclosed upfront.
6. **License hesitation:** BUSL-1.1 may deter some evaluators;
   disclosed in brief + invitation.

## 5. Publication dependency

- Repo public; `admission-dist/` merged on `main`.
- PyPI `s2s-admission`: **404 as of 2026-12-20** — release candidate.
  **Update 2026-12-21: `s2s-admission==0.1.0` published to PyPI** —
  see `S2S_ADMISSION_PYPI_RELEASE_RECORD_0_1_0.md`.
- Until publication: checksummed wheel/sdist handoff (hashes in the
  handoff checklist); evaluators must be told `pip install
  s2s-admission` does not yet work. *(Superseded by the PyPI
  publication above.)*
- Protocol docs reach evaluators via repo (once PRs merge) or direct
  attachment.

## 6. License considerations

BUSL-1.1 is flagged to every prospect before install. No legal
conclusion is made; license choice is an owner decision deferred to
pre-publication review. If publication proceeds under BUSL, the
invitation's disclosure stands.

## 7. Remaining owner decisions

1. Approve recipient list and outreach order (Tier-1 first vs. parallel).
2. Approve invitation text and sending channel per prospect.
3. Decide artifact handoff mechanism (direct attachment vs. private
   release vs. wait for PyPI publication).
4. Confirm BUSL-1.1 for publication or defer.
5. Appoint the blocking-question contact and response window.
6. Decide whether evaluator reports may be published (default: no,
   explicit permission required).

## 8. Statement

This milestone prepared recruitment materials only. **No outreach has
occurred, no candidate has been contacted, and no evaluation has been
performed or claimed.** All prospects are labeled PROSPECT.
