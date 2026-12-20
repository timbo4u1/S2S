# S2S External Evaluator Candidates — 8.2.6.2.1

**Status: RESEARCH DOSSIER ONLY.** Every entry is a **PROSPECT**, not a
partner, customer, or committed evaluator. No outreach has occurred or
is authorized. Public visibility ≠ willingness to participate. All
information checked 2026-12-20 via primary/public sources; contact
routes are official organizational channels only — no personal email
addresses were harvested.

---

## Scoring model (transparent, deliberately coarse)

Each dimension scored 0–2 (0 = absent/weak, 1 = partial, 2 = strong).
Sum is an ordinal ranking aid, **not** a probability of participation.

| Dimension | What it proxies |
|---|---|
| D1 Data ownership/control | Do they own or control real interaction trajectories (not just consume public data)? |
| D2 Robot-learning relevance | Does admission decision-making matter to their work? |
| D3 Evidence richness | State/action + camera/multimodal evidence they could map to `s2s.profile.v1`? |
| D4 Evaluation feasibility | Could a small team run a 1–2 day eval on 5–20 episodes? |
| D5 Contact accessibility | Official public contact route exists? |
| D6 Independence | No prior relationship with S2S (all are independent today) |

## Ranked candidates

### Tier 1 — highest priority

#### C1. Stanford IRIS Lab (Chelsea Finn group)

| Field | Value |
|---|---|
| Organization | Stanford University |
| Team/lab | IRIS Lab — Intelligence through Robotic Interaction at Scale |
| Technical focus | Robot learning from interaction at scale; ALOHA/ACT, Mobile ALOHA co-creator lineage |
| Dataset evidence | ALOHA, Mobile ALOHA, Open X-Embodiment co-authorship; lab releases manipulation datasets/code |
| Fit rationale | Core robot-learning lab that designs exactly the kind of evidence-gated data tooling S2S targets; understands provenance/verification deeply |
| Integration feasibility | **High** — state/action + multi-camera teleop data is native to their stack |
| Public contact route | Lab/PI page: ai.stanford.edu/~cbfinn/ and IRIS lab site; Stanford directory routes |
| Evidence sources | https://ai.stanford.edu/~cbfinn/ ; https://tonyzhaozh.github.io/aloha/ ; https://mobile-aloha.github.io/ |
| Research date | 2026-12-20 |
| Score | D1=2 D2=2 D3=2 D4=2 D5=1 D6=2 → **11** |
| Limitations | Elite lab; may see S2S as adjacent to in-house tooling; PI bandwidth limited; response likelihood unknown |

#### C2. Stanford REAL Lab (Shuran Song group)

| Field | Value |
|---|---|
| Organization | Stanford University |
| Team/lab | Robotics and Embodied AI Lab (REAL@Stanford) |
| Technical focus | Learning manipulation from heterogeneous data (UMI, EgoVerse, DROID co-author) |
| Dataset evidence | UMI/UMI-FT, EgoVerse egocentric dataset, DROID co-authorship, diffusion_policy |
| Fit rationale | Literally co-created DROID — the dataset S2S was piloted on; uniquely qualified to judge whether admission adds value beyond their own pipeline |
| Integration feasibility | **High** — hand-held gripper + egocentric video + robot data; rich multimodal evidence |
| Public contact route | real.stanford.edu; GitHub org real-stanford; lab mailing list real-people@lists.stanford.edu |
| Evidence sources | https://real.stanford.edu/ ; https://shurans.github.io/ ; https://github.com/real-stanford |
| Research date | 2026-12-20 |
| Score | D1=2 D2=2 D3=2 D4=2 D5=1 D6=2 → **11** |
| Limitations | Same-university overlap with S2S author context is not an issue (different institution/lab), but they may consider the problem already solved by their own pipelines; UMI data licensing terms for eval use must be checked by them |

#### C3. UC Berkeley RAIL / InterACT (Sergey Levine group)
| Field | Value |
|---|---|
| Organization | UC Berkeley |
| Team/lab | RAIL / InterACT — robot learning and interactive autonomy |
| Technical focus | Scalable robot learning; BridgeData V2, DROID collaboration |
| Dataset evidence | BridgeData V2 (60k trajectories, 24 environments), open release |
| Fit rationale | Long-running open dataset program; evaluating an admission layer on their own pipeline data is directly relevant |
| Integration feasibility | **High** — teleop demos with multiple cameras; well-documented formats |
| Public contact route | Berkeley lab pages (rail.eecs.berkeley.edu / interact.berkeley.edu); PIs' public academic pages |
| Evidence sources | https://rail-berkeley.github.io/bridgedata/ ; https://sites.google.com/view/bridgedata/using-and-contributing-data |
| Research date | 2026-12-20 |
| Score | D1=2 D2=2 D3=2 D4=1 D5=1 D6=2 → **10** |
| Limitations | Berkeley-centric; may prefer internal tooling; BridgeData V2 is already public so "own data" angle weaker |

### Tier 2 — strong alternatives

#### C4. UT Austin — Yuke Zhu group / RoboCasa & robomimic

| Field | Value |
|---|---|
| Organization | University of Texas at Austin |
| Team/lab | Robot Perception & Learning Lab; RoboCasa/robomimic teams |
| Technical focus | Large-scale sim+real robot learning datasets, manipulation benchmarks |
| Dataset evidence | RoboCasa (2,200+ hrs demos), robomimic datasets, MimicGen |
| Fit rationale | Massive demonstration-data program; admission/manifest tooling maps directly onto their data-curation needs |
| Integration feasibility | **Medium-High** — sim data is clean but sim-only; real-robot subset exists via partners |
| Public contact route | robocasa.ai contact/docs; robomimic.github.io; UT Austin CS pages |
| Evidence sources | https://robocasa.ai/ ; https://github.com/robocasa/robocasa ; https://robomimic.github.io/ |
| Research date | 2026-12-20 |
| Score | D1=2 D2=2 D3=1 D4=2 D5=1 D6=2 → **10** |
| Limitationslargely sim data (different evidence profile than real teleop); academic calendar timing |

#### C5. Toyota Research Institute — TRI-ML

| Field | Value |
|---|---|
| Organization | Toyota Research Institute |
| Team/lab | TRI-ML (ML research org) |
| Technical focus | Large Behavior Models, robot foundation models, real robot fleets |
| Dataset evidence | DROID co-creation, Raiden teleop datasets (LeRobot format), TRI-ML HF org with 15+ datasets |
| Fit rationale | Industrial lab with serious data infrastructure; "data quality, diversity, modality tradeoffs" is an explicit stated research pillar |
| Integration feasibility | **High** — LeRobot-formatted teleop data already structured |
| Public contact route | contact@tri.global (published on tri.global pages); TRI-ML GitHub/HF orgs |
| Evidence sources | https://www.tri.global/our-work/large-behavior-models ; https://huggingface.co/TRI-ML ; http://www.tri.global/research/droid-large-scale-wild-robot-manipulation-dataset |
| Research date | 2026-12-20 |
| Score | D1=2 D2=2 D3=2 D4=1 D5=2 D6=2 → **11** |
| Limitations | Large org — routing to the right team uncertain; may view as vendor evaluation requiring procurement; slower |

#### C6. Open X-Embodiment collaboration

| Field | Value |
|---|---|
| Organization | Open X-Embodiment Collaboration (Google DeepMind + 33 academic labs) |
| Team/lab | Consortium; contact via project channel |
| Technical focus | Cross-embodiment robot learning datasets (1M+ trajectories, 22 embodiments) |
| Dataset evidence | The Open X-Embodiment dataset itself; RT-X models |
| Fit rationale | The canonical multi-dataset robot corpus; admission tooling is directly relevant to dataset curation at this scale |
| Integration feasibility | **Medium** — RLDS format; a member lab would need to champion it internally |
| Public contact route | open-x-embodiment@googlegroups.com (published on project site) |
| Evidence sources | https://robotics-transformer-x.github.io/ ; https://github.com/google-deepmind/open_x_embodiment |
| Research date | 2026-12-20 |
| Score | D1=1 D2=2 D3=2 D4=1 D5=2 D6=2 → **10** |
| Limitations | Diffuse governance — no single decision-maker; Google DeepMind involvement may imply competitive review; response path unclear |

### Tier 3 — viable but weaker fit

#### C7. Hugging Face — LeRobot team/community

| Field | Value |
|---|---|
| Organization | Hugging Face |
| Team/lab | LeRobot library + community dataset program |
| Technical focus | Open robot-learning framework; crowdsourced datasets (791 datasets, 50k+ episodes) |
| Dataset evidence | lerobot/community_dataset_v3 and hundreds of contributor datasets |
| Fit rationale | Operates the de-facto community data commons; admission tooling could matter for dataset quality gates |
| Integration feasibility | **Medium** — many small contributor datasets; they'd evaluate as infrastructure, not on "their" data |
| Public contact route | github.com/huggingface/lerobot; HF Discord; org pages |
| Evidence sources | https://huggingface.co/lerobot ; https://huggingface.co/datasets/lerobot/community_dataset_v3 ; https://huggingface.co/blog/lerobot-datasets |
| Research date | 2026-12-20 |
| Score | D1=1 D2=2 D3=2 D4=2 D5=2 D6=2 → **11** |
| Limitations | Not a robot-learning research team per se — evaluation would be product/infra review; community datasets have uneven quality/license |

#### C8. Sunday Robotics

| Field | Value |
|---|---|
| Organization | Sunday Robotics (sunday.ai) |
| Team/lab | Startup — home robot manipulation |
| Technical focus | Mobile manipulation, low-cost teleop data (Mobile ALOHA lineage via founders) |
| Dataset evidence | Internal data pipelines; founders' ALOHA/Mobile ALOHA work |
| Fit rationale | Startup with real collection pipeline and acute data-curation needs; founders deeply technical |
| Integration feasibility | **Medium** — proprietary data; evaluation requires their time |
| Public contact route | sunday.ai contact page |
| Evidence sources | https://sunday.ai/ ; https://mobile-aloha.github.io/ |
| Research date | 2026-12-20 |
| Score | D1=2 D2=1 D3=2 D4=1 D5=1 D6=2 → **9** |
| Limitations | Early-stage; data is proprietary and strategically sensitive; may prefer to build internally; small team bandwidth |

#### C9. Physical Intelligence (π)

| Field | Value |
|---|---|
| Organization | Physical Intelligence |
| Team/lab | Generalist robot policy company (π0 etc.) |
| Technical focus | Vision-language-action models, real-robot data at scale |
| Dataset evidence | Proprietary large-scale robot data; open-sources some models/datasets |
| Fit rationale | Arguably the most data-intensive robot-learning org; admission layer conceptually relevant |
| Integration feasibility | **Low-Medium** — proprietary data unlikely shareable even internally for an external eval; large-co evaluation overhead |
| Public contact route | physicalintelligence.company contact/careers pages |
| Evidence sources | https://www.physicalintelligence.company/ |
| Research date | 2026-12-20 |
| Score | D1=2 D2=2 D3=2 D4=1 D5=1 D6=2 → **10** |
| Limitations | Well-funded competitor-adjacent org; high bar for external tool adoption; likely to build in-house |

#### C10. Skild AI

| Field | Value |
|---|---|
| Organization | Skild AI |
| Team/lab | Robotics foundation-model startup |
| Technical focus | General-purpose robot learning, shared data infrastructure |
| Dataset evidence | Proprietary fleet data; public research outputs limited |
| Fit rationale | Data-centric robotics company; admission/manifest concepts align |
| Integration feasibility | **Low-Medium** — early stage, small public footprint |
| Public contact route | skild.ai contact page |
| Evidence sources | https://www.skild.ai/ |
| Research date | 2026-12-20 |
| Score | D1=2 D2=1 D3=1 D4=1 D5=1 D6=2 → **8** |
| Limitations | Little public technical detail to verify fit; stealth-stage risk |

#### C11. Agility Robotics

| Field | Value |
|---|---|
| Organization | Agility Robotics |
| Team/lab | Humanoid (Digit) company |
| Technical focus | Humanoid locomotion + manipulation in logistics |
| Dataset evidence | Real-world operational data (proprietary) |
| Fit rationale | Real deployment data at scale; evidence/provenance concerns real |
| Integration feasibility | **Low** — logistics-manipulation focus, proprietary ops data |
| Public contact route | agilityrobotics.com contact |
| Evidence sources | https://agilityrobotics.com/ |
| Research date | 2026-12-20 |
| Score | D1=2 D2=1 D3=1 D4=1 D5=1 D6=2 → **8** |
| Limitations | Product-company priorities; unlikely research-eval bandwidth |

#### C12. NVIDIA — Isaac/GR00T ecosystem

| Field | Value |
|---|---|
| Organization | NVIDIA |
| Team/lab | Isaac GR00T / robotics solutions |
| Technical focus | Humanoid foundation models, sim+real data pipelines |
| Dataset evidence | GR00T-N1 trained on open datasets; Isaac sim ecosystems |
| Fit rationale | Data pipeline tooling at platform scale |
| Integration feasibility | **Low-Medium** — platform vendor; evaluation would be partnership-flavored |
| Public contact route | developer.nvidia.com / NVIDIA research contacts |
| Evidence sources | https://developer.nvidia.com/isaac/gr00t |
| Research date | 2026-12-20 |
| Score | D1=1 D2=2 D3=1 D4=1 D5=1 D6=2 → **8** |
| Limitations | Vendor dynamics; sim-centric; slow procurement |

## Selection

- **Top 3 priorities:** C1 Stanford IRIS, C2 Stanford REAL, C5 TRI-ML
  (C3 Berkeley RAIL is a close alternate — swap with C5 if TRI routing
  stalls).
- **Alternates:** C3, C4, C6, C7.
- **Reserve:** C8–C12.

Rationale: prioritize teams that (a) own real teleoperation/
interaction data, (b) think in evidence/provenance terms already, and
(c) have a plausible 1–2 day evaluation path. Academic labs outrank
startups on feasibility and independence; TRI-ML is the strongest
non-academic candidate because its stated research pillar is literally
data quality/diversity/modality tradeoffs.

## Explicit non-claims

- No candidate has been contacted.
- No candidate has expressed interest.
- Scores reflect fit for *this evaluation*, not dataset quality or
  institutional prestige.
- DROID-affiliated groups (REAL, TRI) are both the most qualified to
  judge S2S *and* the most likely to have preconceptions — noted as a
  bias consideration, not disqualifying.
