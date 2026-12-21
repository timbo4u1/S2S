# GitHub Preservation and PR Readiness Audit

**Date:** post-Milestone 7A.3. **Mode:** read-only audit — no git
state was modified. All recommendations await explicit approval.

> **HISTORICAL PLAN (note added 2026-12-21):** the preservation PRs
> proposed here were subsequently created and merged as PRs #35, #36
> and #37. This document is retained as the planning/audit record.

---

## 1. Current Git state

| item | value |
|---|---|
| branch | `feat/cross-embodiment-mmfit-3f2b` |
| HEAD | `07bf577fa` (test: make MM-Fit adapter tests portable) |
| remote | `origin git@github.com:timbo4u1/S2S.git` (fetch+push) |
| branch vs its remote | **0 ahead / 0 behind** — fully pushed |
| vs `origin/main` | HEAD is an **ancestor** of `origin/main` (merged via PR #34, `60f483403`); main is 1 commit ahead (the merge commit) |
| open PRs | **none** (all PRs #17–#34 merged) |
| `main` protection | **not protected** (API 404) |
| staged files | none |
| modified tracked | 3 files (see §2) |
| untracked | **135 top-level entries — effectively the entire research corpus** |

### Modified tracked files (uncommitted milestone work)

1. `README.md` — adds the Milestone 6A status paragraph under
   "Status & Roadmap" (detector-validity research artifacts).
2. `s2s_standard_v1_3/adapters/column_detect.py` — adds
   `original_unit`/`canonical_unit` provenance fields to
   `_resolve_unit` (provenance hardening, consistent with the
   6A-era unit-provenance work).
3. `experiments/cross_embodiment/milestone_3f2a/verification/
   training_readiness_matrix.json` — regenerated verification
   matrix (61 lines changed).

### The critical finding

**Months of completed milestone work has never been committed.**
Every milestone directory from 2A through 7A.3, all of
`docs/research/` (44 files), the detector 6A–6B.7 tree, all
`ml_selection_7a*` trees, new `s2s_physics_v1_4*` engines, new
adapter versions, new tests, and `findings/` reports are
**untracked**. They exist only in this working tree. A git bundle
of HEAD captures **none** of it. This is the dominant preservation
risk and must be resolved before anything else.

What IS already on the remote: everything through PR #34 —
core `s2s_standard_v1_3` v1.3 engine, adapters through
`column_detect` provenance fixes, cross-embodiment milestones
through 3F.2B (milestone_3f1/3f2a/3f2b dirs and their reports are
tracked), C-MHAD Part A, PAMAP2 matched-control docs, releases to
v1.8.0.

---

## 2. Completed-milestone inventory vs remote

| milestone | local artifacts | on remote? |
|---|---|---|
| 1 – 3A.3.1 | core engine, early cross-embodiment | yes (pre-#17 history) |
| 2A–3E3 | reports + `milestone_3a`–`milestone_3e3` dirs, `human_adapter.py`, fixtures | **NO — untracked** |
| 3F.1–3F.3 | `milestone_3f1/3f2a/3f2b/3f3` + reports | 3f1/3f2a/3f2b tracked (PR #34); **3f3 + 3F3 reports untracked** |
| 3G – 3G.5 | `milestone_3g/` (selection.py v3.2.2, passport/harden/verifier/views, 6 package versions 3G.4–3G.4.6+base, tests) | **NO — untracked** |
| 3G.4.7 | `consumer_3g4_7.py`, tests, 3G4_7 reports | **NO — untracked** |
| 6A, 6A.1 | detector baseline, fault-injection spec, exposure inventory, preregistration, approval records, `benchmarks/latency_benchmark.py`, README paragraph | **NO — untracked** |
| 6B.1–6B.6 | `detector_validity_6b*/` trees, `s2s_physics_v1_4*.py`, `column_detect_v1_4_*.py`, holdout protocols, detector reports, `test_physics_v14*` | **NO — untracked** |
| 6B.7 candidate | `detector_validity_6b7/` + `test_physics_v14_4_6b7.py` + remediation report — **development artifacts; REALDISP evaluation NOT complete** | untracked; must be labelled unfinished |
| 7A | `ml_selection_7a/` (dataset, runner, 792-run results, manifests, prereg, report, benchmark) | **NO — untracked** |
| 7A.1 | `ml_selection_7a1/` (row-bounds audit, structural validation, retrieval proof, decision doc) | **NO — untracked** |
| 7A.2 | `ml_selection_7a2/` (randomized Bstrat, manifests, results, report, benchmark) | **NO — untracked** |
| 7A.3 | `ml_selection_7a3/` + `milestone_realworld/` (adapter, passports, package `3g.4.7-realworld`, consumer, 1,035-run results, manifests, retrieval proof, prereg, reports, inventories) | **NO — untracked** |
| supporting | `docs/research/` 44 files, `findings/` 11 reports, `tests/` ~35 new test files, assorted `experiments/results_*.json`, `pat_tokens_pamap2_v180.jsonl`, PAMAP2 v180 experiment scripts | **NO — untracked** |

Nulls, failed criteria, corrections and superseded results are all
present in the trees and must be preserved as-is (7A primary
null, defective-Bstrat correction, detector non-detections,
6B.7 pending status).

---

## 3. Milestone 7A.3 verification

All required artifacts verified present and internally consistent:

- `docs/research/ML_SELECTION_PREREGISTRATION_7A3.md` — locked
  before outcomes (file mtime precedes
  `experiment_results_7a3.json`).
- `ML_SELECTION_REPLICATION_7A3_REPORT.md`,
  `S2S_CROSS_DATASET_FOUNDATION_7A3.md`,
  `DATASET_QUALIFICATION_7A3.md`,
  `experiments/ml_selection_7a3/DATASET_EXPOSURE_INVENTORY_7A3.json`.
- `experiment_results_7a3.json` — 1,035 runs, 15 folds, all five
  contrasts (D−E +0.0381 CI[+0.0063,+0.0702] p=0.0408; D−B −0.0119
  p=0.608; D−C +0.0032; D−A −0.0266; B−E +0.0501 p=0.0023).
- `selection_manifests_7a3.jsonl` (2,106,608 records),
  `e_draw_seeds_7a3.json`, `temporal_position_stats.json`.
- `retrieval_proof_7a3.json` — 216/216 verified retrievals, all
  denial paths enforced.
- `SHA256_INVENTORY_7A3.json` — 68 files hashed.

PR narrative must preserve: subject-fold statistical unit (n=15,
not 1,035); D−E is promising-but-modest (p=0.041, marginal);
PAMAP2 primary null (−0.010, p=0.768) unchanged; no claim of
universal selection superiority; REALDISP/6B.7 explicitly pending;
7B not started.

---

## 4. Proposed PR boundaries

The three-PR structure is viable **because the untracked file sets
are directory-disjoint**. All three branch from current
`origin/main`; each adds new files only (plus the 3 modified
tracked files assigned below). No PR depends on another being
merged first for correctness — dependencies are documentary —
but merge order A→B→C is recommended so later PRs rebase onto a
main that already contains the foundation they cite.

### PR A — `preserve/3g-foundation-and-consumers`

Foundation packages, selection engine, consumers, contracts.

- `experiments/cross_embodiment/milestone_3g/` — **code only**
  (`selection.py`, `passport.py`, `harden.py`, `verifier.py`,
  `views.py`, `dimensions.py`, `temporal_audit.py`, `runner*.py`,
  `spec.py`, `pamap2.py`, `phase2_impact.py`, `__init__.py`,
  milestone_3g3/3g4/3g5 code+reports) and all `*.md` reports —
  **excluding** `outputs/` and `s2s_foundation_package*/` payload
  dirs (see §5).
- `experiments/cross_embodiment/milestone_3g/milestone_3g4/`
  code: `builder*.py`, `consumer.py`, `consumer_3g4_7.py`,
  `export.py`, `recordindex.py`, `rowmaps.py`,
  `PACKAGE_CONTRACT.md`, `export_selection_manifest_6a.py`.
- Package **manifests + small provenance only**: each
  `s2s_foundation_package*/manifest.json`, `SOURCE_POINTERS.json`,
  `provenance/`, `manifests/`, `reports/` — views/passports payloads
  handled per §5.
- `tests/test_3g*.py`, `tests/test_cross_dataset_robot.py`,
  `tests/test_mmfit_3f3*.py`, `tests/test_robot_*.py`.
- `docs/research/`: `FOUNDATION_PACKAGE_3G4_7_REPORT.md`,
  `ROW_BOUNDS_COMPATIBILITY_3G4_7.md`,
  `S2S_DATA_FOUNDATION_BENCHMARK_7A*.md` (benchmark docs belong
  with the contracts they measure — alternatively PR C; recommend
  A for 3G4_7, C for 7A*), `SELECTION_MANIFEST_V1.md`,
  `CONSUMER_ROW_BOUNDS_AUDIT_7A1.md`.
- `experiments/cross_embodiment/milestone_3f3/` + 3F3 reports
  (closest untracked relative of the foundation line).
- Modified tracked: `milestone_3f2a/.../training_readiness_matrix.json`.

Dependencies: none on B/C. Conflicts: none expected (all new
paths). Already-on-remote: milestone_3f1/3f2a/3f2b.

### PR B — `preserve/detector-research-6a-6b7`

Detector validity research, physics v1.4 line, holdout protocols.

- `s2s_standard_v1_3/s2s_physics_v1_4*.py` (v1_4 → v1_4_4),
  `s2s_standard_v1_3/adapters/column_detect_v1_4_*.py`.
- `experiments/detector_baseline_6a.py`,
  `experiments/detector_validity_6b*/` (all six dirs + dev-audit
  JSONs), `experiments/results_detector_baseline_6a.json`,
  `experiments/results_latency_benchmark_6a.json`.
- `benchmarks/latency_benchmark.py`.
- `tests/test_physics_v14*.py`.
- `docs/research/` detector set: `DETECTOR_*`, `FAULT_INJECTION_*`,
  `HOLDOUT_PROTOCOL_6B*`, `INTRA_WINDOW_SPLICE_AUDIT_6B5.md`,
  `EXTERNAL_DATASET_QUALIFICATION_6B6.md`,
  `DATASET_EXPOSURE_INVENTORY_6A.json`, `CI_DESIGN_6A.md`,
  `MILESTONE_6A*`, `MMFIT_W19_UNIT_VERIFICATION_6A1.md`,
  `ML_EXPERIMENT_PROTOCOL_V1.md` (shared protocol — include here,
  it predates 7A), `POINTWISE_JERK_RATE_AUDIT_6B4.md`,
  `STEP_DISCONTINUITY_COVERAGE_DECISION_6B7.md`,
  `DETECTOR_THRESHOLD_DECISION_D1.md`,
  `DETECTOR_REMEDIATION_6B7_REPORT.md` (labelled candidate/dev).
- `experiments/cmhad_part_b.py`, `cmhad_splice_score_audit.py`,
  related `results_cmhad_*` (C-MHAD diagnostic work sits with the
  detector-validation programme).
- Modified tracked: `README.md` (6A status paragraph),
  `column_detect.py` (unit provenance fields).

Dependencies: none on A/C for correctness; B's physics files are
new versions, no conflict with tracked v1.3/v1.4 base.
**6B.7 must be described as candidate/development; REALDISP
holdout evaluation pending (archive incomplete — see §6).**

### PR C — `preserve/ml-selection-7a-7a3`

ML selection experiments and the RealWorld replication.

- `experiments/ml_selection_7a/`, `ml_selection_7a1/`,
  `ml_selection_7a2/`, `ml_selection_7a3/` — code, indexes,
  features npz, results JSON, manifests (subject to §5 size
  policy), SHA256 inventories.
- `experiments/cross_embodiment/milestone_realworld/` — full
  producer pipeline + `s2s_foundation_package_realworld`
  (manifest/provenance committed; large views per §5).
- PAMAP2 v180 selection-utility scripts/results:
  `experiments/pamap2_*v180*.py`, `pat_pamap2_v180.py`,
  `pat_tokens_pamap2_v180.jsonl`, `results_pamap2_*`,
  `results_pat_*`, `results_level4_pamap2_loso_*`.
- `docs/research/` ML set: `ML_SELECTION_*` (prereg 7A/7A3,
  reports 7A/7A1-audit/7A2/7A3), `MILESTONE_7A1_DECISION.md`,
  `S2S_CROSS_DATASET_FOUNDATION_7A3.md`,
  `DATASET_QUALIFICATION_7A3.md`,
  `GITHUB_ABOUT_PROPOSAL.md` (repo-description draft).
- `findings/` PAMAP2/PAT/C-MHAD/DROID reports (11 files) —
  experiment narratives supporting the selection line; may also
  go to B, recommend C since most are v180-selection-related.
- `tests/` remaining new tests not claimed by A/B
  (`test_robot_*` → A actually; assign by import needs at
  implementation time).

Dependencies: cites PR A artifacts (frozen hashes referenced in
inventories); merge after A recommended. Conflicts: none expected.

### Alternative considered

A single preservation PR was rejected: ~10 GB of payload and three
scientifically distinct programmes make review impossible and
obscure the null/pending results. The directory-disjoint split is
clean; if the large-file policy (§5) removes the payload dirs,
each PR is comfortably reviewable (< ~100 MB).

---

## 5. Large-artifact policy

Repository payload today: **~10.3 GB untracked**, of which ~9 GB is
regenerable-or-hash-pinned JSON/views/manifests. Raw datasets
already live outside git (`~/S2S_data`, ~10 GB) and are covered by
`.gitignore` (`*.zip`, `*.dat`).

### Size inventory (files > 10 MB)

| artifact | size | copies | disposition |
|---|---|---|---|
| `milestone_3g/**/views/corpus_views_v3_2_2.json` | 662 MB ×5 packages + `outputs/v4` copy | **byte-identical** (sha256 `f63dc2f1…` prefix verified across all 5) | **release artifact, once** — not 6 git copies |
| `milestone_3g/outputs/v4/corpus_views_v3_2{,_1,_2}.json`, `v3_1`, `v3` | 123–583 MB each (~1.5 GB) | superseded view versions | release artifact / cold storage |
| `milestone_realworld/**/corpus_views_v3_2_2.json` | 982 MB ×2 (outputs + package) | identical content, different paths | release artifact |
| `*/views/corpus_views_v2.json` | 37 MB ×7 (3g) + 116 MB ×2 (rw) | per-package | commit the 37 MB? borderline — recommend release artifact for all |
| `ml_selection_7a/selection_manifests.jsonl` | 136 MB | unique | release artifact (hash-pinned) |
| `ml_selection_7a3/selection_manifests_7a3.jsonl` | 1.0 GB | unique | release artifact (hash-pinned) |
| `ml_selection_7a2/bstrat_random_manifests.jsonl` | 30 MB | unique | commit (under 50 MB) or release |
| `*/passports_v2.jsonl.gz` | 5–14 MB each | per package | **commit** (gzipped, integrity-pinned) |
| `passport_record_index_v2.jsonl.gz`, `SOURCE_POINTERS.json`, `provenance/`, `manifest.json`, `manifests/`, `reports/` | < 10 MB | per package | **commit** |
| `windows_index.jsonl`, `features_*.npz`, `dataset_summary.json`, `experiment_results_*.json`, `*_proof_*.json`, `temporal_position_stats.json`, `e_draw_seeds_*.json`, all `SHA256_INVENTORY_*.json` | ≤ 14 MB | unique | **commit** |
| `outputs/v4` intermediates, `test_results.log`, `__pycache__` | misc | — | exclude/log |

### Recommended mechanism

1. **Commit normally**: all code, tests, docs, manifests,
   inventories, results JSON, gzipped passports, indexes,
   provenance, package manifests. Est. PR payload ≈ 300–500 MB
   total, dominated by gzipped passports (~14 MB × ~8) and
   windows indexes — acceptable.
2. **GitHub release artifacts** (versioned, per programme):
   tarballs of the >50 MB JSON payloads —
   `s2s-views-3g4-v3_2_2.tar.gz` (the single canonical 662 MB
   file + sha256), `s2s-views-realworld-v3_2_2.tar.gz`,
   `s2s-ml-selection-manifests-7a{,2,3}.tar.gz`,
   `s2s-views-3g-legacy.tar.gz` (v4 superseded views).
   Release notes cite the SHA256_INVENTORY files for integrity.
3. **Cold storage / external drive**: `~/S2S_data/` raw datasets
   (PAMAP2 1.7 GB, RealWorld 2.5 GB, REALDISP partial, others) —
   never in git; document retrieval (public dataset URLs already
   in qualification docs).
4. **Excluded with hash references**: every excluded artifact is
   covered by an existing `SHA256_INVENTORY_*.json` or can be
   added to a new `PRESERVATION_MANIFEST.json` mapping
   path → sha256 → storage location (release tag / external path).
   **No data is discarded.**
5. `.gitignore` changes are **out of scope** (restricted); large
   files are simply never `git add`ed — pathspec-limited adds or
   a temporary exclude file (`.git/info/exclude`, which is
   local-only and not a repo modification) achieve the same.

---

## 6. Backup and recovery

**Current backup status: none found.** No bundles, no mirrored
clone, no backup directory observed; `~/S2S_data` is the only
secondary copy of *derived* inputs, not of the repo work.

A `git bundle` of HEAD captures only the 387 tracked files —
**none** of the milestone work. Recommended layered plan
(approval required before execution):

1. **Immediate**: filesystem snapshot of `/Users/timbo/S2S`
   (excluding `.git` objects optionally) + `~/S2S_data` to external
   media or cloud — restores the working tree byte-for-byte.
2. **Repo preservation**: after PRs merge, `git clone --mirror`
   to a second remote or local bare repo; verify with
   `git fsck` + spot hash checks against SHA256_INVENTORY files.
3. **Artifact preservation**: release-asset tarballs per §5 +
   `PRESERVATION_MANIFEST.json` (path→sha256→location) committed
   in PR C.
4. **Restore test**: clone the mirror to a scratch dir and run
   `python -m pytest tests/test_3g47_row_bounds.py` + one
   retrieval-proof smoke to prove restorability — do this once,
   document result.
5. REALDISP: `~/S2S_data/realdisp/realdisp_uci305.zip` is a
   **0-byte failed download** (curl error 18 after ~250 MB
   transferred). 6B.7 remains blocked; re-download required before
   the locked holdout evaluation. Do not treat as preserved data.

---

## 7. Hash verification results

- `SHA256_INVENTORY_7A1/7A2/7A3.json` present; frozen references
  (selection.py `f42cd6c9…`, consumer.py `b04d47d5…`,
  consumer_3g4_7.py, 3G.4.6 manifest, 7A/7A.2 results) verified
  unchanged during 7A.3.
- 3G.4.2–3G.4.6 `corpus_views_v3_2_2.json` confirmed
  **byte-identical** (same sha256 prefix `f63dc2f1`) — dedup is
  safe.
- Two cross-inventory "mismatches" (`consumer_3g4_7.py`,
  `test_3g47_row_bounds.py`) are the documented 7A.2 updates;
  current hashes match the 7A2 inventory. Benign.
- REALDISP archive: absent/incomplete — no hash verification
  possible; flagged as pending, not failed.

---

## 8. Unresolved risks

1. **Total-loss exposure until first commit lands** — every day
   uncommitted, the corpus exists once. Highest priority.
2. Large JSON payloads have no second copy until release
   artifacts are uploaded; SHA256 inventories exist but verify
   nothing without the bytes.
3. `main` is unprotected — accidental force-push possible;
   recommend enabling protection after PRs land (user decision).
4. 6B.7/REALDISP pending — must stay labelled unfinished in all
   PR text; the 0-byte zip must not be mistaken for data.
5. `tests/` new files reference untracked modules — tests only
   pass once PRs A–C all land; note in PR descriptions.
6. `benchmark_run_latest.json`, `test_results.log`, `__pycache__`
   are transient — exclude from commits.
7. `docs/research/GITHUB_ABOUT_PROPOSAL.md` exists — review before
   publishing repo description.

---

## 9. Proposed PR titles & descriptions (drafts — do not create yet)

### PR A

**Title:** `preserve: 3G foundation packages, selection engine, and consumer contracts (3G–3G.4.7)`

**Body:**
```
## Summary
- Preserve the complete 3G data-foundation line: selection policy
  3g.2.selection.v3.2.2 (frozen), passport/harden/verifier/views
  pipeline, dataset adapters (PAMAP2), and foundation packages
  3G.4–3G.4.6.
- Add consumer contract 3G.4.7 (consumer_3g4_7.py) fixing the
  producer/consumer row_bounds_state vocabulary mismatch
  ('present' accepted only under the documented v3.2.2 contract;
  all other literal checks unchanged) + full test suite.
- Commit package manifests, provenance, record indexes, gzipped
  passports and reports; multi-hundred-MB view JSONs are preserved
  as hash-pinned release artifacts (see PRESERVATION_MANIFEST).

#### Test plan
- [x] tests/test_3g47_row_bounds.py — 32/32 pass
- [x] 303/303 retrieval proof reproduced (7A.1)
- [x] exhaustive structural validation 159,255 coverage records
- [ ] CI: pytest tests/test_3g*.py

Generated with [Devin](https://devin.ai)
```

### PR B

**Title:** `preserve: detector validity research 6A–6B.7 (incl. pending REALDISP holdout)`

**Body:**
```
## Summary
- Preserve detector baseline (6A), preregistered validity
  protocol, fault-injection spec, dataset exposure inventory and
  approval records.
- Add physics engine v1.4 → v1.4.4 and column_detect v1.4.x
  adapters with per-milestone test suites (6B.2–6B.5 splice,
  rate, threshold, intra-window audits).
- Include 6B.7 candidate remediation artifacts clearly labelled
  DEVELOPMENT — the REALDISP holdout evaluation is NOT complete
  (archive download failed; eval pending).
- Null results, failed criteria and documented corrections are
  preserved as research record.

#### Test plan
- [x] tests/test_physics_v14*.py per revision
- [x] detector baseline reproducibility (benchmarks/latency_benchmark.py)
- [ ] CI: pytest tests/test_physics_v14*.py tests/test_column_detect.py

Generated with [Devin](https://devin.ai)
```

### PR C

**Title:** `preserve: ML selection research 7A–7A.3 and RealWorld replication`

**Body:**
```
## Summary
- Preserve PAMAP2 selection experiments 7A (primary D-vs-B null:
  -0.010, p=0.768), 7A.1 row-bounds audit, 7A.2 randomized
  composition-matched control (exploratory D advantage +0.059),
  and 7A.3 independent replication on RealWorld HAR 2016.
- 7A.3 preregistered primary D-vs-E: +0.038 macro-F1,
  CI [+0.006,+0.070], p=0.041, 12/15 subject folds — subject-fold
  statistics, n=15; promising but modest; does not establish
  universal selection superiority. PAMAP2 primary null unchanged.
- RealWorld producer pipeline + foundation package
  (contract 3g.4.7-realworld): 69,941 passports, 216/216 verified
  exact-row retrievals, all denial paths fail-closed.
- Large manifests preserved as hash-pinned release artifacts;
  SHA256 inventories committed for every milestone.

#### Test plan
- [x] experiment_results_7a3.json — 1,035 runs reproducible
- [x] retrieval_proof_7a3.json — 216/216 + denials
- [x] SHA256_INVENTORY_7A3.json — 68 files
- [ ] CI: pytest (selection tests once PRs A/B land)

Generated with [Devin](https://devin.ai)
```

---

## 10. Recommended sequence (awaiting approval)

1. Approve PR plan + large-file policy.
2. Create branches off `origin/main` per PR; pathspec-limited
   `git add` (never stage payload JSONs); use
   `.git/info/exclude` for local large-file exclusion (not a repo
   change).
3. Merge A → B → C in order; open PRs with the drafted bodies.
4. Upload release-asset tarballs + `PRESERVATION_MANIFEST.json`.
5. External snapshot of working tree + `~/S2S_data`; mirror clone;
   restore test.
6. Resume REALDISP download for 6B.7 (separate task).
