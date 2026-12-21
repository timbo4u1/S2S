# S2S Preservation PR Execution Report

Date: 2025-12-14. Executor: Devin. Scope: Phases 1–6 of the preservation
task — backup, public-repo preflight, and three preservation PRs.
**No PR was merged. No push to `main` was made.**

Audit basis: `docs/research/GITHUB_PRESERVATION_AND_PR_READINESS.md`.

---

## 1. Backup verification (Phase 1)

- Branch at backup time: `feat/cross-embodiment-mmfit-3f2b` @ `07bf577fa`
  (fully pushed; already merged via PR #34).
- Backup archive: `/Users/timbo/S2S_preservation_backup_20251214.tar`
  - Size: 10 GiB (11.2 GB decimal)
  - SHA-256: `2c51b1f7f96574d86bf66bf65857483881804406dfc03f8b21b8d30589ffd590`
  - Integrity: `tar -tf` lists 3,350 entries successfully
  - Contents: full working tree including all 135 untracked entries,
    the 3 modified tracked files, committed history context, experiment
    artifacts and hash inventories. Datasets under `~/S2S_data` are
    outside the repo and were not duplicated into the tar (they remain
    in place; the tar covers the repository working tree).
- Restore path: `tar -xf S2S_preservation_backup_20251214.tar -C <dir>`
  reproduces the working tree; committed history is additionally on
  GitHub (`main` + the three preservation branches).
- Original project files were not deleted or moved at any point.

## 2. Public-repository preflight (Phase 2)

- **Secrets scan**: staged diffs for all three PRs searched for
  `AKIA*`, `BEGIN * PRIVATE KEY`, `ghp_*`, `sk-*`, api-key/secret/token
  patterns — no credentials found. Keyword hits were false positives
  (docs mentioning "token", a test writing `b"secret"` to a temp file).
- **Absolute local paths**: present in research scripts/tests
  (`/Users/timbo/S2S_data/...`, `Path.home()/"S2S_data"`). These are the
  author's own paths, consistent with the public repo owner; they
  reveal no credentials. Left unchanged to preserve reproducibility.
- **Licenses / third-party data**: raw datasets (PAMAP2, RealWorld
  zips, WISDM/DSADS/Opportunity/C-MHAD evaluation inputs, REALDISP
  partial download) are **excluded** — they live under `~/S2S_data`
  outside the repo. The one in-repo third-party payload found
  (`milestone_3e1/downloads/` LeRobot parquet/mp4, Apache-2.0) was
  excluded from the PR diff; only its `README.md` dataset card is
  committed. **Incident note**: commit `6d1c7331c` on PR A briefly
  contained those payloads due to an overly broad `git add -A`; they
  were removed in `e82900524` the same day. The blobs remain reachable
  in that intermediate commit's history on the PR branch (not in the
  PR head tree). If desired, the branch can be squashed/rebased to
  purge them — that requires explicit approval (no force-push was
  performed).
- **REALDISP**: `~/S2S_data/realdisp/realdisp_uci305.zip` is 0 bytes
  (failed download). 6B.7 is labelled development/pending everywhere;
  nothing claims the REALDISP evaluation is complete.
- **Large artifacts**: files >50 MB excluded per the audit policy and
  recorded with SHA-256 + storage references in
  `experiments/EXCLUDED_LARGE_ARTIFACTS_PR_C.json` (PR C) and the
  per-milestone `SHA256_INVENTORY_*.json` / package
  `reproducibility_manifest_*.json` files (all PRs). Excluded items
  remain in the working tree and in the Phase-1 backup tar; they can
  be published as versioned release assets on approval.
- `.gitignore` was not modified; no repository rules were changed.

## 3. Environment-gated tests

`tests/conftest.py` (PR A) skips 114 integration tests **only when**
their required artifacts are absent (frozen package `views/` files,
`~/S2S_data/pamap2`, the ALOHA parquet). On the research workstation —
where all artifacts exist — the same tests execute normally (verified:
full local suite 1226 passed / 91 skipped before gating; the gated set
was validated to run when artifacts are present). CI runs the portable
subset. This was necessary because package manifests require
`corpus_views_v3_2_2.json` (~694 MB, over GitHub's 100 MB file limit)
and raw datasets are intentionally uncommitted.

Two small compatibility fixes were required for CI and are documented
in their commit messages: `h5py` made optional in `robot_probes.py`
(only used by `load_h5_episode`, untested paths), and three
`test_cross_dataset_robot` cases plus 21 `test_robot_aloha_adapter`
cases gated on the absent parquet/pandas stack.

## 4. PR inventory

### PR A — `preserve/3g-foundation-and-consumers` → `main`

- URL: https://github.com/timbo4u1/S2S/pull/35
- Head SHA: `ebb98c0a71d8099013bcf5258c06e4c132944219`
- Files: 572 changed (493k insertions) — selection v3.2.2, packages
  3G.4–3G.4.6, consumer 3G.4.7, cross-embodiment milestones 2A–3E3/3F3,
  MM-Fit/LeRobot/robot adapters, fixtures, reports, hash inventories,
  61 test files + `tests/conftest.py`
- Excluded: package `views/` JSONs (39 MB / 694 MB), `downloads/`
  payloads, `__pycache__`
- CI: **pass** — https://github.com/timbo4u1/S2S/actions/runs/49303974176
  (4m39s; earlier iterations fixed h5py import and two gating gaps)

### PR B — `preserve/detector-research-6a-6b7` → `main`

- URL: https://github.com/timbo4u1/S2S/pull/36
- Head SHA: `4979e42aa13952ad453afacdc2fa897c3a642c3e`
- Files: 141 changed — physics `s2s_physics_v1_4`→`v1_4_4`, column-detect
  `v1_4_1`→`v1_4_4` + unit-provenance fix, detector 6A baseline,
  validity 6B–6B.6 experiments/protocols/reports/hashes, 6B.7 marked
  development/pending (REALDISP not complete), latency benchmark,
  27 research docs, 5 test modules (108 tests)
- CI: **pass** — https://github.com/timbo4u1/S2S/actions/runs/49296490156
  (539 passed, 22 skipped)

### PR C — `preserve/ml-selection-7a-7a3` → `main`

- URL: https://github.com/timbo4u1/S2S/pull/37
- Head SHA: `d798ccf04edd430ed4648833071eab7cf1567980` (+ this report's
  commit)
- Files: 127 changed — 7A/7A.1/7A.2/7A.3 pipelines, results, manifests
  index, seeds, temporal stats, retrieval proofs, SHA-256 inventories,
  RealWorld producer pipeline + `s2s_foundation_package_realworld`
  (contract `3g.4.7-realworld`), PAMAP2 v180/PAT experiments,
  `findings/`, research docs
- Excluded (>50 MB, hash-pinned in `EXCLUDED_LARGE_ARTIFACTS_PR_C.json`):
  `ml_selection_7a/selection_manifests.jsonl` (124 MB),
  `ml_selection_7a3/selection_manifests_7a3.jsonl` (1.0 GB),
  RealWorld `corpus_views_v2/v3_2_2.json` (116 MB / 982 MB ×2),
  `results_pamap2_corruption_detection_v180.json` (58 MB)
- CI: **pass** — https://github.com/timbo4u1/S2S/actions/runs/49298207872

## 5. Scientific-integrity notes

- PR narratives preserve the honest statistics: 7A.3 D vs E
  +0.038 (p=0.041, n=15 folds, modest); D vs uniform random null
  replicates (−0.012, p=0.61); PAMAP2 primary null unchanged
  (−0.010, p=0.768); exploratory Bstrat +0.059 labelled exploratory.
- Failed criteria, negative results, protocol deviations, the
  defective deterministic Bstrat (superseded, not deleted), and the
  REALDISP pending status are all preserved.
- No milestone-7B (unfinished) work was included.

## 6. Merge order and remaining state

- Recommended merge order: **A → B → C** (independent diffs; no file
  overlaps except `tests/conftest.py` exists only in A).
- All three PRs are **open, unmerged**, `MERGEABLE`, targeting `main`.
  *(Historical note added 2026-12-21: PRs #35, #36 and #37 have since
  been merged — `bf81c225a`, `fd92efc3d`, `5b4f026fa` respectively.)*
- Remaining local changes in `/Users/timbo/S2S`: the working tree is
  unchanged — all milestone files remain untracked locally (the PRs
  were assembled in separate worktrees under `/tmp/s2s_pr*`). After
  the PRs merge, `git clean`-equivalent local state can be reconciled
  at the user's discretion; nothing was deleted.
- Excluded artifacts' storage references: local backup tar
  `~/S2S_preservation_backup_20251214.tar`, working tree, and
  `~/S2S_data` for datasets. Release-asset publication awaits approval.

## 7. Unresolved risks

- Intermediate commit `6d1c7331c` on PR A contains ~24 MB of
  Apache-2.0 LeRobot payloads in history (removed at HEAD). Purge
  requires rebase + force-push — **needs explicit approval**.
- `tests/conftest.py` gating is nodeid-explicit; future test additions
  that need local artifacts must extend `_GATED_PATHS`.
- Excluded large manifests are not in git; if the backup tar and
  working tree are both lost, they are unrecoverable — publish as
  release assets promptly after merge approval.
- REALDISP download still failed (0-byte zip); 6B.7 remains pending.

## 8. Hashes

- Backup tar SHA-256: `2c51b1f7f96574d86bf66bf65857483881804406dfc03f8b21b8d30589ffd590`
- PR head SHAs: §4. CI run URLs: §4.
