# Reproducibility

Exact reproduction of the PushT experiments uses the **byte-identical
harnesses** in `scripts/harness_8_2_7_4/` and
`scripts/harness_8_2_7_5/` (SHA-256 verified against the experiment
archives). Nothing here is a reimplementation.

## 1. Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
```

Two dependency sets are listed: the analysis/diagnostics env
(numpy, pyarrow, s2s-admission) and the training/simulator env
(torch, gymnasium, gym-pusht, pygame, pymunk, shapely, opencv).
Python 3.11 was used.

`s2s-admission==0.2.0rc1` is pinned by wheel SHA-256
(`eea52ac3…`). It is **not redistributed** in this repository (BSL-1.1
release candidate; see DATA_SOURCES.md). Options:

- obtain the wheel from the project maintainer and verify the hash;
- or build from source at the `audit/lerobot-v3-0.2.0rc1` ref of this
  repository (path `admission-dist/`) once that ref is public;
- or skip G1: the GO-producing tracking detector
  (`tracking_diagnostic.py`) is self-contained and needs no wheel.

## 2. Pinned inputs

```bash
python scripts/verify_inputs.py \
    --dataset <pusht_v3_dir> \
    --wheel <s2s_admission-0.2.0rc1-....whl> \
    --expect-installed
```

Expected: parquet SHA-256 `8b4d978e…`, `codebase_version v3.0`,
206 episodes, feature shapes state[2]/env_state[16]/action[2].

Dataset acquisition (state-only, no videos):

```bash
# lerobot/pusht_keypoints @ ace8c161a68bc025c21a5f29f85b86a9a2c5e64b
BASE=https://huggingface.co/datasets/lerobot/pusht_keypoints/resolve/ace8c161a68bc025c21a5f29f85b86a9a2c5e64b
mkdir -p data/pusht_v3/data/chunk-000 data/pusht_v3/meta/episodes/chunk-000
curl -L $BASE/data/chunk-000/file-000.parquet -o data/pusht_v3/data/chunk-000/file-000.parquet
curl -L $BASE/meta/info.json -o data/pusht_v3/meta/info.json
curl -L $BASE/meta/tasks.parquet -o data/pusht_v3/meta/tasks.parquet
curl -L $BASE/meta/episodes/chunk-000/file-000.parquet -o data/pusht_v3/meta/episodes/chunk-000/file-000.parquet
```

(Adjust filenames to the actual v3.0 layout; `meta/stats.json` may
also be present.) ALOHA parquet/meta for the audit:
`s-choi/static_aloha_3_cams_lerobot_3.0` @ `31be4729…` — same resolve
pattern; **do not download video shards**.

## 3. Required experiment layout

Each harness computes paths relative to its own location
(`DELIV = <script>/../`). Copy the harness directory to an experiment
root and add sibling directories:

```
repro_8_2_7_4/
  src/s2s_vs_random.py          # from scripts/harness_8_2_7_4/src/
  data/pusht_v3/                # pinned dataset
  data/pusht_v3_corrupted/      # created by `prepare`
  wheel_ref/s2s_admission-0.2.0rc1-py3-none-any.whl  # required for `verify`
  results/                      # created automatically
```

```
repro_8_2_7_5/
  src/phase_a.py phase_b.py tracking_diagnostic.py
  data/pusht_v3/
  data/pusht_v3_corrupted_314159/   # created by phase_a corrupt
  results/
```

## 4. Commands

### Diagnostics only (no training)

```bash
cd repro_8_2_7_4
python src/s2s_vs_random.py verify
python src/s2s_vs_random.py prepare   # corruption + S2S diagnostics + arms
python src/s2s_vs_random.py report

cd ../repro_8_2_7_5
python src/phase_a.py baseline        # semantics + clean tracking + freeze threshold
python src/phase_a.py corrupt         # seed 314159 realization
python src/phase_a.py detect          # G1/G2/G3 + acceptance gate
```

### Full training + evaluation (long-running)

```bash
cd repro_8_2_7_4 && python src/s2s_vs_random.py train   # seeds 0-4, eval 0-49
cd ../repro_8_2_7_5 && python src/phase_b.py arms && python src/phase_b.py train  # seeds 101-105, eval 200000-200049
```

`train` is resumable per (arm, seed) in `results/results.json`.

### Smoke test (reduced, verifies code path only)

```bash
python scripts/smoke_test.py --harness repro_8_2_7_4 --steps 200 --eval-seeds 200000,200001
python scripts/smoke_test.py --harness repro_8_2_7_5 --steps 200 --eval-seeds 200000,200001
```

### Compare against recorded results

```bash
python scripts/summarize_results.py \
    --exp74 repro_8_2_7_4/results/results.json \
    --exp75 repro_8_2_7_5/results/results.json
```

Expected arm means are embedded in the script (8.2.7.4: 0.144/0.0/
0.004/0.0/0.144; 8.2.7.5: 0.088/0.0/0.008/0.0/0.124/0.0/0.124).

### ALOHA episode 708

```bash
# comparative cohort analysis (action-only NN selection)
ALOHA_DATA_ROOT=<aloha_dataset_root> python scripts/aloha_episode_708_compare.py

# extract episode 708 rows locally (SHA-256 gated; writes CSV on YOUR machine)
python scripts/extract_episode_708.py <path-to-aloha-file-000.parquet> --out episode_708.csv

# figures
ALOHA_DATA_ROOT=<aloha_dataset_root> python scripts/make_708_figures.py
```

`scripts/reproduce.sh` wraps the verification + detection-only +
smoke stages.
