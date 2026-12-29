# ALOHA Real-Data Audit Findings

Dataset: `s-choi/static_aloha_3_cams_lerobot_3.0` @ commit
`31be47294e0d65f47290b2823c285b0e3265118f`, LeRobot v3.0,
Apache-2.0. 825 episodes / 501,850 frames / 50 fps. Parquet +
metadata only — **no videos**.

## Structure and admission

- `index` contiguous, no duplicates; per-episode `frame_index`
  contiguous; no non-finite values. Clean.
- `s2s-admission` 0.2.0rc1: **825/825 ADMISSIBLE**, full scan
  consistent. Four explained constant channels (zero `base_v`/
  `base_w` actions; quasi-static gripper velocities).

## Action–state semantics

14 assessable dims: 12 joint dims (radians; action = leader position
target, state = follower position — consistent with ALOHA control)
+ 2 gripper dims as a **separate** aggregate. `base_v`/`base_w` are
constant zero with no state counterpart → NOT_ASSESSED.

## Tracking audit

Per-dim min-lag(1–5) mean |state−action|, thresholds = 3× dataset
median (not the PushT value):

- Joint dims: median 0.0108, max 0.0185 vs threshold 0.0325 →
  **0 anomalies**.
- Gripper dims: median 0.0458, threshold 0.1374 → **3 candidate
  anomalies**: episodes 249, 250, 708 — all unverified.

## Episode 708 — comparative audit (8.2.7.8)

- Right-gripper **state constant all 300 frames** (−0.025711) while
  its action varies (5 unique values, −0.2385…−0.2185); tracking
  error flat 0.211 at lags 1–5 and exploratory 10/20/50. Left
  gripper normal.
- Action-only nearest-neighbour cohort (825 episodes, z-score over
  action mean/min/max/std/range/n_unique/length): all 10 nearest
  comparators + 10 task-matched episodes show normal
  state-tracks-action behavior (offsets 0.029–0.051 vs 708's 0.211).
- **Ep708 is the only episode in 825 with a constant
  right-gripper state**; its offset is at the 99.76th percentile.
- Same-task episode 670 shows rich right-gripper motion, so the
  task does not explain it.

**Classification: `UNRESOLVED`** — strongest candidate anomaly in
the dataset, not a confirmed defect. Requires video or robot-side
logs to resolve; none were available.

## What this is not

A real-data audit — **no confirmed real-world defects**. Candidate
anomalies are statistical outliers pending independent evidence.
Figures: `figures/aloha_ep708_*`, `aloha_right_gripper_dataset.*`.
