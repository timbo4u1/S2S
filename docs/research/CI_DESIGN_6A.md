# CI Design — Milestone 6A

Current state: single `.github/workflows/ci.yml` (push/PR to main,
Python 3.11, installs `pytest cryptography numpy scipy
scikit-learn`, runs import checks, certify smoke, signing, classifier,
adapters, zero-dep audit, pip-audit, benchmark smoke, then
`pytest tests/ -v -x`).

Supported Python: the repo targets **Python 3.9+** (README badge,
`python-3.9%2B`); local dev runs 3.9.6. pyproject/CI must not claim
versions not actually tested — proposed matrix is **3.9 and 3.11**
(3.9 = floor, 3.11 = current CI), extended only after a verified run.

## 1. Pull-request CI (`ci-pr.yml` — proposal)

Fast gate, no heavy dataset/model dependencies:

- `actions/setup-python` matrix [3.9, 3.11].
- `pip install -e . pytest "cryptography>=46.0.5" numpy scipy
  scikit-learn` (same as today).
- `python -m compileall -q .` on changed packages (import/compile).
- Focused pytest selection:
  - `tests/test_physics_laws.py tests/test_sensor_freeze.py
    tests/test_spectral_flatness.py` — detector law regressions.
  - `tests/test_3g4_correction4*.py tests/test_3g4_package.py
    tests/test_3g5_independent.py tests/test_3g_hardening_p*.py` —
    package-contract + independent-client + fail-closed suites.
  - `tests/test_mmfit_adapter.py tests/test_cross_embodiment_*.py` —
    adapter/schema regressions.
  - selection/graph/passport/row-map tests (the 3g suite files).
- Zero-dependency audit + `pip check` + `pip-audit` (security).
- Changed-component tests: a path-filter step runs the test files
  matching changed source (documented mapping, not magic).

## 2. Full regression CI (`ci-full.yml` — scheduled/manual only)

- `workflow_dispatch` + weekly schedule; NOT on every PR.
- Single Python (3.11) to bound cost; matrix optional later.
- `HF_HUB_OFFLINE=1` with pre-cached model assets (the
  `test_semantic_mismatch` HuggingFace CDN stall is a known
  environment issue — offline mode is the documented workaround).
- Full `pytest tests/ -q` (~15 min uncontended; much longer under
  parallel load — do not run alongside other heavy jobs).
- Package-integrity tests: relocated-package parity via
  `milestone_3g5/validate.py` (copies ~700 MB packages — expensive,
  hence manual/scheduled only).
- Latency benchmark (`benchmarks/latency_benchmark.py`) reported as
  an artifact, NOT a hard gate on shared runners (see §3).

## 3. Latency benchmark policy

`test_sensor_freeze.py::test_latency_budget` asserts mean <5 ms over
50 iterations after 5 warmups. It is load-sensitive: it failed once
under heavy parallel I/O (three ~700 MB package jobs) and passed
standalone in 4.6 s (median ~2.24 ms, P95 ~2.66 ms over 3×300 iters —
`experiments/results_latency_benchmark_6a.json`).

Proposal:

- KEEP the test and the 5 ms budget unchanged.
- ADD `benchmarks/latency_benchmark.py` as the canonical measurement
  (warm-up count, iterations, median, P95, env, Python version).
- In PR CI run it as a **report-only** step (no assert) so shared-
  runner noise cannot flake the gate; the functional
  `test_latency_budget` stays in the suite but is marked
  `@pytest.mark.slow`-style excluded from the PR fast gate and kept
  in full regression where the runner is dedicated.
- Rationale: a hard 5 ms assert on a shared CI runner measures
  runner noise, not engine latency. The benchmark artifact preserves
  the budget evidence without false failures.

## 4. Implementation status

Design documented; workflow files are a PROPOSAL — no workflow was
modified in this milestone (CI changes require runner verification
before merge). Suggested filenames: `.github/workflows/ci-pr.yml`,
`.github/workflows/ci-full.yml`; keep `ci.yml` as the PR gate until
the split is verified.
