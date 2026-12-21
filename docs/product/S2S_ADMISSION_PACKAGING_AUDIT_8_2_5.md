# S2S Admission — Packaging Audit (Milestone 8.2.5)

Scope: `admission-dist/` standalone distribution `s2s-admission` v0.1.0,
built from PR #38 branch `feat/public-admission-mvp` working tree.
(Historical note: PR #38 has since merged, the LICENSE scope was
aligned project-wide in PR #44, and `s2s-admission==0.1.0` was
published to PyPI on 2026-12-21 via `workflow_dispatch` run
`50785842438` — the "inert until owner configures" statements below
are pre-publication history. See
`S2S_LICENSE_ALIGNMENT_IMPLEMENTATION_8_2_5_2_2.md` and
`S2S_ADMISSION_PYPI_RELEASE_RECORD_0_1_0.md` for current state.)
Existing `s2s-certify` distribution untouched (still v1.8.0, still
excludes `s2s_admission` — CI-guarded).

## Artifacts

| Artifact | SHA-256 |
|---|---|
| `s2s_admission-0.1.0-py3-none-any.whl` | `d8704f425b314baaa134c2aa5d3dd4e76aa5c470f57bee52b885f3783c3eac7f` |
| `s2s_admission-0.1.0.tar.gz` | `e61ad5c80c4b8f584fc93664ca71f6a00ca19376a42b0bbfc67c88c811359f00` |

`twine check`: **PASSED** (both artifacts).

## Wheel content audit

Wheel contains exactly:

- `s2s_admission/` — `__init__.py`, `__main__.py`, `cli.py`, `core.py`
- `s2s_admission/profiles/` + `synthetic_profile/` — `profile.json`,
  `requirements/{r1,r2,r3}*.json`, `content/syn-ep-000..005.bin`
  (6 tiny fabricated fixtures), `__init__.py` files
- `s2s_admission-0.1.0.dist-info/` — METADATA, WHEEL, entry_points.txt
  (`s2s-admission = s2s_admission.cli:main`), LICENSE under
  `licenses/`

**Excluded by construction** (separate build root; verified):
`s2s_standard_v1_3`, DROID/RLDS/HDF5 data, research `experiments/`
outputs, absolute local paths, logs, checkpoints, credentials.
Negative-pattern scan of wheel names (`.h5`, `.tfrecord`, `droid`,
`/users/`, `s2s_standard`) → zero hits.

## sdist content audit

`LICENSE`, `README.md`, `pyproject.toml`, `PKG-INFO`, full
`s2s_admission/` package incl. bundled synthetic profile. No VCS
metadata, no build artifacts, no tests (tests live at repo root and run
against the checkout via `PYTHONPATH`-free `sys.path` insertion).

## Dependency audit

`dependencies = []`. CLI and core import only stdlib modules
(`argparse, json, hashlib, pathlib, sys, time, dataclasses`-family).
Verified by clean-venv installs with zero `pip install` beyond the
artifact itself. `dev` extra adds `pytest>=7.0` (not shipped in wheel
metadata dependencies).

## Install & execution verification

Two clean venvs (Python 3.9.6 system, Python 3.11.13 Homebrew), no
repository on `PYTHONPATH`, run outside any checkout:

- wheel install → `s2s-admission --help`, `python -m s2s_admission
  --help`, inspect/assess/validate×3/manifest×2/verify → all PASS.
- sdist install (`pip install s2s_admission-0.1.0.tar.gz`) → same
  matrix PASS.
- Determinism: two `manifest r1` runs → byte-identical file, same
  `manifest_sha256`.
- Tamper test: editing one manifest field → `verify` reports
  `FAILURES PRESENT`, exit code 1.
- Cross-version: identical CLI behavior on 3.9 and 3.11.

### Determinism caveat (documented, not a defect of this build)

`manifest_sha256` embeds the **absolute resolved path** of the
requirements file (and per-record source paths). Two installs in
different locations produce different manifest hashes for identical
evidence. Determinism guarantee is per-installation/machine. Frozen
semantics were not modified to "fix" this; flagged for a future
normalization option.

## Supply-chain / release security

- `.github/workflows/release-admission.yml`: PyPI **Trusted Publishing**
  via OIDC (`pypa/gh-action-pypi-publish`), protected `pypi` GitHub
  environment, `permissions: {}` default with `contents: read` on build
  and `id-token: write` only on publish. **No tokens or secrets.**
  Triggers: `workflow_dispatch` or tag `s2s-admission-v*` — inert until
  owner configures PyPI trusted publisher + protected environment.
- Existing `ci.yml` gained `admission-dist-packaging` job: build,
  `twine check`, wheel audit, clean-venv install, console-script +
  synthetic e2e. No publishing step, no credentials.
- Root `pyproject.toml` (s2s-certify) untouched; required CI job `test`
  unchanged.

## Python version support

Claimed: 3.9–3.12 (classifiers). Verified locally: 3.9.6, 3.11.13.
3.10/3.12 covered by CI matrix (`admission-python-compat`,
`admission-dist-packaging` on `ubuntu-latest` py3.11). No version
claimed without install+CLI+test success.

## Residual risks

1. Name `s2s-admission` still available at audit time — must be
   re-checked and claimed at publication; squatting risk is low but
   real.
2. BUSL-1.1 license choice for a pip package is unusual for
   scientific tooling; owner should confirm intent before publish
   (consistent with repo license, unchanged by this milestone).
3. Alpha status — README/docs must carry the limitations above.
