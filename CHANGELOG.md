# Changelog

## Unreleased — public admission MVP integration

### Added
- `s2s_admission` package: evidence-gated, experiment-specific dataset
  admission (`python -m s2s_admission` with `inspect`, `assess`,
  `validate`, `manifest`, `verify`). Public port of the internally
  validated 8.2.2 MVP (`s2s.dataset_admission.v1`) generalized to the
  `s2s.profile.v1` profile format. Stdlib only, Python 3.9+.
- Bundled synthetic demo profile (`admission-dist/s2s_admission/profiles/synthetic_profile/`) with
  6 episodes, 3 requirements documents, and content files — exercises
  ADMISSIBLE / CONDITIONAL / INADMISSIBLE / BLOCKED_NOT_ESTABLISHED.
- Public admission test suite (`tests/test_admission_mvp.py`, 18 tests).
- Product docs: architecture, DROID case study, supported-datasets
  limitations, positioning/readiness/claims/license/discovery notes.
- `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, `CITATION.cff`.

- `admission-dist/`: standalone `s2s-admission` 0.1.0 distribution
  (wheel + sdist, console script `s2s-admission`, bundled synthetic
  profile, stdlib only). Published to PyPI as `s2s-admission==0.1.0` on 2026-12-21.
- `.github/workflows/release-admission.yml`: PyPI Trusted Publishing
  (OIDC) — operational; used for the first `s2s-admission` publication.
- `admission-dist-packaging` CI job: dist build, twine check, wheel
  audit, clean-venv install + synthetic e2e.
- Docs: installation guide, packaging audit, PyPI release-candidate
  report, SHA-256 inventory (milestone 8.2.5).

### Notes
- `s2s-admission` is **not** part of the `s2s-certify` PyPI
  distribution; install it separately via
  `python -m pip install s2s-admission==0.1.0` or from `admission-dist/`.
- DROID pilot artifacts are not redistributed; see
  `docs/product/DROID_ADMISSION_MVP.md` for aggregate results.

## s2s-admission 0.1.0 — 2026-12-21

First public release of the standalone `s2s-admission` distribution
(separate from `s2s-certify`, which remains at 1.8.0). Published to
PyPI via `release-admission.yml` run `50785842438` —
`workflow_dispatch` on `main` @ `67fb22b`, `pypi` deployment
owner-approved. Wheel `s2s_admission-0.1.0-py3-none-any.whl` and sdist
`s2s_admission-0.1.0.tar.gz` uploaded; PEP 740 publish attestations
verified; independent PyPI read-back and clean installs (py3.9/3.11)
passed. No version tag or GitHub Release was created for 0.1.0.
Full record: `docs/product/S2S_ADMISSION_PYPI_RELEASE_RECORD_0_1_0.md`.
Future releases use version bump + `s2s-admission-v*` tag trigger.

## 1.8.0 — 2026-09

- Physics certification pipeline (`s2s-certify`, `s2s-refinery`),
  domain classifier, dataset adapters, benchmarks. See GitHub
  releases and Zenodo DOI 10.5281/zenodo.22912004.
