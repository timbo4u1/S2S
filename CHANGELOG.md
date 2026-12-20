# Changelog

## Unreleased — public admission MVP integration

### Added
- `s2s_admission` package: evidence-gated, experiment-specific dataset
  admission (`python -m s2s_admission` with `inspect`, `assess`,
  `validate`, `manifest`, `verify`). Public port of the internally
  validated 8.2.2 MVP (`s2s.dataset_admission.v1`) generalized to the
  `s2s.profile.v1` profile format. Stdlib only, Python 3.9+.
- Bundled synthetic demo profile (`profiles/synthetic_profile/`) with
  6 episodes, 3 requirements documents, and content files — exercises
  ADMISSIBLE / CONDITIONAL / INADMISSIBLE / BLOCKED_NOT_ESTABLISHED.
- Public admission test suite (`tests/test_admission_mvp.py`, 18 tests).
- Product docs: architecture, DROID case study, supported-datasets
  limitations, positioning/readiness/claims/license/discovery notes.
- `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, `CITATION.cff`.

### Notes
- `s2s-admission` is **not** part of the `s2s-certify` PyPI
  distribution; it runs from a repository checkout.
- DROID pilot artifacts are not redistributed; see
  `docs/product/DROID_ADMISSION_MVP.md` for aggregate results.

## 1.8.0 — 2026-09

- Physics certification pipeline (`s2s-certify`, `s2s-refinery`),
  domain classifier, dataset adapters, benchmarks. See GitHub
  releases and Zenodo DOI 10.5281/zenodo.22912004.
