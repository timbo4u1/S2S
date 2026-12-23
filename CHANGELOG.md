# Changelog

## Unreleased — `s2s-admission` 0.1.1 candidate (engine hardening)

Remediates all findings of the published-artifact safety audit
(`s2s-admission==0.1.0`, milestone 8.2.6.2.3). **Candidate only — not
published to PyPI; 0.1.0 remains the latest release.**

### Security/trustworthiness fixes
- `validate` and `manifest` now enforce the evidence-consistency gate
  in the engine itself: profiles with `assess_consistent=false`
  (e.g. `all_finite:false` declared ADMISSIBLE) are refused with a
  structured `ProfileInconsistentError` (exit 2) — no admission
  decisions or manifests can be produced from them. Direct
  `validate_episode` calls are gated per-episode as well.
- Strict requirements schema validation (`s2s.experiment_requirements.v1`):
  unknown/misspelled keys at any level, wrong types (incl. string
  `"false"` for booleans, bools for integers), unsupported
  `conditional_policy`/`modalities` values, and incorrect `schema`
  identifiers are rejected with machine-readable diagnostics
  (`RequirementsError`, CLI exit 2, no traceback).
- `manifest --validation-file` removed: manifest decisions are always
  engine-generated. `verify` now recomputes every admission decision
  from the supplied profile + exact requirements document (SHA-256 +
  experiment_id identity) and reports `integrity_passed`,
  `decisions_verified`, and `semantic` results separately;
  `all_passed` requires BOTH. `verify` accepts `--requirements`
  (defaults to the path recorded in the manifest).

### Compatibility changes (documented)
- `core.build_manifest(profile, requirements_path)` replaces
  `build_manifest(validation, profile)`; `verify_manifest` gained a
  `requirements_path` parameter and stricter `all_passed` semantics
  (semantic decision verification is now mandatory for success).
- CLI `manifest` requires the requirements argument;
  `--validation-file` no longer exists.

### Tests
- `tests/test_admission_hardening.py` (24 tests) reproduces every
  0.1.0 audit finding: consistency bypass, requirement-key typos,
  type confusion, policy/modality enums, schema identifier, and
  fabricated-manifest verification.

### Profile/evidence typed schema (post-merge hardening, closes re-audit R1/R2)
- New `s2s_admission/profile_schema.py`: `s2s.profile.v1` is now a
  validated input contract on every entry point (`load_profile`,
  `inspect`, `assess`, `validate_dataset`, `validate_episode`,
  `build_manifest`, `verify`). Wrong JSON types, missing required
  fields, duplicate episode indices, string `"false"` booleans,
  string dimensions, non-list `reasons`/`restrictions`, and unpaired
  content path/hash are rejected with structured `profile_invalid`
  diagnostics (exit 2, no traceback).
- Consistency gate can no longer be evaded by omitting or
  type-confusing hard-gate evidence (`verified_pair`, `all_finite`,
  `dim` are required strict types).
- Requirements referencing absent/unestablished evidence now yield
  `BLOCKED_NOT_ESTABLISHED` instead of silently passing
  (`min_steps`, `units_required`, `frame_required`,
  `timestamps_required`, `camera_sync_required`,
  `embodiment_required`, `modalities:["camera"]`).
- `selection_preference.key` is optional (absent/`null`/empty
  supported); missing key no longer raises `KeyError`.
- Unknown extension fields are allowed, collected as
  `profile_warnings`, and never interpreted as evidence — see
  `docs/product/S2S_PROFILE_SCHEMA_8_2_6_2_6.md`.
- `tests/test_profile_schema.py` (32 tests) replays all 41
  profile-schema gap-register fixtures and every consistency-gate
  evasion case; bundled-profile golden outcomes unchanged.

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
