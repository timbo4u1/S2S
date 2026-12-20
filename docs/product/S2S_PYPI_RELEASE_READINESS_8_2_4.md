# S2S PyPI Release Readiness — 8.2.4

## Verified live state (checked 2026-12-17 via PyPI JSON API)

| Fact | Value |
|---|---|
| `s2s-certify` latest PyPI version | **1.8.0** (wheel + sdist present) |
| Repo `pyproject.toml` version | 1.8.0 — **parity confirmed** |
| Earlier audit claim ("PyPI shows 1.7.9") | stale — 1.8.0 is now published |
| GitHub release v1.8.0 | exists (from prior audit; not re-verified asset-by-asset) |
| `s2s-admission` PyPI name | **404 — available** (not reserved/squatted) |

## Package boundary (verified by CI `packaging` job)

- `s2s-certify` wheel contains only `s2s_standard_v1_3*` modules.
- `s2s_admission/` is **deliberately excluded** from
  `[tool.setuptools.packages.find]` — the admission MVP is not
  represented as part of that distribution.
- Admission runs from a repo checkout via `python -m s2s_admission`
  (stdlib only).

## Recommended distribution architecture

**Separate `s2s-admission` distribution** — do not bolt it onto
`s2s-certify`:

1. Different audience (dataset engineers vs sensor-analytics users).
2. Different release cadence (admission is pre-1.0, profile-schema
   evolving).
3. Different dependency story (both stdlib-only, but semantics differ).
4. Avoids implying the admission MVP is covered by the BUSL-1.1
   certify licensing decisions without review.

### Required refactoring before publish

- Move `s2s_admission/` under its own `pyproject.toml` (or a
  `packages/s2s-admission/` subtree) with `name = "s2s-admission"`,
  `version = "0.1.0"`, console script `s2s-admission =
  s2s_admission.cli:main`, `packages.find include =
  ["s2s_admission*"]`.
- Decide whether `admission-dist/s2s_admission/profiles/synthetic_profile/` ships inside the wheel
  (recommended: yes, as package data — it is the demo).
- Keep the DROID profile out of any public artifact.

### Recommended versioning

`0.1.0` initial — public pilot stage; bump minor per profile-schema or
verdict-semantics change; the internal engine version string
(`s2s.dataset_admission.v1`) stays pinned inside manifests regardless.

### Build/install test results (local, this milestone)

- `python -m build` + `twine check` + clean-venv install + entry-point
  smoke: exercised in the new `packaging` CI job (results in PR checks).
- Wheel-contents guard asserts no `s2s_admission`, `.h5`,
  `.tfrecord`, `droid`, `/users/`, or `profile.json` paths leak into
  the `s2s-certify` wheel.

## Publishing recommendation (future milestone only)

- **Trusted Publishing (OIDC)** via GitHub Actions — no long-lived
  PyPI tokens in the repo.
- Dedicated GitHub `release`/`pypi` environment with required reviewers.
- Least-privilege workflow permissions (`id-token: write` only on the
  publish job).
- This milestone does **not** publish anything.
