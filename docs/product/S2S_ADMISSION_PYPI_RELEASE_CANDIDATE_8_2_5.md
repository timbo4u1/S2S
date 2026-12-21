# S2S Admission — PyPI Release Candidate (Milestone 8.2.5)

**Status: HISTORICAL SNAPSHOT — SUPERSEDED.** This 8.2.5 audit predates
the merge of PR #38 and the license-alignment rebuild (PR #44). The
project-wide BUSL-1.1 Licensed Work scope is now implemented in both
LICENSE files; current artifact hashes and publication status are in
`S2S_PYPI_PUBLICATION_PREFLIGHT_8_2_5_2_1.md` and
`S2S_LICENSE_ALIGNMENT_IMPLEMENTATION_8_2_5_2_2.md`. The package
has since been published: `s2s-admission==0.1.0` on PyPI
2026-12-21 — see `S2S_ADMISSION_PYPI_RELEASE_RECORD_0_1_0.md`.

Baseline: PR #38 branch `feat/public-admission-mvp` (merged; see historical note above).
The distribution was built from the exact working tree of that branch;
record the merge commit SHA before any future publication.

## Distribution

| Field | Value |
|---|---|
| Name | `s2s-admission` |
| Version | `0.1.0` |
| Console script | `s2s-admission` |
| Module | `python -m s2s_admission` |
| Python | `>=3.9` (tested 3.9, 3.11) |
| Dependencies | **none** — standard library only |
| License | BUSL-1.1 (same as repository) |
| Build backend | setuptools >= 77.0.3 |

PyPI name `s2s-admission` returned HTTP 404 at last check (8.2.4 audit) —
available, not reserved. Re-verify immediately before publication.

## Build artifacts (SHA-256)

```
d8704f425b314baaa134c2aa5d3dd4e76aa5c470f57bee52b885f3783c3eac7f  s2s_admission-0.1.0-py3-none-any.whl
e61ad5c80c4b8f584fc93664ca71f6a00ca19376a42b0bbfc67c88c811359f00  s2s_admission-0.1.0.tar.gz
```

Rebuild: `cd admission-dist && python -m build` (artifacts are
gitignored; hashes above correspond to this build).

## Installation & execution test matrix

Fresh venv, no repository checkout, no PYTHONPATH:

| # | Test | Wheel (py3.9) | Wheel (py3.11) | sdist (py3.9) |
|---|---|---|---|---|
| 1 | `pip install` artifact | PASS | PASS | PASS |
| 2 | `s2s-admission --help` | PASS | PASS | PASS |
| 3 | `python -m s2s_admission --help` | PASS | PASS | PASS |
| 4 | inspect synthetic profile | PASS (6 eps) | PASS | PASS |
| 5 | assess | PASS (2/2/2) | — | PASS |
| 6 | validate r1/r2/r3 | PASS | — | PASS |
| 7 | deterministic manifest | PASS (repeat-identical) | PASS | PASS |
| 8 | verify manifest | PASS | PASS | PASS |
| 9 | tamper detection | PASS (exit 1, FAILURES PRESENT) | — | PASS |
| 10 | no repo-relative files needed | PASS | PASS | PASS |

`twine check`: PASSED for both artifacts.
Wheel content audit: package + bundled `profiles/synthetic_profile`
(profile.json, 3 requirements, 6 content .bin) + LICENSE in
`dist-info/licenses`. No `s2s_standard_v1_3`, no DROID data, no absolute
paths, no datasets.

## Known limitations (must ship with the release)

- **Alpha.** Single dataset profile (DROID) validated internally;
  public surface is the synthetic demo + adapter contract.
- Manifests record **absolute source paths** of the requirements file
  and content files at generation time; `manifest_sha256` is therefore
  stable per installation but differs across install locations.
  Determinism guarantee: identical inputs on the same machine/install
  → identical manifest.
- The public CLI consumes **adapter-produced `s2s.profile.v1` evidence
  profiles**; it does not parse arbitrary raw robot datasets.
- RLDS float values were not fully re-unpacked in 8.2.3 verification
  (bounded coverage, documented).
- DROID upstream licensing is unresolved; the package redistributes zero
  raw DROID data (synthetic fixtures only).

## Publication path (owner-approved only)

`.github/workflows/release-admission.yml` implements PyPI **Trusted
Publishing** (OIDC): manual `workflow_dispatch` or tag
`s2s-admission-v*`, protected `pypi` environment, `id-token: write`
only on the publish job, `pypa/gh-action-pypi-publish`. **No long-lived
tokens.** The workflow is inert until the owner (a) registers the
trusted publisher on PyPI and (b) creates the protected `pypi`
environment with required reviewers. First-release checklist is in the
workflow header.

## Decision inputs

All 10 installation-execution items pass on wheel and sdist; supported
Python versions verified where tests pass (3.9, 3.11; 3.10/3.12 covered
by CI matrix `admission-python-compat` + `admission-dist-packaging`).
