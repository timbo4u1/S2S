# S2S `s2s-admission` 0.1.0 — PyPI Release Record

**Status:** `PUBLISHED AND VERIFIED` — first public release of `s2s-admission`
**Verified:** 2026-12-21 via PyPI JSON API, direct artifact download, SHA-256 comparison, PyPI Integrity API, `pypi-attestations` tooling, and fresh public-PyPI installs.

## 1. Release identity

| Field | Value |
|---|---|
| Package | `s2s-admission` |
| Version | `0.1.0` |
| PyPI project | https://pypi.org/project/s2s-admission/ |
| Release page | https://pypi.org/project/s2s-admission/0.1.0/ |
| Source repository | https://github.com/timbo4u1/S2S |
| Source commit | `67fb22b277f47d065350f0d0eca18fc0d1533348` (merge of PR #45; contains all license/doc alignment) |
| Workflow | `.github/workflows/release-admission.yml` (`release-s2s-admission`) |
| Workflow run | `50785842438` — https://github.com/timbo4u1/S2S/actions/runs/50785842438 |
| Trigger | **`workflow_dispatch`** (NOT tag-triggered) |
| Run event/branch | `workflow_dispatch` on `main` |
| Build job | SUCCESS |
| Publish job | SUCCESS |
| `pypi` deployment | **Approved by repository owner** |
| Upload result | Both files HTTP 200; PyPI publish attestations + transparency-log records generated |
| PyPI upload times | whl `2026-12-21T11:02:15Z`, sdist `2026-12-21T11:02:16Z` |

## 2 Distribution files

| File | Size | PyPI URL | SHA-256 (PyPI metadata == local download == workflow log) |
|---|---|---|---|
| `s2s_admission-0.1.0-py3-none-any.whl` | 17,298 B | https://files.pythonhosted.org/packages/8c/f3/69305955988927761d4d10fa8b7669d4720fb5b54724897886d42759b649/s2s_admission-0.1.0-py3-none-any.whl | `4c1996ec63273b95371f4e0f1916c0b6bb60d95e818c9e4382cc6faf08d2be07` |
| `s2s_admission-0.1.0.tar.gz` | 14,017 B | https://files.pythonhosted.org/packages/25/30/47c27d7b1a405ad8b667cd20c038de72e247092587fa98e86f0e361667e7/s2s_admission-0.1.0.tar.gz | `1d1a40be02654790f8a7a0819f85b80e96f7ffa9ccd7f875aee32ecd127a34d3` |

Downloaded directly from `files.pythonhosted.org` on 2026-12-21; local `shasum -a 256` matches PyPI `digests.sha256` and the workflow-log values **exactly** for both files.

## 3. Trust and integrity

- **Trusted Publisher:** GitHub Actions OIDC — repository `timbo4u1/S2S`, workflow `release-admission.yml`, ref `refs/heads/main`, source SHA `67fb22b277f47d065350f0d0eca18fc0d1533348`, trigger `workflow_dispatch`, run `release-s2s-admission`, GitHub environment `pypi`.
- **Attestation type:** PyPI **publish attestation** (PEP 740, predicate `https://docs.pypi.org/attestations/publish/v1`) for each file — establishes publisher identity and file association. **Not** an SLSA build-provenance attestation; no separate SLSA provenance is claimed.
- **Verification:** `pypi-attestations verify pypi --repository https://github.com/timbo4u1/S2S <file>` → `OK` for **both** wheel and sdist.
- **Integrity API:** `https://pypi.org/integrity/s2s-admission/0.1.0/<file>/provenance` returns valid DSSE bundles for both files; attested SHA-256 digests match the downloaded artifacts; Sigstore certificate SANs encode the repository/workflow/SHA/trigger above.
- **Transparency log:** each bundle's `verification_material.transparency_entries` contains Rekor entries (present and carried in the verified bundles).

## 4. Published metadata verification

From `https://pypi.org/pypi/s2s-admission/json` (fetched 2026-12-21):

- `name: s2s-admission`, latest version `0.1.0`.
- `requires_python: >=3.9`.
- License: `BUSL-1.1` (`License-Expression: BUSL-1.1` in wheel METADATA).
- Runtime dependencies: **none** (`requires_dist` contains only the `dev` extra `pytest>=7.0`).
- Project URLs: Homepage/Repository → `github.com/timbo4u1/S2S`; Documentation → project docs site.
- Published description renders the updated README including the `## License` section (BUSL-1.1, source-available, Additional Use Grant summary, Change Date 2028-01-01, Change License Apache-2.0, third-party carve-out).

## 5. Artifact content verification (downloaded files)

- Wheel: 22 files; project-wide Licensed Work text present in `dist-info/licenses/LICENSE` (names `s2s-certify` + `s2s-admission`, third-party exclusion present); METADATA `License-Expression: BUSL-1.1`; README description includes License section.
- Sdist: contains `LICENSE`, `README.md`, `PKG-INFO`; LICENSE has project-wide scope.
- No raw datasets, credentials, private paths, or unintended files (content audit clean).

## 6. Installation verification (public PyPI, fresh venvs)

`python -m pip install --index-url https://pypi.org/simple s2s-admission==0.1.0`

| Interpreter | Version | Result |
|---|---|---|
| `python3.9` | 3.9.6 | **PASS** — `pip show` 0.1.0, resolves from venv site-packages, `s2s-admission --help`, `python -m s2s_admission --help`, `inspect --profile synthetic` (6 episodes), `validate r1` → {ADMISSIBLE:2, CONDITIONAL:2, INADMISSIBLE:2} |
| `python3.11` | 3.11.13 | **PASS** — identical results |
| Python 3.10 / 3.12 | not installed locally | NOT TESTED locally — covered by CI `admission-python-compat` matrix |

No source checkout required; package resolves from `site-packages` only. Expected synthetic verdicts reproduced exactly.

## 7. Release-tag state

- **No `s2s-admission-v*` tag exists** (local or remote) — first release used `workflow_dispatch` on `main`.
- **No GitHub Release exists for 0.1.0** (existing releases are the certify `v1.x` line).
- `skip_existing: false` in `gh-action-pypi-publish` means re-running the workflow for `0.1.0` would fail rather than duplicate — a safe guard.
- If a canonical historical tag is desired later, a safe approach is tagging the already-published commit `67fb22b…` as e.g. `s2s-admission-v0.1.0` **only after** confirming the tag push cannot trigger the workflow (e.g., temporarily narrowing the tag pattern or accepting that a re-run fails harmlessly at the publish step because the version exists). **Not implemented — owner decision.**
- Future versions: normal version bump + tag `s2s-admission-v<X.Y.Z>` trigger.

## 8. Release limitations

- Publication establishes **availability and integrity only**. It does **not** establish product-market fit, external adoption, independent evaluation, or training-data utility. No external evaluator has installed or evaluated the package as a result of this release.
- `s2s-admission` remains alpha (`Development Status :: 3 - Alpha`), BUSL-1.1 source-available.
- Manifest hashes remain installation-location-dependent (documented limitation).
- The bundled synthetic profile demonstrates mechanics, not real-data validity.

## 9. Verification commands (reproducible)

```bash
curl -s https://pypi.org/pypi/s2s-admission/json
curl -s https://pypi.org/pypi/s2s-admission/0.1.0/json
curl -sL -o whl <wheel-url> && shasum -a 256 whl
curl -s "https://pypi.org/integrity/s2s-admission/0.1.0/<file>/provenance"
pypi-attestations verify pypi --repository https://github.com/timbo4u1/S2S <file>
python3.11 -m venv /tmp/v && /tmp/v/bin/pip install s2s-admission==0.1.0
/tmp/v/bin/s2s-admission inspect --profile synthetic
```
