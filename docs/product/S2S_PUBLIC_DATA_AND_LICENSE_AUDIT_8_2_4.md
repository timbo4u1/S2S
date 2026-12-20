# S2S Public Data & License Audit — 8.2.4

Machine-readable companion: `docs/product/PUBLIC_ARTIFACT_AUDIT_8_2_4.json`.
SHA-256 inventory: `docs/product/PUBLIC_STAGING_SHA256_8_2_4.json`.

## Staging-set audit (files added by this PR)

| Category | Files | Risk | Disposition |
|---|---|---|---|
| Admission engine | `s2s_admission/{__init__,core,cli,__main__}.py` | none — original code, no embedded data | INCLUDE |
| Synthetic profile | `admission-dist/s2s_admission/profiles/synthetic_profile/**` | none — fabricated records, `synthetic://` refs, generated content files | INCLUDE |
| Public tests | `tests/test_admission_mvp.py` | none | INCLUDE |
| Demo assets | `demo/{run_demo.sh,WALKTHROUGH.md,transcript.txt,manifest_r1.json}` | manifest contains only synthetic IDs/hashes | INCLUDE |
| Product docs | `docs/product/{ARCHITECTURE,DROID_ADMISSION_MVP,SUPPORTED_DATASETS_AND_LIMITATIONS,S2S_PUBLIC_*}.md` | DROID doc uses aggregate counts only — no paths, no per-episode user data | INCLUDE |
| Repo docs | `README.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, `CITATION.cff`, `docs/index.md` | checked for stale claims/paths | INCLUDE (rewritten README) |
| CI | `.github/workflows/ci.yml` (3 new jobs) | no secrets, no new permissions beyond defaults | INCLUDE |
| Audit artifacts | the two JSON audits in `docs/product/` | self-referential hashes only | INCLUDE |

## Explicitly EXCLUDED (inspected, not staged)

- `experiments/robot_learning_8_1|8_2|8_2_1|8_2_2|8_2_3/**` — contain
  absolute local paths (`/Users/timbo/...`), RLDS/HDF5 references,
  per-episode user strings and robot serials in underlying audit JSONs.
  **Not public.** The DROID pilot is described in aggregate only.
- `experiments/robot_learning_8_2_3/pilot_package/` — embeds copies of
  those artifacts. **Not public.**
- Any `.h5`, `.tfrecord`, image, checkpoint, log, `.env`, or credential
  file — none exist in the staging set (verified by scan).
- `droid_certified/` — known-invalid artifact; untouched, unpublicized.

## Path/PII scan results

Automated scan of the staging set found **zero** occurrences of:
`/Users/`, `timbo`, `droid_raw_pilot`, `droid_data`, `@` emails (except
CITATION author block, intentional), token-like strings, or absolute
home paths. The synthetic profile uses `synthetic://` URIs throughout.

## Licensing

- Repo code/docs: BUSL-1.1 (unchanged).
- Synthetic profile + demo: same license as repo (no separate grant
  needed; fabricated data).
- DROID upstream: ambiguous (HF mirror MIT vs project-site none vs
  CC BY 4.0 third-party records) — **no DROID content is
  redistributed**; aggregate counts only. Flagged for owner review
  before any future derived-data publication.
- Zenodo DOI 11.5281/zenodo.22912004 verified resolving — reused in
  README badge + CITATION.cff unchanged.
