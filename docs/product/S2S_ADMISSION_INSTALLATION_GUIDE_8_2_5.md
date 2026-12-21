# S2S Admission — Installation & Usage Guide (Milestone 8.2.5)

`s2s-admission` is a **standalone** Python distribution: evidence-gated,
experiment-specific admission and reproducible provenance for
interaction datasets. Standard library only — `pip install` and run,
no dataset downloads, no repository clone required.

> The public CLI consumes **adapter-produced evidence profiles**
> (`s2s.profile.v1`). It does not automatically parse arbitrary raw
> robot datasets — an adapter (see the dataset-adapter contract) must
> first produce a profile. The bundled `synthetic` profile exists so the
> full workflow can be exercised without any real data.

## Install

From PyPI (**published 2026-12-21** — `s2s-admission==0.1.0`):

```bash
python -m pip install s2s-admission==0.1.0
```

From a source checkout (PR #38 merged; `admission-dist/` on `main`):

```bash
git clone https://github.com/timbo4u1/S2S && cd S2S
pip install -e ./admission-dist      # or: cd admission-dist && pip install .
```

From a built artifact:

```bash
pip install s2s_admission-0.1.0-py3-none-any.whl   # wheel
pip install s2s_admission-0.1.0.tar.gz             # sdist
```

Requires Python 3.9+. No third-party dependencies.

## The five commands

```bash
s2s-admission inspect  --profile synthetic            # dataset + episode inventory
s2s-admission assess   --profile synthetic            # verdict counts vs evidence gates
s2s-admission validate r1 --profile synthetic         # experiment requirements → per-episode verdicts
s2s-admission manifest r1 --profile synthetic -o m.json   # deterministic admitted manifest
s2s-admission verify   m.json --profile synthetic     # re-check manifest + re-hash sources
```

`python -m s2s_admission ...` is equivalent to the `s2s-admission`
console script.

- `inspect` — dataset identity, episodes, eligibility counts, and an
  honest `known_limitations` list (what is UNKNOWN / NOT_ASSESSED).
- `assess` — verdict counts plus consistency of declared eligibility
  against hard evidence gates (fail-closed).
- `validate <req>` — apply a requirements document. Bundled aliases:
  `r1` (unit-agnostic), `r2` (synchronized camera), `r3` (no-stale
  restrictions). Arbitrary requirements JSON paths are also accepted.
- `manifest` — emit a deterministic training-data manifest for
  ADMISSIBLE/CONDITIONAL episodes (with restrictions/acknowledgements).
- `verify` — re-verify a manifest: self-hash, profile hash, record
  identities, content-file SHA-256s, conditional-restriction
  preservation. Any tampering → non-zero exit.

Verdicts: `ADMISSIBLE`, `CONDITIONAL`, `INADMISSIBLE`,
`BLOCKED_NOT_ESTABLISHED`. Unknown evidence never becomes PASS;
requirements can tighten admission but cannot override Stage-1
restrictions.

## Synthetic demonstration

The bundled `synthetic` profile has 6 fabricated episodes exercising
every verdict. Same evidence, three requirements → three different
outcomes (R1: 2/2/2, R2: 4 blocked/2 inadm, R3: 2/1/3) — admission is a
function of (evidence × requirements), not a single quality score.

One-command demo from a repo checkout:

```bash
bash demo/run_demo.sh            # writes JSON outputs + prints transcript
```

## DROID case study (internal validation)

The same engine was run against the real DROID Stage-1 pilot
(100 episodes): 76 ADMISSIBLE / 4 CONDITIONAL / 20 INADMISSIBLE under
the unit-agnostic requirements; camera-sync requirements blocked 80.
RLDS re-verification: 100/100 structural match; HDF5 hashes rechecked.
This is an **internally validated single-dataset pilot** — not
independent or commercial validation. Full detail:
`docs/product/DROID_ADMISSION_MVP.md` and
`docs/research/DROID_ADMISSION_PILOT_RESULTS_8_2_2.md`.

## Limitations

- Alpha software; API may change before 1.0.
- Manifests embed absolute paths of the profile/requirements/content
  files at generation time; `manifest_sha256` is stable per install but
  differs across machines/install locations.
- One real dataset profile (DROID) is supported internally; the public
  wheel ships only the synthetic profile.
- No claim that admitted data improves robot learning; no physical
  robot task success has been demonstrated.
