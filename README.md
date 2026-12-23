# S2S — Evidence and Data Admission for Embodied AI

**Make interaction data traceable, assessable and usable under explicit experiment requirements.**

[![CI](https://github.com/timbo4u1/S2S/actions/workflows/ci.yml/badge.svg)](https://github.com/timbo4u1/S2S/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/License-BSL--1.1-blue)](LICENSE) [![python](https://img.shields.io/badge/python-3.9%2B-blue)](pyproject.toml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22912004.svg)](https://doi.org/10.5281/zenodo.22912004)

S2S helps teams decide **which interaction-data records may enter a specific experiment**, and proves it reproducibly — before training starts.

---

## What S2S does

1. **Inspects** interaction datasets — identity, sources, modalities, contracts.
2. **Preserves provenance** — exact record identities, source references, content hashes.
3. **Assesses evidence dimensions separately** — provenance, action integrity, observation integrity, temporal evidence, metadata. Dimensions are never collapsed into one opaque score.
4. **Records unknowns, missingness and restrictions** — `UNKNOWN` and `NOT_ASSESSED` are first-class states, never silently upgraded to pass.
5. **Enforces experiment-specific admission requirements** — the same evidence can admit, conditionally admit, block or reject records depending on what the experiment actually needs.
6. **Generates reproducible training-data manifests** — deterministic, self-hashed, carrying every exclusion reason and restriction.
7. **Verifies source references and integrity** — manifest hashes, profile hashes, per-record identities and content re-hashing.

## Where it fits

```
Raw interaction data
  → Evidence assessment          (what is verified / unknown / restricted)
  → Experiment requirements R    (what THIS experiment needs)
  → Eligibility + restrictions   (ADMISSIBLE / CONDITIONAL / INADMISSIBLE / BLOCKED)
  → Reproducible training manifest
  → Downstream training + outcome evaluation
```

S2S is **not** the policy model, not the trainer, and not a universal data-quality oracle. It produces an auditable admission decision; whether admitted data improves learning is a separate question evaluated downstream.

## Product surfaces

| Surface | Status | What it does |
|---|---|---|
| `s2s-certify` / `s2s-refinery` | `pip install s2s-certify` | Physics-based diagnostics for IMU/motion-sensor windows (GOLD/SILVER/BRONZE/REJECTED tiers). |
| `s2s-admission` | `python -m pip install s2s-admission==0.1.0` (published on PyPI 2026-12-21) | Evidence-gated, experiment-specific dataset admission + reproducible manifests. Bundles a synthetic demo profile; supports the DROID profile internally. |
| Research experiments | `experiments/` | Selection-utility and representation-learning studies. Internal research artifacts; not product guarantees. |

## Quick start — synthetic admission demo (no data required)

```bash
git clone https://github.com/timbo4u1/S2S && cd S2S
python -m pip install s2s-admission==0.1.0   # PyPI; stdlib only, Python 3.9+
# or from a source checkout: pip install -e ./admission-dist
#   (source = 0.1.1 hardening candidate, merged but NOT on PyPI)

s2s-admission inspect  --profile synthetic
s2s-admission assess   --profile synthetic
s2s-admission validate r1 --profile synthetic
s2s-admission manifest r1 --profile synthetic -o manifest.json
s2s-admission verify   manifest.json --profile synthetic --requirements r1
```

The bundled `synthetic` profile contains 6 fabricated episodes exercising every verdict. Swap `r1` for `r2` or `r3` to see the same evidence produce different admission outcomes — the core product claim. `bash demo/run_demo.sh` runs the whole sequence and prints a transcript.

See [`docs/product/DROID_ADMISSION_MVP.md`](docs/product/DROID_ADMISSION_MVP.md) for the real-data case study and [`docs/product/SUPPORTED_DATASETS_AND_LIMITATIONS.md`](docs/product/SUPPORTED_DATASETS_AND_LIMITATIONS.md) for exactly what is and is not supported.

## DROID pilot case study (internal validation)

On the real DROID `droid_100` dataset (100 RLDS episodes, 80 verified
RLDS↔HDF5 pairs, 20 unavailable sources), the internally validated
pipeline produced:

| Stage-1 eligibility | Episodes |
|---|---:|
| ADMISSIBLE | 76 |
| CONDITIONAL | 4 (episodes 38, 55, 61, 78 — restrictions carried) |
| INADMISSIBLE | 20 (unverified pairs) |

Experiment requirements then diverged on identical evidence:

| Requirements doc | ADMISSIBLE | CONDITIONAL | BLOCKED | INADMISSIBLE |
|---|---:|---:|---:|---:|
| R1 unit-agnostic action prediction | 76 | 4 | 0 | 20 |
| R2 synchronized multimodal (camera sync required) | 0 | 0 | 80 | 20 |
| R3 = R1 + forbidden plateau restrictions | 76 | 0 | 0 | 24 |

Independent re-verification (8.2.3): all 100 RLDS episodes were
re-parsed from TFRecord and matched the frozen manifest structurally;
all 100 HDF5 files were re-hashed. Bounded coverage: RLDS
floating-point values were not re-unpacked in that step; acknowledgement
records are integrity hashes, not signatures; the acknowledging actor
is unattributed. This is an **internally validated single-dataset
pilot** — no external customer validation has been performed.

## Research honesty

- Human representation-learning E2S selection **did not outperform**
  R2S in the completed milestone (7B.3.3 postmortem).
- Current selection superiority is **not established**.
- The DROID Stage-1 selection preference has **not** been shown to
  improve downstream behavior cloning.
- **No physical robot task success** has been demonstrated.
- Unfavorable results are reported, not hidden.

## Installation

```bash
pip install s2s-certify          # sensor diagnostics package
```

The admission MVP is a **separate distribution** in `admission-dist/` — it is
not part of the `s2s-certify` wheel:

```bash
python -m pip install s2s-admission==0.1.0   # or: pip install -e ./admission-dist for source
s2s-admission --help              # stdlib only, Python 3.9+
python -m s2s_admission --help    # equivalent
```

## Documentation

- [`docs/product/ARCHITECTURE.md`](docs/product/ARCHITECTURE.md) — system architecture
- [`docs/product/DROID_ADMISSION_MVP.md`](docs/product/DROID_ADMISSION_MVP.md) — case study
- [`docs/product/SUPPORTED_DATASETS_AND_LIMITATIONS.md`](docs/product/SUPPORTED_DATASETS_AND_LIMITATIONS.md) — support matrix
- [`docs/S2S_pipeline_guide.md`](docs/S2S_pipeline_guide.md) — sensor-diagnostics pipeline
- [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) · [`CHANGELOG.md`](CHANGELOG.md)

## Contact and independent evaluation

| Purpose | Contact route |
|---|---|
| Independent evaluation inquiry | timur.davkarayev@gmail.com |
| General questions and pilot interest | [GitHub Discussions](https://github.com/timbo4u1/S2S/discussions) |
| Bugs and reproducible technical issues | [GitHub Issues](https://github.com/timbo4u1/S2S/issues) |
| Code, documentation and adapter contributions | Fork + Pull Request (see [CONTRIBUTING.md](CONTRIBUTING.md)) |
| Security vulnerabilities | [Private vulnerability reporting](https://github.com/timbo4u1/S2S/security/advisories/new) |

Independent evaluations follow the protocol in
[`docs/product/S2S_EXTERNAL_ENGINEERING_EVALUATION_PROTOCOL_8_2_6.md`](docs/product/S2S_EXTERNAL_ENGINEERING_EVALUATION_PROTOCOL_8_2_6.md):
~1–2 engineering days, a 5–20 episode slice of a dataset the evaluator
controls, raw data stays in the evaluator's environment, and only
sanitized profiles/requirements/manifests/reports are shared back.
Technical support is limited to blocking questions within the agreed
evaluation window. Evaluator identity and findings are published only
with explicit permission. `s2s-admission` is BUSL-1.1
source-available — review [LICENSE](LICENSE) before participating.

## Citation

If you use S2S, please cite the software DOI:
[10.5281/zenodo.22912004](https://doi.org/10.5281/zenodo.22912004)
(see [`CITATION.cff`](CITATION.cff)).

## License

BUSL-1.1 — see [LICENSE](LICENSE). Dataset admission profiles and
synthetic demo data are included for evaluation; upstream dataset
licenses (e.g. DROID) are **not** granted by this repository — no raw
dataset content is redistributed.
