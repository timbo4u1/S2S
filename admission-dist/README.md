# s2s-admission

Evidence-gated, experiment-specific admission and reproducible
provenance for human and robot interaction datasets.

```bash
python -m pip install s2s-admission==0.1.0
s2s-admission inspect --profile synthetic
s2s-admission validate r1 --profile synthetic
```

or `python -m s2s_admission ...`. Stdlib only, Python 3.9+.

The bundled `synthetic` profile is a 6-episode fabricated demo that
exercises every admission verdict (ADMISSIBLE / CONDITIONAL /
INADMISSIBLE / BLOCKED_NOT_ESTABLISHED) — it demonstrates workflow
mechanics, not physical data validity.

The public CLI consumes **adapter-produced evidence profiles**
(`s2s.profile.v1`); it does not parse arbitrary raw robot datasets.
See https://github.com/timbo4u1/S2S for the DROID case study,
limitations, and adapter contract.

Integrity gates (0.1.1): `validate`/`manifest` refuse profiles whose
declared eligibility contradicts evidence hard gates, requirements
documents are strictly schema-validated (unknown keys and wrong
types rejected), and `verify` recomputes every admission decision —
`all_passed` requires both manifest integrity and decision
correctness. These gates do not authenticate who created a profile
or prove adapter fidelity to raw source data.

## License

`s2s-admission` is part of the S2S project and is distributed under
the **Business Source License 1.1 (BUSL-1.1)** — a source-available
license, not an OSI-approved open-source license. The accompanying
[`LICENSE`](LICENSE) file contains the complete terms.

- The **Additional Use Grant** permits use for research, education,
  and non-commercial personal projects without restriction, as
  specified in the LICENSE.
- **Change Date:** January 1, 2028.
- **Change License:** Apache License 2.0.
- Third-party components and materials remain subject to their own
  licenses; they are not covered by the S2S BUSL-1.1 grant.

For alternative licensing arrangements, contact the Licensor listed
in the LICENSE file.
