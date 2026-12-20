# s2s-admission

Evidence-gated, experiment-specific admission and reproducible
provenance for human and robot interaction datasets.

```bash
pip install s2s-admission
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
