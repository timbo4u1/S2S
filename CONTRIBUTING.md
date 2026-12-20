# Contributing

Thanks for your interest in S2S. This project accepts bug reports,
documentation fixes, adapter/profile contributions, and pilot
participation.

## Ground rules

- **No training-utility or robot-success claims** in code, docs, or PR
  descriptions unless backed by preregistered, independently audited
  results.
- **UNKNOWN stays UNKNOWN.** Never upgrade an unestablished evidence
  property to verified/pass.
- **Requirements tighten, never rescue.** Admission requirements may
  make decisions stricter; they must not override Stage-1
  ineligibility or restrictions.
- **Frozen artifacts stay frozen.** Versioned policies
  (`droid.stage1.v1`, `s2s.dataset_admission.v1`, evidence schemas)
  change only via new versions, never in place.
- **No raw dataset redistribution.** Profiles, manifests, hashes and
  synthetic fixtures are fine; source datasets are not — check
  upstream licenses first (DROID's upstream terms are ambiguous).
- **No secrets, credentials, local absolute paths, or personal
  operator metadata** in committed artifacts.

## Development setup

```bash
git clone https://github.com/timbo4u1/S2S && cd S2S
python -m venv .venv && source .venv/bin/activate
pip install -e . pytest
```

The admission MVP needs **no dependencies** (stdlib only):

```bash
python -m s2s_admission inspect --profile profiles/synthetic_profile/profile.json
```

## Tests

```bash
pytest tests/ -v
```

CI runs the full suite plus physics-core smoke checks on every PR.
Keep `tests/test_admission_mvp.py` green; add tests for any new
verdict path or profile-schema change.

## Pull requests

- Branch from `main`; open PRs as draft until CI is green.
- Keep commits focused; do not include generated datasets, logs, or
  local machine paths.
- Update `CHANGELOG.md` for user-visible changes.

## Reporting issues

Use GitHub Issues. For dataset-admission questions or pilot
participation, open a GitHub Discussion — see
`docs/product/S2S_EXTERNAL_PILOT_EVALUATION_PROTOCOL_8_2_3.md` in the
research tree for the evaluation format we use internally.
