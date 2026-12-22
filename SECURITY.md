# Security Policy

## Supported versions

Security fixes are applied to the latest release on `main`.
`s2s-admission==0.1.0` is publicly released on PyPI (2026-12-21);
report issues against `main` and note the affected version.

## Reporting a vulnerability

Please **do not** open a public issue for security vulnerabilities.
Report privately via GitHub's
[private vulnerability reporting](https://github.com/timbo4u1/S2S/security/advisories/new)
or by contacting the repository owner directly.

Include: affected component (`s2s_standard_v1_3`, `s2s_admission`,
workflows), reproduction steps, and potential impact.

## Scope notes

- `s2s_admission` is read-only: it parses JSON profiles, requirements
  documents, and content files for hashing. It never executes dataset
  content, writes to sources, or accesses the network.
- Manifests and profiles are data, not code — do not feed untrusted
  profiles into privileged pipelines without review.
- The project has **zero runtime dependencies** by design; the ML and
  dashboard extras pull third-party packages — review their advisories
  separately.
- CI uses `pip-audit` and `pip check` on every run; dependency
  vulnerabilities in extras are reported there first.
