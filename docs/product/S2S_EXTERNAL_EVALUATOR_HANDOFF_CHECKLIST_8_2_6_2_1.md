# S2S External Evaluator Handoff Checklist — 8.2.6.2.1

Exact steps for delivering the evaluation package to a prospective
evaluator. **Nothing in this checklist authorizes outreach** — it runs
only after the owner approves a specific recipient and channel.

---

## 0. Pre-handoff gates (all must be true)

- [ ] Owner has approved the recipient, channel, and message text.
- [ ] Publication status disclosed accurately (§4).
- [ ] BUSL-1.1 license flagged to recipient.
- [ ] Artifact version frozen: `s2s-admission==0.1.0` built from merged
      `main` (`f2834740e768db45cb41047d8824f8b8e7e30554`).

## 1. Package artifact + checksums

Deliver **both** formats with recorded SHA-256 (from the 8.2.5.1 audit;
re-verify hashes match a fresh build before sending):

| File | SHA-256 |
|---|---|
| `s2s_admission-0.1.0-py3-none-any.whl` | `e28f54afec81ce1ecbcbccb07c5942c4ac6529e46df427105a7baa2b063cea37` |
| `s2s_admission-0.1.0.tar.gz` | `7959e5be663ec307ce5d91f4f7a5db98b892cd3f08cc1449ac61092b93501645` |

**Caveat:** these are content-verified rebuilds of the 8.2.5 artifacts;
archive-level hashes change per build (timestamps). If a fresh build is
handed off instead, record **its** hashes and state the build commit —
never mix hash sets.

- [ ] Recipient verifies: `shasum -a 256 <file>` matches the table.
- [ ] Recipient installs: `pip install <wheel>` or `pip install <sdist>`
      in a fresh venv. `pip install s2s-admission` from PyPI will
      **fail** — do not suggest it.

## 2. Environment requirements

- Python **3.9–3.12** (verified 3.9/3.11 locally; 3.10/3.12 via CI).
- Standard library only — **zero pip dependencies** for the package
  itself.
- `pip` recent enough to install a py3-none-any wheel (any modern pip).

## 3. Documents to hand off (all in `docs/product/` on `main` once PRs merge, or attached directly)

| Document | Purpose |
|---|---|
| `S2S_ADMISSION_INSTALLATION_GUIDE_8_2_5.md` | Install + five commands + synthetic demo + limitations |
| `S2S_EXTERNAL_ENGINEERING_EVALUATION_PROTOCOL_8_2_6.md` | The evaluation itself — dimensions, 12 scenarios, procedure, safeguards |
| `S2S_EXTERNAL_EVALUATION_REPORT_TEMPLATE_8_2_6.md` | Fill-in report templates A–K |
| `S2S_ADAPTER_INTEGRATION_CHECKLIST_8_2_6.md` | Building an `s2s.profile.v1` from their data |
| `admission-dist/README.md` + repo README | Product overview |
| `LICENSE` (BUSL-1.1) | License terms — flagged explicitly |

## 4. Publication dependency — state exactly

Tell the evaluator, verbatim-accurate:

- Public repo: `https://github.com/timbo4u1/S2S` — public; admission
  code merged on `main`.
- PyPI: `s2s-admission` **not published** (404 as of 2026-12-20).
- Distribution: versioned wheel/sdist attached to this handoff, with
  SHA-256 above; version `0.1.0`, alpha.
- Evaluation target: **the handed-off artifact**, not any PyPI release.

## 5. Known limitations to disclose upfront

- Alpha; single real dataset (DROID) validated internally only.
- CLI consumes adapter-produced `s2s.profile.v1` profiles — it does
  not parse raw robot datasets; the adapter is the evaluator's work.
- Manifests embed absolute paths → `manifest_sha256` is
  install-location-dependent (deterministic per install).
- Engine does not inspect raw source values — truthful evidence
  construction is the adapter's obligation (`assess` catches declared-
  inconsistency only).
- No claim admission improves training or robot success.
- BUSL-1.1 license — review before use.

## 6. Issue-reporting / contact process

- **Blocking questions only** during evaluation; log every question
  verbatim (report template §H). Non-blocking issues go in the report.
- Response expectation: best-effort within agreed window; state it.
- Defects found are tracked against the frozen 0.1.0 semantics — no
  hotfixes mid-evaluation unless a blocker is confirmed.
- After report receipt: S2S team may fix defects; evaluator's results
  stand as-of the evaluated artifact.

## 7. Post-handoff

- [ ] Confirm receipt + checksum verification.
- [ ] Confirm evaluator's dataset slice plan (5–20 episodes) and that
      raw data stays local.
- [ ] Agree evaluation window and blocking-question contact.
- [ ] On report receipt: log outcome, defects, and evaluator consent
      for any publication of identity/results.
- [ ] Archive the exact artifact hashes used in the evaluation record.
