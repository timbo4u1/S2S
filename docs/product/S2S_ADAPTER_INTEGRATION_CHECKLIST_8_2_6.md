# S2S Adapter Integration Checklist — 8.2.6

How an external engineering team builds an `s2s.profile.v1` evidence
profile from their own dataset so `s2s-admission` can run
inspect/assess/validate/manifest/verify on it. The CLI does **not**
parse raw datasets — this checklist is the adapter work.

Reference: bundled example at
`admission-dist/s2s_admission/profiles/synthetic_profile/` in the repo
(or inside the installed package: `s2s_admission/profiles/`).

---

## 1. Prerequisites

- [ ] `pip install s2s-admission` (or wheel/sdist) succeeds; Python
      3.9+.
- [ ] `s2s-admission --help` and `python -m s2s_admission --help` work.
- [ ] Dataset slice chosen: 5–20 episodes enough for first pass.
- [ ] You can compute SHA-256 of each episode's source bytes.

## 2. Profile skeleton (`profile.json`, `profile_version: "s2s.profile.v1"`)

- [ ] `dataset_id`, `identity`, `adapter_version` (your adapter's
      version string, e.g. `acme.dataset_adapter.v1`).
- [ ] `action_contract` / `observation_contract` blocks describing
      dims, semantics, units, reference frame — use `"UNKNOWN"` where
      genuinely unestablished. **Never guess a unit or frame.**
- [ ] `modalities`, `temporal`, `metadata`, `known_limitations`
      populated honestly.
- [ ] `episodes[]` — one object per episode.

## 3. Per-episode fields

| Field | Rule |
|---|---|
| `episode_index` | unique int, order-defining |
| `record_id` | stable unique string |
| `source_ref` | URI-ish provenance pointer (no secrets/local absolute paths unless intentional) |
| `n_steps` | int |
| `content_path` | path **relative to the profile directory** to the episode's canonical bytes |
| `content_sha256` | SHA-256 of those exact bytes — `verify` re-hashes and fails on mismatch |
| `selection_preference.key` | optional sort key — JSON array or `null`/empty if unused; the `selection_preference` object itself is required but `key` may be omitted |
| `evidence` | `s2s.evidence_record.v1` object (below) |
| `eligibility` | `{verdict, reasons[], restrictions[]}` — **your** Stage-1 judgment |

### Evidence record (`episodes[].evidence`)

- [ ] `evidence_schema: "s2s.evidence_record.v1"`
- [ ] `provenance`: `verified_pair` (**strict bool, required**),
      `n_steps`/`n_steps_rlds`/`n_steps_h5` (integer or `null`),
      `dataset_record_id`, `source_package` (strings).
      **DROID-flavored keys (`rlds_*`, `h5_*`) are accepted but not
      required** — use generic names where the engine doesn't require
      the DROID ones; when in doubt mirror the synthetic profile.
- [ ] `action_integrity`: `all_finite` (**strict bool, required**),
      `dim` (integer or `null`, required key), `units`,
      `reference_frame` (strings; `"UNKNOWN"` allowed). Never guess a
      unit or frame; never send `"false"`/`"8"` as strings — the
      profile schema rejects type-confused values.
- [ ] `observation_integrity`: your checks (e.g. `all_finite` —
      strict bool when present).
- [ ] `temporal`: `rlds_timestamps`, `camera_sync`
      (e.g. VERIFIED / NOT_ASSESSED / …), `images_in_bc_pipeline` —
      strings when present.
- [ ] `metadata.embodiment` (+ extras — string when present).
- [ ] Unknown extra keys anywhere are allowed (adapter extension
      fields) but reported as `profile_warnings` in `inspect`/`assess`
      output and are never interpreted as evidence. See
      `S2S_PROFILE_SCHEMA_8_2_6_2_6.md` for the full field contract.

### Eligibility verdicts — fail-closed contract

- [ ] `ADMISSIBLE` only when evidence genuinely supports it.
- [ ] `CONDITIONAL` + `restrictions[]` when usable under stated limits.
- [ ] `INADMISSIBLE` for proven-ineligible (bad dim, unverified pair,
      non-finite, etc.). **Requirements can never rescue this.**
- [ ] `BLOCKED_NOT_ESTABLISHED` is an *admission-time* verdict
      produced by the engine; at profile level prefer honest evidence
      over pre-blocking.
- [ ] `eligibility_for` must be a pure function of evidence — no
      downstream outcomes, no test-set peeking.
- [ ] `all_finite:false` (or unverified pair / missing dim) declared
      as ADMISSIBLE/CONDITIONAL is caught by `assess` as a
      `consistency_mismatches` entry (`assess_consistent:false`) — and
      since the typed-schema hardening, `validate`/`manifest` refuse
      inconsistent profiles outright (exit 2,
      `profile_inconsistent`). Missing or wrongly-typed hard-gate
      evidence (`verified_pair`, `all_finite`, `dim`) is rejected even
      earlier as `profile_invalid`. Treat any mismatch as an
      adapter/profile defect and do not count the episode as admitted.
      Note the engine cannot detect the inverse lie (non-finite raw
      data declared `all_finite:true`) — it never inspects raw values.

## 4. Content files

- [ ] One canonical byte file per episode under the profile dir
      (synthetic demo uses tiny `.bin` fixtures — any stable bytes work).
- [ ] `content_sha256` matches exactly; `verify` re-hashes every
      admitted/conditional episode's file.
- [ ] No raw third-party dataset redistribution in shared artifacts —
      profile + hashes + your own content files only.

## 5. Requirements documents (`s2s.experiment_requirements.v1`)

- [ ] `schema` is exactly `s2s.experiment_requirements.v1`; no unknown
      keys at root or inside `requires` (strictly validated since
      0.1.1 — see `S2S_ADMISSION_REQUIREMENTS_SCHEMA_8_2_6_2_4.md`).
- [ ] `requires`: `verified_pair`, `action_dim`, `min_steps`,
      `units_required`, `frame_required`, `timestamps_required`,
      `camera_sync_required`, `embodiment_required`, `modalities[]`
      (`state_action`/`camera` only).
- [ ] Correct JSON types: real booleans (not `"false"` strings),
      integer `action_dim`, numeric `min_steps`,
      `conditional_policy` ∈ {`allow_with_acknowledgement`, `reject`}.
- [ ] `acknowledge_conditional`, `conditional_policy`,
      `forbidden_restrictions[]`.
- [ ] Remember: requirements **tighten only**. `units_required:false`
      does not make UNKNOWN units verified; it merely doesn't gate on
      them. INADMISSIBLE episodes stay INADMISSIBLE under every R.
- [ ] Write at least two: one matching real experiment intent, one
      tighter (higher `min_steps`, extra modality, or a
      `forbidden_restrictions` entry).

## 6. Smoke test before evaluation

- [ ] `s2s-admission inspect --profile <profile.json>` — counts sane,
      `known_limitations` honest.
- [ ] `s2s-admission assess --profile <profile.json>` —
      `assess_consistent` true (or explain why not). Since 0.1.1
      `validate`/`manifest` enforce this gate themselves and refuse
      inconsistent profiles (exit 2).
- [ ] `validate` both requirements docs; eyeball verdicts vs intent.
      Invalid requirements are rejected (exit 2) — fix the document,
      don't work around it.
- [ ] `manifest` twice → `cmp` identical; `verify` with
      `--profile` + `--requirements` → ALL CHECKS PASSED (integrity
      AND `decisions_verified`); flip one content byte → `verify`
      fails exit 1.
- [ ] Unknowns still UNKNOWN in every output. If any unknown became a
      PASS, stop — that's an adapter defect, fix before evaluating.

## 7. Common adapter-side pitfalls (from contract review)

- Forcing `units`/`reference_frame` to plausible values instead of
  UNKNOWN — corrupts fail-closed behavior.
- Hashing a different byte representation than `content_path` serves.
- Setting eligibility ADMISSIBLE to "be nice" — the engine trusts it.
- Putting absolute local paths in `source_ref`/`content_path` you
  intend to share — keep profiles relocatable.
- Expecting the CLI to read your raw dataset — it won't; that's the
  adapter's job.
