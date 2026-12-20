# S2S Developer Discovery Plan — 8.2.4

## Goal

Get the admission MVP in front of robotics-data engineers who have
never seen the research history — and convert interest into the
structured pilot evaluation (`S2S_EXTERNAL_PILOT_EVALUATION_PROTOCOL_8_2_3.md`).

## Channels (owner-executed; this milestone prepares assets only)

1. **GitHub** — merged PR announcement post (draft prepared below,
   owner reviews before publishing); pin the synthetic demo in the
   repo description; topics updated per §metadata.
2. **PyPI-adjacent** — README cross-links `s2s-certify` users to the
   admission MVP once `s2s-admission` dist exists (post-1.0 decision).
3. **Docs site** — `docs/index.md` + product docs give the Pages site
   a coherent landing for the new surface.
4. **Discussions/Issues** — invitation to run the 60–90 min pilot
   protocol; offer to help integrate a participant's own small dataset
   read-only.
5. **Show-and-tell assets** — `demo/transcript.txt`,
   `demo/manifest_r1.json`, and the walkthrough are copy-pasteable into
   posts/ talks without screen recording.

## Announcement draft (DO NOT PUBLISH — owner review required)

> **New: S2S dataset admission MVP**
>
> S2S now does evidence-gated, experiment-specific admission for
> interaction datasets — inspect what's verified/unknown/restricted,
> declare what your experiment needs, get a deterministic manifest you
> can independently verify.
>
> Try it in 60 seconds with the bundled synthetic profile (no data or
> installs needed):
> `python -m s2s_admission inspect --profile admission-dist/s2s_admission/profiles/synthetic_profile/profile.json`
>
> Internally validated on DROID (76 admissible / 4 conditional /
> 20 inadmissible; camera-sync requirements fail closed). Looking for
> engineers to pilot it on their own datasets — see the evaluation
> protocol in docs/. Feedback welcome in Discussions.

## Success metrics for discovery (leading indicators only)

- PR merged; CI green.
- ≥1 external engineer runs the synthetic demo.
- ≥1 pilot-protocol session booked.
- Issues/discussions referencing admission verdict semantics.

These are pipeline metrics, not validation claims.

## Explicit non-goals

- No launch claims, no customer logos, no "trusted by" language.
- No pricing or commercial promises.
- No benchmark-leaderboard framing.
