# Limitations

## PushT experiments

- **One dataset, one policy, one fault mixture.** Results are scoped
  to `lerobot/pusht_keypoints` @ `ace8c161…`, the BC MLP
  configuration used, and the four injected fault families.
- **Synthetic corruption only.** No claim about naturally occurring
  dataset defects.
- **Same fault families motivated the follow-up.** The tracking
  hypothesis was designed for the faults experiment 1 missed;
  other fault types are uncharacterized.
- **Five paired training seeds** per arm; absolute policy success is
  modest (best arm 12.4%) — the claim is *relative* selection
  utility, not deployable performance.
- **Oracle caveat:** perfect detection made the combined selector's
  retained set identical to the synthetic oracle's on the 8.2.7.5
  realization.
- **Experimental selector:** `s2s_combined` is not the production
  `training_selection` API, which consumes admission verdicts.
  No production admission/selection behavior was changed.

## Tracking metric

- Requires **verified action/state semantics**: absolute target
  position in a compatible coordinate frame and units. It does not
  apply to velocity, torque, delta, or mixed-unit action spaces;
  elsewhere it must report NOT_ASSESSED.
- **Small-shift blind spots:** the min-lag(1–5) search absorbs
  shifts whose effective delay fits inside the window — positive
  shifts ≤3 frames and negative 1-frame shifts are invisible;
  negative 3-frame recall is 52.4%. Reliable detection requires
  |shift| ≳ 5–8 frames. Zero false positives were observed, but
  that is on this dataset/threshold only.
- Threshold is dataset-specific (3× clean median); it does not
  transfer across datasets or units.

## ALOHA audit

- **No confirmed defects.** Three gripper candidates (249, 250, 708)
  and episode 708's constant right-gripper state are unverified
  statistical anomalies; gripper delays beyond the 1–5-frame window
  cannot be excluded.
- No videos were analyzed; visual confirmation was not possible.
- `base_v`/`base_w` action dims are NOT_ASSESSED (constant zero, no
  state counterpart).

## Reproduction

- `s2s-admission` 0.2.0rc1 is an unreleased RC; its source branch is
  not yet public. The GO-producing tracking detector is
  self-contained (`tracking_diagnostic.py`); the statistics detector
  (G1) requires the wheel or the source branch.
- Full training reproduction is compute-intensive (~hours per arm
  set) but uses the exact archived harnesses; only reduced smoke
  tests were re-executed for this package.
