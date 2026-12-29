# PushT Action–State Tracking: From NO-GO to GO

On a controlled PushT benchmark with injected faults, an
action–state tracking check identified all 82 corrupted episodes in
the tested realization without flagging any of the 206 original
episodes. Combined experimental selection outperformed matched
random removal. Per-channel statistics alone did not.

This directory documents two experiments on a pinned LeRobot v3
PushT dataset (`lerobot/pusht_keypoints` @ `ace8c161…`, 206
episodes, state-only, no videos) plus a transferability audit on an
independent ALOHA dataset.

- `RESULTS.md` — full NO-GO → GO chronology with exact numbers.
- `ALOHA_FINDINGS.md` — real-data audit; episode 708 status.
- `REPRODUCIBILITY.md` — environment, pinned inputs, exact commands.
- `LIMITATIONS.md` — assumptions, blind spots, scope.
- `DATA_SOURCES.md` — dataset revisions, hashes, licences.
- `scripts/` — byte-identical experiment harnesses + analysis tools.
- `figures/` — all reported plots (SVG + PNG).

**Status:** research findings. The tracking diagnostic is
*experimental*; it is not part of the production S2S admission or
selection path. The repository is source-available under BSL-1.1 —
see the root `LICENSE`.
