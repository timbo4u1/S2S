# MM-Fit w19 — Axis-Unit Verification (Milestone 6A.1)

Scope: authoritative documentation only. No PhysicsEngine execution,
no detector scores, no threshold tuning, no magnitude-based inference
on MM-Fit data. Sources inspected:

1. Local acquisition `~/S2S_data/mmfit_3f2/` — ZIP central directory,
   `entries.txt`, `cd_info.txt`, stream `.npy` headers (shapes/dtype
   only — values not analyzed for units).
2. Repo adapter `experiments/cross_embodiment/milestone_3f2b/
   mmfit_adapter.py` (v3f.2b.2) and prior milestone reports
   (3F.2A acquisition audit, 3F.2A independent verification, 3F.2B
   implementation report).
3. Official MM-Fit project site `mmfit.github.io` and official
   starter repository `github.com/KDMStromback/mm-fit` (dataset
   authors' released code).
4. Dataset paper: Strömbäck, Huang & Radu, PACM IMWUT 4(4), 2020,
   DOI 10.1145/3432701.

## Authoritative findings

The official site documents device/modalities/frequencies but **no
unit definitions**. The dataset paper describes accelerometer as
"acceleration" and gyroscope as "angular velocity" without units.
The authors' released starter code
(`KDMStromback/mm-fit/utils/plotting.py`) labels, generically for
ALL devices:

- accelerometer → `m/s^2`
- gyroscope → `radians/s`
- magnetometer → `µT`
- heart rate → `HR/min`

This is author-provided documentation in official example code —
the strongest available documentary evidence — but it is a plotting
label, not a formal per-device data dictionary, and it is applied
uniformly rather than per device.

## Per-stream unit table (w19 acquisition)

| stream | columns | modality | declared unit | conversion | source | authoritatively established? |
|---|---|---|---|---|---|---|
| `w19_sw_l_acc.npy` | Frame, Timestamp, X, Y, Z | TicWatch Pro L accelerometer | m/s² | none | authors' plotting.py (generic) | **YES — author-documented** (moderate confidence; no hw spec) |
| `w19_sw_l_gyr.npy` | same | TicWatch Pro L gyroscope | rad/s | none | same | **YES — author-documented** |
| `w19_sw_r_acc.npy` / `_gyr.npy` | same | TicWatch Pro R acc / gyro | m/s² / rad/s | none | same | **YES — author-documented** |
| `w19_sp_r_acc.npy` | same | Samsung-class phone pocket acc (210 Hz profile) | m/s² | none | same | **YES — author-documented** |
| `w19_sp_r_gyr.npy` | same | phone gyro (210 Hz) | rad/s | none | same | **YES — author-documented** |
| `w19_sp_r_mag.npy` | same | phone magnetometer (100 Hz) | µT | none | same | YES — author-documented (not needed by PhysicsEngine) |
| `w19_eb_l_acc.npy` / `_gyr.npy` | same | Nokia eSense earbud acc / gyro (90 Hz) | m/s² / rad/s | none | same | **YES — author-documented** |
| `w19_sw_l_hr.npy` / `sw_r_hr` | Frame, Timestamp, Heart-rate | derived BPM | bpm | none | same + adapter (derived, NOT raw PPG) | YES — but irrelevant to physics laws |

Prior S2S adapter conservatively recorded units as `UNKNOWN` with
`DOCUMENTED_EXAMPLE_ONLY` evidence for sw_* — written before the
official starter-code labels were checked. The author code upgrades
accel/gyro from "plausible" to "author-documented" for ALL devices,
not only smartwatches.

## Decision

- **Accelerometer and gyroscope units: ESTABLISHED at author-
  documentary level** — m/s² and rad/s respectively, uniform across
  all five devices per the dataset authors' own released code.
- Residual caveat (recorded, not blocking): no formal per-device
  data dictionary or hardware calibration sheet exists; plotting
  labels could in principle be wrong. Risk accepted and documented;
  a unit error would manifest as implausible physics scores, which
  the preregistered NOT_ASSESSED/honesty criteria partially cover.
- Magnetometer (µT) and derived BPM: documented but outside
  PhysicsEngine's input contract — NOT_ASSESSED regardless.
- Missing modalities in w19: no EMG, no raw PPG, depth/pose source
  records not locally acquired (RAW_UNAVAILABLE), single camera
  view only, video clock is relative PTS (no absolute sync).

**MM-Fit w19 accelerometer/gyroscope units are authoritatively
established for certification purposes**, conditional on recording
this assumption explicitly in the preregistration. If reviewers
require hardware-level proof, no such document exists publicly and
the holdout must be declared unavailable.
