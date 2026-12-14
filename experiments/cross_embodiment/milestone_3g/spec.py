"""Frozen specification for Milestone 3G.1 PAMAP2 evidence assessment.

Pre-registered before the assessment run: column mappings (official UCI
PAMAP2 spec), units provenance, window geometry, use-case profiles,
verdict rules, and reason-code vocabulary. Nothing here may be tuned
after inspecting results.
"""

from __future__ import annotations

SPEC_VERSION = "3g.1.0"
DATASET_ID = "pamap2"
DATA_DIR = "~/S2S_data/pamap2"

# --- Engine provenance (read-only use; no modifications) ---
ENGINE_MODULE = "s2s_standard_v1_3.s2s_physics_v1_3"
ENGINE_FILE = "s2s_physics_v1_3.py"
SCORING_VERSION = 2  # failed laws contribute 0; GOLD requires zero fails

# --- Window geometry (pre-registered) ---
WINDOW_SAMPLES = 256        # ~2.56 s at 100 Hz nominal
# Non-overlapping chronological windows per subject x device stream.
# One PhysicsEngine instance per (subject, device) so inter-window
# continuity state carries across that stream's windows in order.

# --- PAMAP2 column layout (official UCI spec, 54 columns, 0-based) ---
# col0 timestamp(s), col1 activityID, col2 heart-rate(bpm)
# Then three 17-column IMU blocks: hand (3-19), chest (20-36), ankle (37-53).
# Each block: temp(1), acc16g(3), acc6g(3), gyro(3), mag(3), orientation(4).
COL_TIMESTAMP = 0
COL_ACTIVITY = 1
COL_HR = 2

DEVICES = {
    # device -> block offsets (0-based column indices)
    "hand":  {"temp": 3,  "acc16g": [4, 5, 6],   "acc6g": [7, 8, 9],
              "gyro": [10, 11, 12], "mag": [13, 14, 15],
              "orient": [16, 17, 18, 19]},
    "chest": {"temp": 20, "acc16g": [21, 22, 23], "acc6g": [24, 25, 26],
              "gyro": [27, 28, 29], "mag": [30, 31, 32],
              "orient": [33, 34, 35, 36]},
    "ankle": {"temp": 37, "acc16g": [38, 39, 40], "acc6g": [41, 42, 43],
              "gyro": [44, 45, 46], "mag": [47, 48, 49],
              "orient": [50, 51, 52, 53]},
}
# Engine input uses acc16g (acc6g saturates on high-impact activities per
# official documentation) + gyro. Units are used AS RECORDED:
#   accel m/s^2, gyro rad/s  (documented spec — never inferred).
ENGINE_ACCEL_COLS = "acc16g"
ENGINE_GYRO_COLS = "gyro"

# Placement -> engine segment label. Only "hand" is calibrated in
# SEGMENT_PARAMS; chest/ankle are passed as their honest names so
# resonance_frequency reports SEGMENT_NOT_CALIBRATED (NOT_ASSESSED).
DEVICE_SEGMENT = {"hand": "hand", "chest": "chest", "ankle": "ankle"}
DEVICE_PLACEMENT = {"hand": "dominant_wrist", "chest": "chest",
                    "ankle": "dominant_ankle"}

# --- Units provenance (documented, not inferred) ---
UNITS_PROVENANCE = {
    "source": "UCI PAMAP2 official dataset specification (readme.pdf / "
              "dataset documentation): accelerometer m/s^2 "
              "(acc16g scale +/-16 g, acc6g +/-6 g), gyroscope rad/s, "
              "magnetometer uT, temperature degC, heart rate bpm, "
              "timestamp s, activityID integer",
    "empirical_consistency": ("resting |acc16g| ~ 9.8 m/s^2 observed in "
                              "subject101 — consistent with spec, "
                              "recorded as corroboration only"),
}

# --- Activity labels (project-documented map; raw ID always preserved) ---
# Source: experiments/pamap2_s2s_training_utility_v180.py ACTIVITY_MAP.
ACTIVITY_MAP = {1: "lying", 2: "sitting", 3: "standing", 4: "walking",
                5: "running", 6: "cycling", 7: "nordic_walking",
                12: "stairs_up"}
ACTIVITY_ID_NONE = 0  # unlabeled / transition / other

# --- Six evidence dimensions (plan section 1) ---
DIMENSIONS = ("provenance", "temporal_integrity", "physical_validity",
              "semantic_observability", "compositional_evidence",
              "uncertainty_missingness")

# Dimension statuses feed use-case verdicts. uncertainty_missingness is
# report-only (never gates a verdict).
GATING_DIMENSIONS = ("provenance", "temporal_integrity", "physical_validity",
                     "semantic_observability", "compositional_evidence")

# --- Use-case profiles (plan section 2) ---
# mandatory: dimensions that gate; optional: reported only;
# uncertainty always report-only. required_embodiment_scopes limits which
# embodiment classes can ever be admissible.
USE_CASES = {
    "inertial_movement_pretraining": {
        "mandatory": ("provenance", "temporal_integrity",
                      "physical_validity"),
        "optional": ("semantic_observability", "compositional_evidence"),
        "required_embodiment_scopes": ("human_wearable", "robot"),
        "rationale": "signal-quality pretraining needs no semantics",
    },
    "human_activity_learning": {
        "mandatory": ("provenance", "temporal_integrity",
                      "physical_validity", "semantic_observability"),
        "optional": ("compositional_evidence",),
        "required_embodiment_scopes": ("human_wearable",),
        "rationale": "needs verified activity labels",
    },
    "action_sequence_learning": {
        "mandatory": ("provenance", "temporal_integrity",
                      "physical_validity", "semantic_observability",
                      "compositional_evidence"),
        "optional": (),
        "required_embodiment_scopes": ("human_wearable",),
        "rationale": "needs ordering + boundary evidence",
    },
    "robot_behavior_cloning": {
        "mandatory": ("provenance", "temporal_integrity",
                      "physical_validity", "semantic_observability",
                      "compositional_evidence"),
        "optional": (),
        "required_embodiment_scopes": ("robot",),
        "rationale": "human wearable evidence cannot evidence robot "
                     "task semantics or embodiment-calibrated physics",
    },
    "contact_aware_manipulation": {
        "mandatory": ("provenance", "temporal_integrity",
                      "physical_validity", "semantic_observability",
                      "compositional_evidence"),
        "optional": (),
        "required_embodiment_scopes": ("robot",),
        "rationale": "additionally requires contact/object-state evidence "
                     "that PAMAP2 does not contain",
    },
}

USE_CASE_VERDICTS = ("ADMISSIBLE", "CONDITIONAL",
                     "BLOCKED_NOT_ESTABLISHED", "INADMISSIBLE")

# --- Reason codes ---
def rc_dimension(dim, status, detail=""):
    return f"DIM:{dim}:{status}" + (f":{detail}" if detail else "")


def rc_verdict(uc, verdict):
    return f"UC:{uc}:{verdict}"
