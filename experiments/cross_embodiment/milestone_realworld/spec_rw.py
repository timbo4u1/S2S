"""RealWorld HAR (2016) source spec for the 7A.3 replication pipeline.

Mirrors milestone_3g/spec.py structure exactly so the frozen
selection policy v3.2.2 and passport schema apply unchanged.
All dataset-specific values are pre-registered here BEFORE any
model outcome is produced (see
ML_SELECTION_PREREGISTRATION_7A3.md).

Dataset: University of Mannheim RealWorld HAR (2016)
  - 15 subjects, 8 activities, 7 body positions recorded
    simultaneously per activity session.
  - Per-(subject, activity) sessions; per-position CSV streams
    inside acc_/gyr_ zips. ~50 Hz, attr_time epoch-ms timestamps.
"""

from __future__ import annotations

SPEC_VERSION = "3g.1.0-realworld2016"
DATASET_ID = "realworld2016"
DATA_DIR = "~/S2S_data/realworld2016"
EXTRACTED_DIR = "~/S2S_data/realworld2016/extracted"

ENGINE_MODULE = "s2s_standard_v1_3.s2s_physics_v1_3"
ENGINE_FILE = "s2s_physics_v1_3.py"
SCORING_VERSION = 2

# --- Window geometry (pre-registered) ---
# RealWorld nominal rate ~50 Hz; 128 samples ~= 2.56 s, matching
# the PAMAP2 256@100 Hz window duration.
WINDOW_SAMPLES = 128
NOMINAL_HZ = 50.0
NOMINAL_DT_S = 0.02

# --- Positions used (pre-registered subset) ---
# All 7 positions exist; chest/forearm/shin are selected to mirror
# PAMAP2's arm+torso+leg device structure and bound compute.
# The other 4 positions remain in the source archive, unused.
DEVICES = {
    "chest":   {"placement": "chest",   "csv_stem": "chest"},
    "forearm": {"placement": "forearm", "csv_stem": "forearm"},
    "shin":    {"placement": "shin",    "csv_stem": "shin"},
}
DEVICE_PLACEMENT = {d: v["placement"] for d, v in DEVICES.items()}
# Honest segment labels: the v1.3 engine is calibrated only for
# "hand"; none of these placements are calibrated -> the engine
# reports SEGMENT_NOT_CALIBSATED for placement-specific laws.
DEVICE_SEGMENT = {d: d for d in DEVICES}
ENGINE_ACCEL_COLS = "accel"   # attr_x/y/z tri-axial accelerometer
ENGINE_GYRO_COLS = "gyro"     # attr_x/y/z tri-axial gyroscope

# --- Activities (session labels; video-recorded protocol) ---
ACTIVITIES = ["walking", "running", "sitting", "standing", "lying",
              "jumping", "climbingup", "climbingdown"]
ACTIVITY_MAP = {i + 1: a for i, a in enumerate(ACTIVITIES)}
ACTIVITY_ID_NONE = 0

# --- Units provenance (documented + empirical, recorded honestly) ---
UNITS_PROVENANCE = {
    "source": ("RealWorld HAR 2016 CSV exports: columns "
               "id,attr_time(ms epoch),attr_x,attr_y,attr_z. "
               "Accelerometer units m/s^2 (empirically consistent "
               "with ~9.8 m/s^2 gravity at rest — corroboration "
               "only). Gyroscope units NOT documented by the "
               "dataset authors; values used as-recorded and the "
               "uncertainty is carried in passports."),
    "empirical_consistency": ("resting |acc| ~ 9.8 observed in "
                              "subject s1 lying/sitting streams"),
}

# --- Association evidence (dataset-specific; injected into the
# frozen selection module at view-build time, never editing it) ---
ASSOCIATION_EVIDENCE = {
    "status": "WARNING",
    "measured_at_scope": "subject_session",
    "evidence_refs": ["source:per_position_csv_clocks",
                      "audit:session_window_index_alignment"],
    "detail": ("the three position streams of one activity session "
               "are separate devices with independent clocks and "
               "slightly different sample counts; windows are "
               "aligned by session window_index, not by shared "
               "timestamps; per-device true rates ~49.9-50 Hz per "
               "per-file readMe headers, not separately verified"),
    "inheritance_permitted": False,
}

# --- Six evidence dimensions (identical vocabulary to 3G.1) ---
DIMENSIONS = ("provenance", "temporal_integrity", "physical_validity",
              "semantic_observability", "compositional_evidence",
              "uncertainty_missingness")
GATING_DIMENSIONS = ("provenance", "temporal_integrity",
                     "physical_validity", "semantic_observability",
                     "compositional_evidence")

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
        "rationale": "additionally requires contact/object-state "
                     "evidence that RealWorld HAR does not contain",
    },
}

USE_CASE_VERDICTS = ("ADMISSIBLE", "CONDITIONAL",
                     "BLOCKED_NOT_ESTABLISHED", "INADMISSIBLE")


def rc_dimension(dim, status, detail=""):
    return f"DIM:{dim}:{status}" + (f":{detail}" if detail else "")


def rc_verdict(uc, verdict):
    return f"UC:{uc}:{verdict}"
