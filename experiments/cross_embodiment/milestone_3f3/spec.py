"""Frozen experiment specification for 3F.3A.1.

Everything in this module is pre-registered: fold allocation, window geometry,
feature definitions, estimator families/hyperparameters, seeds, and metrics.
Nothing here may be tuned after inspecting results.
"""

from __future__ import annotations

SPEC_VERSION = "3f3a.1.0"
SESSION_ID = "w19"

# --- Population (verified against w19_labels.csv; plan section 4.1) ---
EXPECTED_TOTAL_SETS = 26
EXPECTED_ELIGIBLE_SETS = 25
EXCLUDED_ACTIVITY = "lateral_shoulder_raises"  # single set; descriptive/E2 only
RETAINED_ACTIVITIES = (
    "bicep_curls",
    "dumbbell_rows",
    "dumbbell_shoulder_press",
    "lunges",
    "pushups",
    "situps",
    "squats",
    "tricep_extensions",
)
N_CLASSES = len(RETAINED_ACTIVITIES)

# --- Frozen 3-fold allocation (plan Appendix B, verbatim) ---
# Each entry: (start_frame, end_frame, activity). Fold = held-out set.
FROZEN_FOLDS: dict[int, tuple[tuple[int, int, str], ...]] = {
    0: (
        (1014, 1510, "squats"),
        (5420, 6088, "pushups"),
        (14571, 15366, "dumbbell_shoulder_press"),
        (19930, 20954, "lunges"),
        (25843, 26283, "dumbbell_rows"),
        (31640, 32443, "situps"),
        (37836, 38433, "tricep_extensions"),
        (43830, 44509, "bicep_curls"),
        (49214, 49838, "bicep_curls"),
    ),
    1: (
        (2469, 2955, "squats"),
        (7845, 8730, "pushups"),
        (16246, 16988, "dumbbell_shoulder_press"),
        (21726, 22551, "lunges"),
        (26980, 27460, "dumbbell_rows"),
        (33443, 34240, "situps"),
        (40513, 41132, "tricep_extensions"),
        (45120, 45761, "bicep_curls"),
    ),
    2: (
        (3869, 4343, "squats"),
        (11910, 12654, "pushups"),
        (17778, 18635, "dumbbell_shoulder_press"),
        (23396, 24170, "lunges"),
        (29220, 29671, "dumbbell_rows"),
        (34859, 35658, "situps"),
        (42365, 42950, "tricep_extensions"),
        (48102, 48685, "bicep_curls"),
    ),
}
EXCLUDED_SET = (52134, 52560, "lateral_shoulder_raises")

# --- Window geometry (pre-registered) ---
WINDOW_FRAMES = 30      # ~1 s at 30 fps video rate
WINDOW_STRIDE = 15      # 50 % overlap, within-set only
MIN_STREAM_SAMPLES = 3  # min wearable samples per stream per window

# --- Device/stream layout (per-device blocks, never merged) ---
DEVICES = ("eb_l", "sp_r", "sw_l", "sw_r")
IMU_KINDS = ("acc", "gyr")          # config A base
MAG_DEVICES = ("sp_r",)             # config D adds mag on sp_r only
HR_DEVICES = ("sw_l",)              # config E adds derived HR on sw_l

# Feature blocks per config (ordered, fixed).
CONFIGS = {
    "A": {"imu": True,  "video": False, "mag": False, "hr": False},
    "B": {"imu": False, "video": True,  "mag": False, "hr": False},
    "C": {"imu": True,  "video": True,  "mag": False, "hr": False},
    "D": {"imu": True,  "video": True,  "mag": True,  "hr": False},
    "E": {"imu": True,  "video": True,  "mag": False, "hr": True},
}
# NOTE: task spec defines E = IMU + RGB + derived HR (deviates from the plan
# table's "IMU + HR"); implemented per task spec and documented in the report.
# The frozen plan's E is IMU + derived HR only — registered separately as
# E_IMU_HR_PLANNED for the protocol-conformant corrected run.
E_PLANNED_ID = "E_IMU_HR_PLANNED"
CONFIGS[E_PLANNED_ID] = {"imu": True, "video": False, "mag": False,
                         "hr": True}
# Configs evaluated on the matched HR-eligible population (identical windows).
MATCHED_CONFIGS = ("A", "C", E_PLANNED_ID)

# --- Pre-registered estimators (no tuning after results) ---
MODELS = {
    "logreg": {
        "family": "sklearn.linear_model.LogisticRegression",
        "params": {"C": 1.0, "max_iter": 2000, "solver": "lbfgs"},
        "scaler": "standard",
    },
    "hgb": {
        "family": "sklearn.ensemble.HistGradientBoostingClassifier",
        "params": {"max_iter": 200, "learning_rate": 0.1,
                   "max_leaf_nodes": 15, "random_state": 42},
        "scaler": None,
    },
}
SEED = 42
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 1234

PRIMARY_METRIC = "macro_f1"
