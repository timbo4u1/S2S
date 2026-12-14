"""Milestone 3G.3 — frozen specification.

Pre-registered rules for the Observed Sequence Graph (G_obs), the
candidate action-transition registry, and the Supported Action
Transition Graph (G_act). Source of truth:
MILESTONE_3G3_TECHNICAL_PLAN.md. Nothing here may be tuned after
inspecting results.
"""

GRAPH_SPEC_VERSION = "3g.3.0"
EDGE_ARTIFACT_VERSION = "temporal_edges_v1"
CANDIDATE_ARTIFACT_VERSION = "action_transition_candidates_v1"
G_ACT_ARTIFACT_VERSION = "action_transition_graph_v1"

# --- Adjacency classes (plan section 2.2) ---
ADJACENT_CONTIGUOUS = "ADJACENT_CONTIGUOUS"
ADJACENT_ACROSS_GAP = "ADJACENT_ACROSS_GAP"
SEPARATED = "SEPARATED"

# Gap classes by skipped-window count / elapsed seconds.
# Window duration ~2.56 s (256 samples @ ~100 Hz nominal).
GAP_CLASS_SHORT_MAX_WINDOWS = 1        # <= 1 skipped window
GAP_CLASS_MEDIUM_MAX_WINDOWS = 8       # 2..8 skipped windows
GAP_CLASS_LONG_MIN_SECONDS = 20.48     # >8 windows OR >20.48 s -> LONG

GAP_CLASSES = ("SHORT", "MEDIUM", "LONG")

# --- Candidate transition generation (pre-registered) ---
# A candidate is generated ONLY from ADJACENT_CONTIGUOUS G_obs edges
# whose BOTH endpoints carry a recorded activity label
# (activity_id != 0). Gap-bridging edges never generate candidates:
# temporal proximity across invalid intervals is not transition
# evidence. Label changes are recorded as an additional reason, never
# as evidence of a supported transition.
CANDIDATE_GENERATION = {
    "eligible_adjacency": [ADJACENT_CONTIGUOUS],
    "require_both_endpoints_labeled": True,
    "reasons": ("OBSERVED_CONTIGUOUS_ADJACENCY",
                "ACTIVITY_LABEL_CHANGE"),
}

# --- Action-transition evidence conditions (plan section 1.B) ---
# Every candidate is assessed against these four mandatory conditions.
# For PAMAP2 all are NOT_ASSESSED: the dataset contains no object
# state, contact, phase-boundary, precondition or outcome evidence.
TRANSITION_CONDITIONS = ("preconditions", "end_conditions",
                         "context", "outcome")

TRANSITION_VERDICTS = ("SUPPORTED", "CONDITIONAL",
                       "BLOCKED_NOT_ESTABLISHED", "INADMISSIBLE")

# PAMAP2 evidence profile: which conditions have ANY evidence source.
# Empty -> every condition is NOT_ASSESSED -> every candidate is
# BLOCKED_NOT_ESTABLISHED -> G_act contains zero edges. This is the
# expected and required result; requirements are not weakened.
PAMAP2_CONDITION_EVIDENCE = {
    "preconditions": "NOT_ASSESSED",
    "end_conditions": "NOT_ASSESSED",
    "context": "NOT_ASSESSED",
    "outcome": "NOT_ASSESSED",
}

# --- Authoritative condition profiles (audit correction 1B) ---------
# G_act construction MUST be given one of these versioned profiles;
# candidate-serialized declared statuses are never trusted. A profile
# is {"profile_id", "profile_version", "conditions": {cond: status}}.
CONDITION_PROFILE_VERSION = "3g.3.2/condprof_v1"

PAMAP2_CONDITION_PROFILE = {
    "profile_id": "pamap2_foundation_v1",
    "profile_version": CONDITION_PROFILE_VERSION,
    "conditions": dict(PAMAP2_CONDITION_EVIDENCE),
}

CONDITION_PROFILES = {
    PAMAP2_CONDITION_PROFILE["profile_id"]:
        PAMAP2_CONDITION_PROFILE,
}

# activityID = 0 means unlabeled/transition; such nodes can appear in
# G_obs but can never be a candidate endpoint.
UNLABELED_ACTIVITY_ID = 0
