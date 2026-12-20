"""S2S dataset admission — evidence-gated, experiment-specific data admission.

Public product surface (Milestone 8.2.4). Decision semantics are a
compatibility port of the internally validated 8.2.2 MVP
(`s2s.dataset_admission.v1`) generalized to the `s2s.profile.v1`
profile format. No new selection or eligibility policies are defined
here; eligibility verdicts are supplied by the dataset adapter/profile
and re-checked fail-closed.
"""

ADMISSION_VERSION = "s2s.dataset_admission.v1"
PROFILE_VERSION = "s2s.profile.v1"
EVIDENCE_SCHEMA = "s2s.evidence_record.v1"
VERDICTS = ("ADMISSIBLE", "CONDITIONAL", "INADMISSIBLE",
            "BLOCKED_NOT_ESTABLISHED")
